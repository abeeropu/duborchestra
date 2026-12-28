"""Tests for Maya 2 Native (`tts.backend: maya`, Apache-2.0, permissive): the Hindi / Bengali voice
clone wired after the licence check showed the non-commercial candidates do not help (OpenAudio
S1-mini has no Hindi, F5-TTS has no Urdu finetune, its Hindi finetune is CC-BY-4.0).

The `maya3` package and soundfile are faked through sys.modules; ffmpeg is the only real dependency.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import deps, hardware, registry  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.languages import maya_supported  # noqa: E402
from duborchestra.stages import render, tts as tts_mod  # noqa: E402
from duborchestra.utils import write_wav  # noqa: E402


def _info(vendor="nvidia", vram=16.0, tdev="cuda", build="cuda", ram=32.0):
    if vendor == "none":
        vram, tdev, build = 0.0, "cpu", "cpu"
    return {
        "os": "Test", "machine": "x", "python": "3.11", "cpu_count": 8, "ram_gb": ram,
        "gpu": {"vendor": vendor, "name": "Test GPU" if vendor != "none" else "", "vram_gb": vram,
                "compute_cap": None, "driver_ok": True},
        "torch": {"installed": True, "version": "2.10.0",
                  "cuda": "12.6" if build == "cuda" else None, "hip": None, "xpu": None,
                  "build": build, "device": tdev},
        "llama": {"installed": True, "gpu_offload": True,
                  "backend": {"nvidia": "cuda", "amd": "vulkan", "intel": "vulkan", "apple": "metal"}.get(vendor, "cpu")},
    }


def _tone(path: Path, seconds: float = 0.3, sr: int = 16000) -> None:
    t = np.arange(int(round(seconds * sr))) / sr
    write_wav((0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), sr, path)


# --------------------------------------------------------------------------- registry / languages
class TestMayaRegistryAndLanguages(unittest.TestCase):
    def test_registry_entry_is_permissive_and_wired(self):
        entry = next(m for m in registry.MODELS if m["id"].startswith("Maya 2 Native"))
        self.assertEqual(entry["license"], "Apache-2.0")
        self.assertEqual(entry["license_class"], "permissive")
        self.assertIn("tts.backend: maya", entry["role"])
        self.assertIn("bn", entry["languages"])
        self.assertIn("no Urdu", entry["notes"])
        self.assertIn(entry, registry.stage_models("tts", Config()))
        self.assertNotIn(entry, registry.noncommercial_models())

    def test_noncommercial_candidates_are_described_truthfully(self):
        oa = next(m for m in registry.MODELS if m["id"].startswith("OpenAudio S1-mini"))
        self.assertEqual(oa["license_class"], "noncommercial")
        self.assertIn("NO Hindi", oa["languages"])
        self.assertIn("not usable", oa["role"])
        f5 = next(m for m in registry.MODELS if m["id"].startswith("F5-TTS"))
        self.assertEqual(f5["license_class"], "permissive")       # Hindi finetune is CC-BY-4.0
        self.assertIn("CC-BY-4.0", f5["license"])
        self.assertIn("NO Urdu finetune", f5["languages"])

    def test_maya_language_coverage(self):
        for code in ("hi", "bn", "en", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or", "as"):
            self.assertTrue(maya_supported(code), code)
        for code in ("tr", "ur", "sw", "fr", "zh"):
            self.assertFalse(maya_supported(code), code)


# --------------------------------------------------------------------------- hardware
class TestMayaHardware(unittest.TestCase):
    def test_explicit_maya_backend_runs_on_the_gpu(self):
        p = hardware.resolve(Config({"target_lang": "hi", "tts": {"backend": "maya", "device": "cuda"}}),
                             _info("nvidia", 16.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("maya", "cuda"))
        self.assertIn("tts=maya", hardware.describe(p))

    def test_auto_plan_is_unchanged_by_default(self):
        # Maya is an explicit option (A/B against VoxCPM2), not a silent replacement of the default
        p = hardware.resolve(Config({"target_lang": "hi"}), _info("nvidia", 16.0))
        self.assertEqual(p["tts_backend"], "voxcpm")

    def test_stage_plan_mentions_maya_on_big_cards(self):
        self.assertIn("maya2-native", hardware.stage_plan(16.0, "nvidia")["tts"])
        self.assertNotIn("maya2-native", hardware.stage_plan(6.0, "nvidia")["tts"])


# --------------------------------------------------------------------------- backend
class _FakeMayaBase:
    rec: dict = {}

    def __init__(self, model_id, max_seats):
        self.rec["init"].append((model_id, max_seats))

    @classmethod
    def from_pretrained(cls, model_id, **kw):
        cls.rec["from_pretrained"].append((model_id, dict(kw)))
        return cls(model_id, kw.get("max_seats"))

    def register_voice(self, name, **kw):
        self.rec["register"].append((name, dict(kw)))

    def generate(self, text, **kw):
        self.rec["generate"].append((text, dict(kw)))
        return np.full(2400, 0.1, dtype=np.float32)

    def close(self):
        self.rec["closed"] += 1


class TestMayaBackend(unittest.TestCase):
    def _install_fakes(self):
        rec = {"init": [], "from_pretrained": [], "register": [], "generate": [], "written": [], "closed": 0}

        class _TTS(_FakeMayaBase):
            pass

        _TTS.rec = rec
        fake_maya = types.ModuleType("maya3")
        fake_maya.Maya3TTS = _TTS
        fake_sf = types.ModuleType("soundfile")

        def _write(path, arr, sr):
            rec["written"].append((path, np.asarray(arr).copy(), sr))

        fake_sf.write = _write
        self._rec = rec
        return mock.patch.dict(sys.modules, {"maya3": fake_maya, "soundfile": fake_sf})

    def test_builtin_voice_skips_cloning(self):
        with self._install_fakes():
            b = tts_mod.MayaBackend(Config({"target_lang": "hi", "tts": {"maya_voice": "Abhay"}}))
            self.assertEqual(b.sr, 24000)
            self.assertEqual(self._rec["from_pretrained"], [("maya-research/maya2-native", {"max_seats": 1})])
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "sub" / "line.wav"
                b.synth("नमस्ते", out, ref={"audio": str(Path(d) / "ref.wav"), "text": "x"})
            self.assertEqual(self._rec["register"], [])
            text, kw = self._rec["generate"][0]
            self.assertEqual(text, "नमस्ते")
            self.assertEqual(kw, {"lang": "hi", "voice": "Abhay", "normalize": True})
            self.assertEqual(self._rec["written"][0][0], str(out))
            self.assertEqual(self._rec["written"][0][2], 24000)
            self.assertEqual(self._rec["written"][0][1].dtype, np.float32)

    def test_clones_each_speaker_reference_once(self):
        with self._install_fakes():
            b = tts_mod.MayaBackend(Config({"target_lang": "bn", "source_lang": "tr", "tts": {}}))
            with tempfile.TemporaryDirectory() as d:
                ref_a = {"audio": str(Path(d) / "a.wav"), "text": "नमस्ते दोस्तों"}
                ref_b = {"audio": str(Path(d) / "b.wav"), "text": "hello"}
                b.synth("নমস্কার", Path(d) / "1.wav", ref=ref_a)
                b.synth("আবার", Path(d) / "2.wav", ref=ref_a)
                b.synth("তৃতীয়", Path(d) / "3.wav", ref=ref_b)
            # Turkish reference is not a Maya language -> register lang falls back to "en"
            self.assertEqual(self._rec["register"][0],
                             ("dub_0", {"ref_audio": ref_a["audio"], "lang": "en", "ref_text": "नमस्ते दोस्तों"}))
            self.assertEqual(self._rec["register"][1],
                             ("dub_1", {"ref_audio": ref_b["audio"], "lang": "en", "ref_text": "hello"}))
            self.assertEqual(len(self._rec["register"]), 2)          # ref_a registered once, reused
            voices = [kw["voice"] for _, kw in self._rec["generate"]]
            self.assertEqual(voices, ["dub_0", "dub_0", "dub_1"])
            self.assertTrue(all(kw["lang"] == "bn" for _, kw in self._rec["generate"]))
            self.assertTrue(all(kw["normalize"] is True for _, kw in self._rec["generate"]))

    def test_register_lang_uses_a_maya_source_language(self):
        with self._install_fakes():
            b = tts_mod.MayaBackend(Config({"target_lang": "hi", "source_lang": "hi", "tts": {}}))
            with tempfile.TemporaryDirectory() as d:
                ref = {"audio": str(Path(d) / "a.wav"), "text": "नमस्ते"}
                b.synth("नमस्ते", Path(d) / "1.wav", ref=ref)
            self.assertEqual(self._rec["register"][0][1]["lang"], "hi")

    def test_no_reference_uses_the_default_builtin_voice(self):
        with self._install_fakes():
            b = tts_mod.MayaBackend(Config({"target_lang": "hi", "tts": {}}))
            with tempfile.TemporaryDirectory() as d:
                b.synth("नमस्ते", Path(d) / "1.wav", ref=None)
            self.assertEqual(self._rec["register"], [])
            self.assertEqual(self._rec["generate"][0][1]["voice"], "Ahana")

    def test_make_backend_dispatches_to_maya(self):
        with self._install_fakes():
            b = tts_mod.make_backend(Config({"tts": {"backend": "maya"}}))
            self.assertIsInstance(b, tts_mod.MayaBackend)


# --------------------------------------------------------------------------- guards / fallbacks / deps / refs
class _FakeVoiceBackend:
    def __init__(self):
        self.calls = 0

    def synth(self, text, out_path, ref=None):
        self.calls += 1
        _tone(Path(out_path), 0.2)


class TestMayaRunTts(unittest.TestCase):
    def test_unsupported_target_falls_back_to_edge(self):
        seen = []

        def fake_make(cfg):
            seen.append(cfg.get("tts.backend"))
            return _FakeVoiceBackend()

        cfg = Config({"target_lang": "tr", "tts": {"backend": "maya"}})
        lines = [{"id": 0, "speaker": "S0", "translation": "merhaba", "flags": []}]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tts_mod, "make_backend", fake_make), \
                mock.patch("builtins.print") as pr:
            out = tts_mod.run_tts(lines, {}, cfg, Path(d), Path(d) / "tts.json")
        self.assertEqual(seen, ["edge"])
        self.assertNotIn("tts_failed", out[0]["flags"])
        self.assertTrue(any("not a Maya 2 Native language" in " ".join(map(str, c.args)) for c in pr.call_args_list))

    def test_start_failure_falls_back_to_edge_draft(self):
        calls = []
        good = _FakeVoiceBackend()

        def fake_make(cfg):
            calls.append(cfg.get("tts.backend"))
            if cfg.get("tts.backend") == "maya":
                raise RuntimeError("no CUDA")
            return good

        cfg = Config({"target_lang": "hi", "tts": {"backend": "maya", "device": "cuda"}})
        lines = [{"id": 0, "speaker": "S0", "translation": "नमस्ते", "flags": []}]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tts_mod, "make_backend", fake_make):
            out = tts_mod.run_tts(lines, {}, cfg, Path(d), Path(d) / "tts.json")
        self.assertEqual(calls, ["maya", "edge"])
        self.assertEqual(good.calls, 1)
        self.assertNotIn("tts_failed", out[0]["flags"])

    def test_deps_install_maya3_from_git(self):
        specs = deps.required(["tts"], Config({"tts": {"backend": "maya"}}))
        self.assertIn(("maya3", "maya3[server] @ git+https://github.com/MayaResearch/maya2-native"), specs)
        self.assertIn(("soundfile", "soundfile"), specs)
        self.assertIn(("edge_tts", "edge-tts>=7.0"), specs)

    def test_bengali_maya_gets_clean_reference_clips(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            voc = work / "vocals_demucs.wav"
            _tone(voc)
            src = Path(d) / "in.mp4"
            src.write_bytes(b"x" * 100)
            cfg = Config({"target_lang": "bn", "tts": {"backend": "maya", "denoise_refs": "off"}})
            with mock.patch.object(render, "separate_stems", lambda *a, **k: {"bed": None, "vocals": voc}):
                out = tts_mod._clean_voice_source(src, work, cfg)
            self.assertEqual(Path(out), voc)


if __name__ == "__main__":
    unittest.main()
