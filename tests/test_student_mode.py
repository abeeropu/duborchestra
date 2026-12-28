"""Tests for "student mode" (`models.license: any`): license-tagged registry, non-commercial open
weights wired as opt-in/auto backends - XTTS-v2 clone (CPML), MMS-TTS open draft voice (CC-BY-NC),
DeepFilterNet3 reference denoise, Mel-Band RoFormer separation - plus translation context/gender
and the lip-sync plan file.

All heavy models are faked through sys.modules; ffmpeg is the only real dependency.
"""

from __future__ import annotations

import json
import subprocess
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
from duborchestra.stages import lipsync, render, tts as tts_mod  # noqa: E402
from duborchestra.stages.translate import _translate_into, build_prompt  # noqa: E402
from duborchestra.utils import bin_path, decode_audio, write_wav  # noqa: E402
from duborchestra.utils import denoise as denoise_mod  # noqa: E402

ANY = Config({"models": {"license": "any"}})


def _info(vendor="nvidia", vram=12.0, tdev="cuda", build="cuda", llama=True, ram=16.0):
    if vendor == "apple":
        tdev, build = "mps", "mps"
    if vendor == "none":
        vram, tdev, build = 0.0, "cpu", "cpu"
    return {
        "os": "Test", "machine": "x", "python": "3.11", "cpu_count": 8, "ram_gb": ram,
        "gpu": {"vendor": vendor, "name": "Test GPU" if vendor != "none" else "", "vram_gb": vram,
                "compute_cap": None, "driver_ok": True},
        "torch": {"installed": True, "version": "2.10.0",
                  "cuda": "12.6" if build == "cuda" else None, "hip": None, "xpu": None,
                  "build": build, "device": tdev},
        "llama": {"installed": llama, "gpu_offload": llama,
                  "backend": {"nvidia": "cuda", "amd": "vulkan", "intel": "vulkan", "apple": "metal"}.get(vendor, "cpu")},
    }


def _tone(path: Path, seconds: float, sr: int = 24000, amp: float = 0.2) -> None:
    t = np.arange(int(round(seconds * sr))) / sr
    write_wav((amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), sr, path)


# --------------------------------------------------------------------------- registry
class TestRegistry(unittest.TestCase):
    def test_entries_are_complete(self):
        self.assertGreaterEqual(len(registry.MODELS), 20)
        stages = {m["stage"] for m in registry.MODELS}
        for s in ("asr", "diarize", "translate", "tts", "lipsync", "separation", "denoise"):
            self.assertIn(s, stages)
        for m in registry.MODELS:
            for key in ("stage", "id", "license", "license_class", "languages", "vram_gb", "role", "notes"):
                self.assertIn(key, m)
            self.assertIn(m["license_class"], registry.LICENSE_CLASSES)

    def test_license_policy(self):
        self.assertFalse(registry.allow_noncommercial(Config()))
        self.assertFalse(registry.allow_noncommercial(Config({"models": {"license": "permissive"}})))
        for mode in ("any", "ANY", "student", "all", "noncommercial"):
            self.assertTrue(registry.allow_noncommercial(Config({"models": {"license": mode}})), mode)
        self.assertEqual(registry.license_mode(ANY), "any")
        self.assertEqual(registry.license_mode(Config()), "permissive")

    def test_stage_models_respect_the_policy(self):
        tts_perm = {m["id"] for m in registry.stage_models("tts", Config())}
        tts_any = {m["id"] for m in registry.stage_models("tts", ANY)}
        self.assertTrue(tts_perm <= tts_any)
        self.assertFalse(any("XTTS" in i or "MMS" in i for i in tts_perm))     # non-commercial hidden by default
        self.assertTrue(any("XTTS-v2" in i for i in tts_any))
        self.assertTrue(any("MMS-TTS" in i for i in tts_any))
        self.assertTrue(all(m["license_class"] == "permissive" for m in registry.stage_models("tts", Config())))
        self.assertGreaterEqual(len(registry.noncommercial_models()), 4)

    def test_table_marks_noncommercial(self):
        txt = "\n".join(registry.table(Config()))
        self.assertIn("license policy: permissive", txt)
        self.assertIn("(!) non-commercial", txt)
        self.assertIn("XTTS-v2", txt)
        txt_any = "\n".join(registry.table(ANY))
        self.assertIn("license policy: any", txt_any)


# --------------------------------------------------------------------------- hardware / plan
class TestStudentHardwarePlan(unittest.TestCase):
    def test_permissive_behaviour_is_unchanged(self):
        p = hardware.resolve(Config({"target_lang": "hi"}), _info("nvidia", 4.0, ram=8.0))
        self.assertEqual(p["tts_backend"], "edge")
        self.assertEqual(p["license"], "permissive")
        self.assertNotIn("licenses=any", hardware.describe(p))
        p2 = hardware.resolve(Config({"target_lang": "ur"}), _info("nvidia", 12.0))
        self.assertEqual(p2["tts_backend"], "edge")

    def test_student_mode_small_gpu_gets_xtts_clone(self):
        p = hardware.resolve(Config({"models": {"license": "any"}, "target_lang": "hi"}),
                             _info("nvidia", 4.0, ram=8.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("xtts", "cuda"))
        self.assertEqual(p["license"], "any")
        self.assertIn("tts=xtts", hardware.describe(p))
        self.assertIn("licenses=any", hardware.describe(p))

    def test_student_mode_cpu_pc_gets_xtts_on_cpu(self):
        p = hardware.resolve(Config({"models": {"license": "any"}, "target_lang": "tr"}), _info(vendor="none", ram=8.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("xtts", "cpu"))

    def test_student_mode_keeps_the_better_permissive_choices(self):
        # 12 GB GPU: VoxCPM2 (Apache) stays the clone; 6 GB: Chatterbox (MIT) stays before XTTS
        def fresh(**over):
            return Config({"models": {"license": "any"}, **over})

        self.assertEqual(hardware.resolve(fresh(), _info("nvidia", 12.0))["tts_backend"], "voxcpm")
        self.assertEqual(hardware.resolve(fresh(), _info("nvidia", 6.0))["tts_backend"], "chatterbox")
        # 4 GB GPU + 16 GB RAM: the VoxCPM2 CPU-RAM clone (quality) is still preferred over XTTS on GPU
        p = hardware.resolve(fresh(), _info("nvidia", 4.0, ram=16.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("voxcpm", "cpu"))

    def test_student_mode_open_draft_voice_for_urdu_and_bengali(self):
        for lang, gpu in (("ur", 12.0), ("bn", 0.0)):
            p = hardware.resolve(Config({"models": {"license": "any"}, "target_lang": lang}),
                                 _info("nvidia", gpu) if gpu else _info(vendor="none", ram=8.0))
            self.assertEqual((p["tts_backend"], p["tts_device"]), ("mms", "cpu"), lang)
        # a clone-less language with no MMS entry (e.g. Japanese is an XTTS language -> xtts; unknown -> edge)
        p = hardware.resolve(Config({"models": {"license": "any"}, "target_lang": "ja"}), _info("nvidia", 4.0, ram=8.0))
        self.assertEqual(p["tts_backend"], "xtts")
        p2 = hardware.resolve(Config({"models": {"license": "any"}, "target_lang": "sw"}), _info("nvidia", 12.0))
        self.assertEqual(p2["tts_backend"], "voxcpm")                 # sw is a VoxCPM2 language

    def test_stage_plan_mentions_student_options(self):
        perm = hardware.stage_plan(6.0, "nvidia")
        anyp = hardware.stage_plan(6.0, "nvidia", noncommercial=True)
        self.assertEqual(perm["license"], "permissive")
        self.assertEqual(anyp["license"], "any")
        self.assertIn("chatterbox", perm["tts"])
        self.assertIn("XTTS-v2", anyp["tts"])
        self.assertIn("MMS-TTS", anyp["tts"])
        self.assertIn("RoFormer", anyp["bed"])
        p = hardware.resolve(ANY, _info("nvidia", 12.0))
        self.assertEqual(p["plan"]["license"], "any")

    def test_explicit_backend_is_honoured(self):
        p = hardware.resolve(Config({"models": {"license": "any"}, "tts": {"backend": "xtts"}}), _info("nvidia", 12.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("xtts", "cuda"))
        p2 = hardware.resolve(Config({"tts": {"backend": "mms"}}), _info("nvidia", 12.0))
        self.assertEqual((p2["tts_backend"], p2["tts_device"]), ("mms", "cpu"))


# --------------------------------------------------------------------------- XTTS backend
class TestXttsBackend(unittest.TestCase):
    def _fakes(self, cuda=True):
        rec = {"models": [], "to": [], "calls": []}

        class _TTS:
            def __init__(self, model):
                rec["models"].append(model)
                self.model = model

            def to(self, dev):
                rec["to"].append(dev)
                return self

            def tts_to_file(self, **kw):
                rec["calls"].append(kw)
                Path(kw["file_path"]).parent.mkdir(parents=True, exist_ok=True)
                Path(kw["file_path"]).write_bytes(b"RIFF" + b"\0" * 100)

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        fake_tts = types.ModuleType("TTS")
        fake_api = types.ModuleType("TTS.api")
        fake_api.TTS = _TTS
        fake_tts.api = fake_api
        self._rec = rec
        return mock.patch.dict(sys.modules, {"torch": fake_torch, "TTS": fake_tts, "TTS.api": fake_api})

    def test_synth_clones_with_reference_and_language_code(self):
        with self._fakes(cuda=True), tempfile.TemporaryDirectory() as d:
            b = tts_mod.XttsBackend(Config({"target_lang": "tr", "tts": {"device": "cuda"}}))
            self.assertEqual(b.device, "cuda")
            self.assertEqual(b.sr, 24000)
            out = Path(d) / "line.wav"
            b.synth("Merhaba", out, ref={"audio": str(Path(d) / "ref.wav")})
            kw = self._rec["calls"][-1]
            self.assertEqual(kw["language"], "tr")
            self.assertEqual(kw["speaker_wav"], str(Path(d) / "ref.wav"))
            self.assertEqual(kw["file_path"], str(out))
            self.assertEqual(self._rec["models"], ["tts_models/multilingual/multi-dataset/xtts_v2"])
            self.assertEqual(self._rec["to"], ["cuda"])

    def test_zh_maps_to_zh_cn_and_no_ref_omits_speaker_wav(self):
        with self._fakes(cuda=False), tempfile.TemporaryDirectory() as d:
            b = tts_mod.XttsBackend(Config({"target_lang": "zh", "tts": {"device": "cuda"}}))
            self.assertEqual(b.device, "cpu")                  # cuda requested but torch has no CUDA -> cpu
            b.synth("你好", Path(d) / "x.wav", ref=None)
            kw = self._rec["calls"][-1]
            self.assertEqual(kw["language"], "zh-cn")
            self.assertNotIn("speaker_wav", kw)

    def test_make_backend_dispatches(self):
        with self._fakes():
            b = tts_mod.make_backend(Config({"tts": {"backend": "xtts", "device": "cpu"}}))
            self.assertIsInstance(b, tts_mod.XttsBackend)
            self.assertEqual(b.device, "cpu")


# --------------------------------------------------------------------------- MMS backend
class _FakeWav:
    def __init__(self, arr):
        self.arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class TestMmsBackend(unittest.TestCase):
    def _fakes(self, fail=False):
        rec = {"tokenizer_repo": [], "model_repo": [], "texts": [], "written": []}
        outer = self

        class _Tok:
            def __call__(self, text, return_tensors="pt"):
                rec["texts"].append((text, return_tensors))
                return {"input_ids": [[1, 2, 3]]}

        class _Model:
            config = types.SimpleNamespace(sampling_rate=16000)

            def to(self, dev):
                rec["dev"] = dev
                return self

            def eval(self):
                return self

            def __call__(self, **kw):
                if fail:
                    raise RuntimeError("boom")
                return types.SimpleNamespace(waveform=_FakeWav(np.zeros(1600, dtype=np.float32)))

        class _AutoTokenizer:
            @staticmethod
            def from_pretrained(repo):
                rec["tokenizer_repo"].append(repo)
                return _Tok()

        class _VitsModel:
            @staticmethod
            def from_pretrained(repo):
                rec["model_repo"].append(repo)
                return _Model()

        fake_tr = types.ModuleType("transformers")
        fake_tr.AutoTokenizer = _AutoTokenizer
        fake_tr.VitsModel = _VitsModel
        fake_sf = types.ModuleType("soundfile")

        def _write(path, arr, sr):
            rec["written"].append((path, np.asarray(arr).shape, sr))
            Path(path).write_bytes(b"RIFF" + b"\0" * 100)

        fake_sf.write = _write
        outer._rec = rec
        return mock.patch.dict(sys.modules, {"transformers": fake_tr, "soundfile": fake_sf})

    def test_urdu_repo_and_synthesis(self):
        with self._fakes(), tempfile.TemporaryDirectory() as d:
            b = tts_mod.MmsBackend(Config({"target_lang": "ur"}))
            self.assertEqual(b.sr, 16000)
            self.assertEqual(self._rec["tokenizer_repo"], ["facebook/mms-tts-urd-script_arabic"])
            self.assertEqual(self._rec["model_repo"], ["facebook/mms-tts-urd-script_arabic"])
            out = Path(d) / "u.wav"
            b.synth("ہیلو", out, ref=None)
            self.assertEqual(self._rec["texts"][-1], ("ہیلو", "pt"))
            self.assertEqual(self._rec["written"][-1][2], 16000)
            self.assertEqual(self._rec["written"][-1][1], (1600,))
            self.assertEqual(self._rec["dev"], "cpu")

    def test_bengali_and_override(self):
        with self._fakes():
            b = tts_mod.MmsBackend(Config({"target_lang": "bn"}))
            self.assertEqual(b.sr, 16000)
            self.assertEqual(self._rec["model_repo"][-1], "facebook/mms-tts-ben")
            tts_mod.MmsBackend(Config({"target_lang": "xx", "tts": {"mms_model": "facebook/mms-tts-urd-script_arabic"}}))
            self.assertEqual(self._rec["model_repo"][-1], "facebook/mms-tts-urd-script_arabic")

    def test_unknown_language_raises(self):
        with self._fakes():
            with self.assertRaises(ValueError):
                tts_mod.MmsBackend(Config({"target_lang": "xx"}))

    def test_make_backend_dispatch(self):
        with self._fakes():
            b = tts_mod.make_backend(Config({"target_lang": "ur", "tts": {"backend": "mms"}}))
            self.assertIsInstance(b, tts_mod.MmsBackend)


# --------------------------------------------------------------------------- run_tts guards
class TestRunTtsStudentGuards(unittest.TestCase):
    def _run(self, cfg):
        import wave

        seen = {}

        class FakeBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                with wave.open(str(out_path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\x00\x00" * 2400)

        def fake_make(c):
            seen["backend"] = c.get("tts.backend")
            return FakeBackend()

        buf = __import__("io").StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", fake_make), \
             __import__("contextlib").redirect_stdout(buf):
            tts_mod.run_tts(
                [{"id": 0, "speaker": "S0", "text": "hi", "translation": "नमस्ते", "flags": []}], {},
                cfg, Path(d), Path(d) / "06_tts.json",
            )
        return seen, buf.getvalue()

    def test_xtts_without_language_falls_back_to_edge(self):
        seen, log = self._run(Config({"target_lang": "bn", "tts": {"backend": "xtts"}}))
        self.assertEqual(seen["backend"], "edge")
        self.assertIn("not an XTTS-v2 language", log)

    def test_mms_without_model_falls_back_to_edge(self):
        # French: no MMS repo, but Edge has fr-FR voices -> draft fallback works
        seen, log = self._run(Config({"target_lang": "fr", "tts": {"backend": "mms"}}))
        self.assertEqual(seen["backend"], "edge")
        self.assertIn("no MMS-TTS model", log)

    def test_unknown_target_without_any_voice_fails_closed(self):
        with self.assertRaises(ValueError):
            self._run(Config({"target_lang": "xx", "tts": {"backend": "mms"}}))

    def test_mms_urdu_stays_mms(self):
        seen, log = self._run(Config({"target_lang": "ur", "tts": {"backend": "mms"}}))
        self.assertEqual(seen["backend"], "mms")
        self.assertNotIn("Edge draft", log)


# --------------------------------------------------------------------------- deps
class TestStudentDeps(unittest.TestCase):
    def test_xtts_specs(self):
        specs = deps.required(["tts"], Config({"tts": {"backend": "xtts"}}))
        self.assertIn(("TTS", "coqui-tts"), specs)
        self.assertIn(("soundfile", "soundfile"), specs)
        self.assertIn(("edge_tts", "edge-tts>=7.0"), specs)

    def test_mms_specs(self):
        specs = deps.required(["tts"], Config({"tts": {"backend": "mms"}}))
        self.assertIn(("transformers", "transformers>=4.33"), specs)
        self.assertIn(("soundfile", "soundfile"), specs)

    def test_denoise_specs_only_when_opted_in(self):
        self.assertNotIn(("df", "deepfilternet"), deps.required(["tts"], Config()))
        specs = deps.required(["tts"], Config({"tts": {"denoise_refs": True}}))
        self.assertIn(("df", "deepfilternet"), specs)

    def test_roformer_specs(self):
        self.assertNotIn(("audio_separator", "audio-separator"), deps.required(["render"], Config()))
        specs = deps.required(["render"], Config({"render": {"bed_separator": "roformer"}}))
        self.assertIn(("audio_separator", "audio-separator"), specs)
        self.assertIn(("demucs", "demucs>=4.0"), specs)        # Demucs stays as the fallback


# --------------------------------------------------------------------------- translation prompt
class TestTranslationContextAndGender(unittest.TestCase):
    def test_prompt_has_context_and_gender(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi",
                      "translate": {"speaker_genders": {"S0": "female", "S1": "male"}}})
        batch = [{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba", "speaker": "S0", "max_chars": 20}]
        p = build_prompt(batch, cfg, {"before": "Önceki cümle", "after": "Sonraki cümle"})
        self.assertIn("Speaker genders: S0 = female, S1 = male", p)
        self.assertIn("grammatical gender", p)
        self.assertIn('"speaker": "S0"', p)
        self.assertIn("Context for meaning only", p)
        self.assertIn("before: Önceki cümle", p)
        self.assertIn("after: Sonraki cümle", p)
        # defaults: no gender block, no speaker field, no context block
        p2 = build_prompt(batch, Config({"source_lang": "tr", "target_lang": "hi"}))
        self.assertNotIn("Speaker genders", p2)
        self.assertNotIn('"speaker"', p2)
        self.assertNotIn("Context for meaning only", p2)

    def test_translate_into_passes_neighbouring_lines_as_context(self):
        prompts = []

        class _T:
            def chat(self, prompt):
                prompts.append(prompt)
                m = json.loads(prompt.split("Segments JSON:\n", 1)[1])
                return json.dumps([{"id": it["id"], "text": "अ" + it["text"]} for it in m])

        cfg = Config({"source_lang": "tr", "target_lang": "hi", "translate": {"batch_size": 1}})
        lines = [{"id": i, "start": float(i * 2), "end": float(i * 2 + 2), "text": t, "flags": [], "max_chars": 40}
                 for i, t in enumerate(["bir", "iki", "uc"])]
        _translate_into(_T(), lines, cfg)
        self.assertEqual(len(prompts), 3)
        self.assertIn("after: iki", prompts[0])
        self.assertNotIn("before:", prompts[0])
        self.assertIn("before: bir", prompts[1])
        self.assertIn("after: uc", prompts[1])
        self.assertIn("before: iki", prompts[2])
        self.assertNotIn("after:", prompts[2])
        # context_lines: 0 turns it off
        prompts.clear()
        lines2 = [dict(ln, flags=[], translation=None) for ln in lines]
        _translate_into(_T(), lines2, Config({"source_lang": "tr", "target_lang": "hi",
                                              "translate": {"batch_size": 1, "context_lines": 0}}))
        self.assertTrue(all("Context for meaning only" not in p for p in prompts))


# --------------------------------------------------------------------------- denoise refs
class TestDenoiseRefs(unittest.TestCase):
    def _fakes(self, fail=False):
        rec = {"enhance": 0, "saved": []}

        class _State:
            def sr(self):
                return 16000

        fake_df = types.ModuleType("df")
        fake_enh = types.ModuleType("df.enhance")
        fake_enh.init_df = lambda: (object(), _State(), None)
        fake_enh.load_audio = lambda path, sr=16000: (np.zeros(1600, dtype=np.float32), sr)

        def _enhance(model, state, audio):
            rec["enhance"] += 1
            if fail:
                raise RuntimeError("boom")
            return np.asarray(audio) * 0.5

        def _save(path, out, sr):
            rec["saved"].append((path, sr))
            Path(path).write_bytes(b"RIFF" + b"\0" * 2000)

        fake_enh.enhance = _enhance
        fake_enh.save_audio = _save
        fake_df.enhance = fake_enh
        fake_torch = types.ModuleType("torch")
        self._rec = rec
        return mock.patch.dict(sys.modules, {"df": fake_df, "df.enhance": fake_enh, "torch": fake_torch})

    def test_denoise_wav_writes_and_caches(self):
        with self._fakes(), tempfile.TemporaryDirectory() as d:
            src = Path(d) / "voc.wav"
            _tone(src, 0.5, sr=16000)
            dst = Path(d) / "clean.wav"
            self.assertEqual(denoise_mod.denoise_wav(src, dst), dst)
            self.assertTrue(dst.exists() and dst.stat().st_size > 1000)
            self.assertEqual(len(self._rec["saved"]), 1)
            # second call: dst is newer than src -> cached, no second enhance
            self.assertEqual(denoise_mod.denoise_wav(src, dst), dst)
            self.assertEqual(self._rec["enhance"], 1)

    def test_denoise_wav_failure_returns_none(self):
        with self._fakes(fail=True), tempfile.TemporaryDirectory() as d:
            src = Path(d) / "voc.wav"
            _tone(src, 0.5, sr=16000)
            self.assertIsNone(denoise_mod.denoise_wav(src, Path(d) / "clean.wav"))

    def test_clean_voice_source_uses_denoised_reference(self):
        with self._fakes(), tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            voc = work / "vocals_demucs.wav"
            _tone(voc, 0.5, sr=16000)
            src = Path(d) / "in.mp4"
            src.write_bytes(b"x" * 100)
            cfg = Config({"target_lang": "hi", "tts": {"backend": "voxcpm"}})
            with mock.patch.object(render, "separate_stems", lambda *a, **k: {"bed": None, "vocals": voc}):
                out = tts_mod._clean_voice_source(src, work, cfg)
            self.assertEqual(Path(out), work / "vocals_denoised.wav")

    def test_denoise_can_be_switched_off(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            voc = work / "vocals_demucs.wav"
            _tone(voc, 0.5, sr=16000)
            src = Path(d) / "in.mp4"
            src.write_bytes(b"x" * 100)
            cfg = Config({"target_lang": "hi", "tts": {"backend": "voxcpm", "denoise_refs": "off"}})
            with mock.patch.object(render, "separate_stems", lambda *a, **k: {"bed": None, "vocals": voc}):
                out = tts_mod._clean_voice_source(src, work, cfg)
            self.assertEqual(Path(out), voc)

    def test_xtts_and_chatterbox_also_get_clean_references(self):
        for backend in ("xtts", "chatterbox"):
            with tempfile.TemporaryDirectory() as d:
                work = Path(d) / "work"
                work.mkdir()
                voc = work / "vocals_demucs.wav"
                _tone(voc, 0.5, sr=16000)
                src = Path(d) / "in.mp4"
                src.write_bytes(b"x" * 100)
                cfg = Config({"target_lang": "hi", "tts": {"backend": backend, "denoise_refs": "off"}})
                with mock.patch.object(render, "separate_stems", lambda *a, **k: {"bed": None, "vocals": voc}):
                    out = tts_mod._clean_voice_source(src, work, cfg)
                self.assertEqual(Path(out), voc, backend)

    def test_draft_backends_skip_clean_references(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            src = Path(d) / "in.mp4"
            src.write_bytes(b"x" * 100)
            for backend, lang in (("edge", "hi"), ("mms", "ur")):
                cfg = Config({"target_lang": lang, "tts": {"backend": backend}})
                with mock.patch.object(render, "separate_stems", side_effect=AssertionError("must not separate")):
                    self.assertEqual(tts_mod._clean_voice_source(src, work, cfg), src)


# --------------------------------------------------------------------------- RoFormer separation
class TestRoformerSeparation(unittest.TestCase):
    def _fakes(self, fail=False, only_vocals=False):
        rec = {"model": [], "inputs": [], "calls": 0}

        class _Separator:
            def __init__(self, output_dir=None, output_format=None):
                self.out = Path(output_dir)
                self.out.mkdir(parents=True, exist_ok=True)
                rec["output_dir"] = str(self.out)

            def load_model(self, model_filename=None):
                rec["model"].append(model_filename)

            def separate(self, path):
                rec["calls"] += 1
                rec["inputs"].append(path)
                if fail:
                    raise RuntimeError("CUDA out of memory")
                base = self.out / "in"
                v = self.out / "in_(Vocals)_model.wav"
                _tone(v, 1.0, sr=44100, amp=0.2)
                files = [str(v)]
                if not only_vocals:
                    i = self.out / "in_(Instrumental)_model.wav"
                    _tone(i, 1.0, sr=44100, amp=0.1)
                    files.append(str(i))
                return files

        fake_pkg = types.ModuleType("audio_separator")
        fake_sep = types.ModuleType("audio_separator.separator")
        fake_sep.Separator = _Separator
        fake_pkg.separator = fake_sep
        self._rec = rec
        return mock.patch.dict(sys.modules, {"audio_separator": fake_pkg, "audio_separator.separator": fake_sep})

    def test_roformer_stems_are_cached(self):
        with self._fakes(), tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.wav"
            _tone(src, 1.0, sr=44100)
            work = Path(d) / "work"
            work.mkdir()
            cfg = Config({"render": {"bed_separator": "roformer"}})
            res = render.separate_stems(src, work, cfg, log=lambda *a: None)
            self.assertEqual(Path(res["bed"]), work / "bed_roformer.wav")
            self.assertEqual(Path(res["vocals"]), work / "vocals_roformer.wav")
            self.assertTrue(res["bed"].exists() and res["vocals"].exists())
            self.assertEqual(self._rec["model"], ["model_mel_band_roformer_ep_317_sdr_12.9755.ckpt"])
            self.assertEqual(self._rec["inputs"], [str(src)])
            bed = decode_audio(res["bed"], sr=44100)
            self.assertGreater(len(bed), 44100 * 0.9)
            # second call: cached, separator not run again
            render.separate_stems(src, work, cfg, log=lambda *a: None)
            self.assertEqual(self._rec["calls"], 1)

    def test_vocals_only_result_uses_mix_minus_vocals(self):
        with self._fakes(only_vocals=True), tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.wav"
            _tone(src, 1.0, sr=44100)
            work = Path(d) / "work"
            work.mkdir()
            res = render.separate_stems(src, work, Config({"render": {"bed_separator": "roformer"}}), log=lambda *a: None)
            self.assertTrue(Path(res["bed"]).exists())
            self.assertGreater(Path(res["bed"]).stat().st_size, 1000)

    def test_failure_falls_back_to_demucs_path(self):
        logs = []
        with self._fakes(fail=True), tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.wav"
            _tone(src, 1.0, sr=44100)
            work = Path(d) / "work"
            work.mkdir()
            # Demucs is not installed in this test env -> the Demucs attempt returns None stems (never raises)
            res = render.separate_stems(src, work, Config({"render": {"bed_separator": "roformer"}}), log=logs.append)
            self.assertIsNone(res["bed"])
            self.assertIsNone(res["vocals"])
            self.assertTrue(any("RoFormer separation failed" in ln for ln in logs), logs)

    def test_auto_mode_skips_roformer_when_package_missing(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.dict(sys.modules, {"audio_separator": None, "audio_separator.separator": None}):
            src = Path(d) / "in.wav"
            _tone(src, 1.0, sr=44100)
            work = Path(d) / "work"
            work.mkdir()
            logs = []
            res = render.separate_stems(src, work, Config({"render": {"bed_separator": "auto"}}), log=logs.append)
            self.assertIsNone(res["bed"])
            self.assertFalse(any("RoFormer" in ln for ln in logs), logs)

    def test_demucs_is_still_the_default(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.wav"
            _tone(src, 1.0, sr=44100)
            work = Path(d) / "work"
            work.mkdir()
            logs = []
            with mock.patch.object(render, "_roformer_stems", side_effect=AssertionError("must not call roformer")):
                render.separate_stems(src, work, Config(), log=logs.append)
            self.assertTrue(any("Demucs" in ln or "vocal separation unavailable" in ln for ln in logs), logs)


# --------------------------------------------------------------------------- lip-sync plan
class TestLipsyncPlan(unittest.TestCase):
    def test_plan_placeholder_and_file(self):
        cfg = Config({"lipsync": {"command": ["tool", "--plan", "{plan}", "--out", "{out}"]}})
        cmd = lipsync.lipsync_command(cfg, "v.mp4", "a.wav", "o.mp4", "w", Path("/x/lipsync_plan.json"))
        self.assertEqual(cmd, ["tool", "--plan", str(Path("/x/lipsync_plan.json")), "--out", "o.mp4"])
        cmd2 = lipsync.lipsync_command(cfg, "v.mp4", "a.wav", "o.mp4", "w")
        self.assertEqual(cmd2[2], "")                     # no plan -> empty placeholder, never the literal {plan}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "render"
            out.mkdir()
            code = "import sys, pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'x' * 2000)"
            cfg = Config({"lipsync": {"enabled": True, "command": [sys.executable, "-c", code, "{out}"]}})
            plan = {"total_new": 2.0, "shots": [{"new_start": 0.0, "new_end": 2.0}],
                    "lines": [{"id": 0, "speaker": "S0", "new_start": 0.2, "new_end": 1.5}]}
            r = lipsync.run_lipsync(Path(d) / "final.mp4", Path(d) / "a.wav", out, Path(d), cfg, plan=plan, log=lambda *a: None)
            self.assertTrue(r["applied"])
            saved = json.loads((out / "lipsync_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, plan)

    def test_run_render_writes_the_plan_for_the_tool(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "in.mp4"
            subprocess.run([bin_path("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
                            "-i", "testsrc=size=160x120:rate=25:duration=2", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(src)], check=True, capture_output=True)
            from duborchestra.stages.align import solve_timeline
            from duborchestra.utils import probe
            meta = probe(src)
            wav = d / "line.wav"
            _tone(wav, 1.0, sr=24000, amp=0.3)
            lines = [{"id": 0, "speaker": "S0", "start": 0.1, "end": 1.0, "text": "x", "translation": "x",
                      "audio_path": str(wav), "audio_dur": 1.0, "flags": []}]
            timeline = solve_timeline(lines, [{"start": 0.0, "end": 2.0}], {"min_gap": 0.12})
            code = "import sys, shutil; shutil.copyfile(sys.argv[1], sys.argv[2])"
            cfg = Config({"render": {"bed": "none", "loudnorm": False},
                          "subtitles": {"burn": False, "language": "none"},
                          "lipsync": {"enabled": True, "command": [sys.executable, "-c", code, "{video}", "{out}", "{plan}"]}})
            out = d / "render"
            work = d / "work"
            work.mkdir()
            report = render.run_render(src, meta, timeline, cfg, out, work)["report"]
            self.assertTrue(report["qa"]["lipsync"]["applied"])
            plan = json.loads((out / "lipsync_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["total_new"], timeline["total_new"])
            self.assertEqual(plan["lines"][0]["speaker"], "S0")
            self.assertAlmostEqual(plan["lines"][0]["new_start"], timeline["lines"][0]["new_start"])
            self.assertEqual(len(plan["shots"]), len(timeline["shots"]))


if __name__ == "__main__":
    unittest.main()
