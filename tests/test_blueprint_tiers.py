"""Tests for the blueprint hardware tiers (6/8/12/16/24 GB + CPU) and the low-VRAM Chatterbox clone.

No GPU, no downloads: hardware facts are injected like in test_update_hardware.py, and the
chatterbox / torch / soundfile modules are faked through sys.modules.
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

from duborchestra import deps, hardware  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.stages import tts as tts_mod  # noqa: E402


def _info(vendor="none", vram=0.0, tdev="cpu", build="cpu", llama=True, ram=16.0):
    if vendor == "apple":
        tdev, build = "mps", "mps"
    return {
        "os": "Test", "machine": "x", "python": "3.11", "cpu_count": 8, "ram_gb": ram,
        "gpu": {"vendor": vendor, "name": "Test GPU" if vendor != "none" else "", "vram_gb": vram,
                "compute_cap": None, "driver_ok": True},
        "torch": {"installed": True, "version": "2.10.0",
                  "cuda": "12.6" if build == "cuda" else None,
                  "hip": "6.4" if build == "rocm" else None,
                  "xpu": "2026.0" if build == "xpu" else None,
                  "build": build, "device": tdev},
        "llama": {"installed": llama, "gpu_offload": llama,
                  "backend": {"nvidia": "cuda", "amd": "vulkan", "intel": "vulkan", "apple": "metal"}.get(vendor, "cpu")},
    }


class TestTiers(unittest.TestCase):
    def test_tier_buckets(self):
        self.assertEqual(hardware.tier_for(0.0, "none"), "cpu")
        self.assertEqual(hardware.tier_for(0.0, "nvidia"), "cpu")
        self.assertEqual(hardware.tier_for(4.0, "nvidia"), "cpu")       # too small for a clone on the card
        self.assertEqual(hardware.tier_for(4.5, "nvidia"), "6g")
        self.assertEqual(hardware.tier_for(6.0, "nvidia"), "6g")
        self.assertEqual(hardware.tier_for(7.0, "nvidia"), "8g")
        self.assertEqual(hardware.tier_for(8.0, "nvidia"), "8g")
        self.assertEqual(hardware.tier_for(10.0, "nvidia"), "12g")
        self.assertEqual(hardware.tier_for(12.0, "nvidia"), "12g")
        self.assertEqual(hardware.tier_for(14.0, "nvidia"), "16g")
        self.assertEqual(hardware.tier_for(16.0, "nvidia"), "16g")
        self.assertEqual(hardware.tier_for(20.0, "nvidia"), "24g")
        self.assertEqual(hardware.tier_for(48.0, "nvidia"), "24g")
        self.assertEqual(hardware.tier_for(8.0, "apple"), "8g")          # unified memory counts as VRAM

    def test_every_tier_has_a_complete_plan(self):
        for tier in ("cpu", "6g", "8g", "12g", "16g", "24g"):
            plan = hardware.stage_plan({"cpu": 0, "6g": 6, "8g": 8, "12g": 12, "16g": 16, "24g": 24}[tier],
                                       "none" if tier == "cpu" else "nvidia")
            self.assertEqual(plan["tier"], tier)
            for key in ("asr", "translate", "tts", "lipsync", "bed"):
                self.assertIn(key, plan)
                self.assertIsInstance(plan[key], str)
            self.assertTrue(plan["tts"] and plan["asr"] and plan["translate"])

    def test_plan_matches_the_card(self):
        self.assertIn("chatterbox", hardware.stage_plan(6.0, "nvidia")["tts"])
        self.assertIn("voxcpm", hardware.stage_plan(12.0, "nvidia")["tts"])
        self.assertIn("30B", hardware.stage_plan(24.0, "nvidia")["translate"])
        self.assertIn("edge", hardware.stage_plan(0.0, "none")["tts"])
        self.assertIn("musetalk", hardware.stage_plan(6.0, "nvidia")["lipsync"])   # 6 GB: MuseTalk 1.5 fp16, batch <= 4
        self.assertIn("musetalk", hardware.stage_plan(8.0, "nvidia")["lipsync"])
        self.assertIn("latentsync-1.6", hardware.stage_plan(24.0, "nvidia")["lipsync"])
        self.assertEqual(hardware.stage_plan(0.0, "none")["lipsync"], "")            # CPU: no lip-sync engine

    def test_lipsync_engine_by_vram(self):
        self.assertEqual(hardware.lipsync_engine(6.0, "nvidia"), "musetalk")
        self.assertEqual(hardware.lipsync_engine(8.0, "nvidia"), "musetalk")
        self.assertEqual(hardware.lipsync_engine(12.0, "nvidia"), "musetalk")
        self.assertEqual(hardware.lipsync_engine(16.0, "nvidia"), "musetalk")
        self.assertEqual(hardware.lipsync_engine(24.0, "nvidia"), "latentsync")
        self.assertEqual(hardware.lipsync_engine(2.0, "nvidia"), "")         # 2 GB laptop card: no lip-sync engine
        self.assertEqual(hardware.lipsync_engine(0.0, "none"), "")
        self.assertEqual(hardware.lipsync_engine(16.0, "apple"), "")         # both engines are CUDA-only
        p = hardware.resolve(Config(), _info("nvidia", 12.0, tdev="cuda", build="cuda"))
        self.assertEqual(p["lipsync_engine"], "musetalk")
        self.assertIn("lipsync=musetalk", hardware.describe(p))
        p = hardware.resolve(Config(), _info("nvidia", 24.0, tdev="cuda", build="cuda"))
        self.assertEqual(p["lipsync_engine"], "latentsync")
        self.assertIn("lipsync=latentsync", hardware.describe(p))
        p = hardware.resolve(Config(), _info())
        self.assertEqual(p["lipsync_engine"], "")
        self.assertIn("lipsync=off", hardware.describe(p))

    def test_resolve_reports_tier_and_plan(self):
        for vram, tier, tts in ((6.0, "6g", "chatterbox"), (8.0, "8g", "voxcpm"), (12.0, "12g", "voxcpm"),
                                (16.0, "16g", "voxcpm"), (24.0, "24g", "voxcpm")):
            p = hardware.resolve(Config(), _info("nvidia", vram, tdev="cuda", build="cuda"))
            self.assertEqual(p["tier"], tier)
            self.assertEqual(p["tts_backend"], tts)
            self.assertEqual(p["plan"]["tier"], tier)
            self.assertEqual(p["plan"]["vram_gb"], vram)
            self.assertIn(f"tier={tier}", hardware.describe(p))
        p = hardware.resolve(Config(), _info())
        self.assertEqual(p["tier"], "cpu")
        self.assertEqual(p["tts_backend"], "edge")
        self.assertIn("tier=cpu", hardware.describe(p))

    def test_cpu_tier_keeps_the_cpu_clone_when_asked(self):
        p = hardware.resolve(Config({"tts": {"device": "cpu"}}), _info(ram=16.0))
        self.assertEqual(p["tier"], "cpu")
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("voxcpm", "cpu"))
        self.assertIn("tts=voxcpm", hardware.describe(p))
        self.assertNotIn("(cpu-ram)", hardware.describe(p))      # CPU is the natural device on a CPU-only box


class TestChatterboxDeps(unittest.TestCase):
    def test_required_specs(self):
        specs = deps.required(["tts"], Config({"tts": {"backend": "chatterbox"}}))
        self.assertIn(("chatterbox", "chatterbox-tts"), specs)
        self.assertIn(("soundfile", "soundfile"), specs)
        self.assertIn(("edge_tts", "edge-tts>=7.0"), specs)
        self.assertNotIn(("voxcpm", "voxcpm"), specs)

    def test_defaults(self):
        c = Config()
        self.assertEqual(c.get("tts.chatterbox_model"), "ResembleAI/chatterbox")
        self.assertEqual(c.get("tts.exaggeration"), 0.5)
        self.assertEqual(c.get("tts.cfg_weight"), 0.5)


class _FakeWav:
    def __init__(self, arr):
        self.arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class TestChatterboxBackend(unittest.TestCase):
    def _install_fakes(self, *, cuda=True, strict_kwargs=True, from_pretrained_typeerror=False,
                       fail_generate=False):
        rec = {"from_pretrained": [], "generate": [], "written": []}
        outer = self

        class _Model:
            sr = 24000

            def generate(self, text, **kw):
                rec["generate"].append((text, dict(kw)))
                if fail_generate:
                    raise RuntimeError("CUDA out of memory")
                if strict_kwargs and "cfg_weight" in kw:
                    raise TypeError("generate() got an unexpected keyword argument 'cfg_weight'")
                return _FakeWav(np.zeros(2400, dtype=np.float32))

        model = _Model()

        class _TTS:
            @classmethod
            def from_pretrained(cls, *args, **kw):
                rec["from_pretrained"].append((args, dict(kw)))
                if from_pretrained_typeerror and not args:
                    # older signature: repo_id is a required positional argument
                    raise TypeError("from_pretrained() missing 1 required positional argument: 'repo_id'")
                return model

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        fake_chat = types.ModuleType("chatterbox")
        fake_mtl = types.ModuleType("chatterbox.mtl_tts")
        fake_mtl.ChatterboxMultilingualTTS = _TTS
        fake_chat.mtl_tts = fake_mtl
        fake_sf = types.ModuleType("soundfile")

        def _write(path, arr, sr):
            rec["written"].append((path, np.asarray(arr).copy(), sr))

        fake_sf.write = _write
        mods = {"torch": fake_torch, "chatterbox": fake_chat, "chatterbox.mtl_tts": fake_mtl, "soundfile": fake_sf}
        outer._rec = rec
        return mock.patch.dict(sys.modules, mods)

    def test_synth_clones_with_language_and_style_knobs(self):
        with self._install_fakes(strict_kwargs=False):
            b = tts_mod.ChatterboxBackend(Config({"target_lang": "hi", "tts": {
                "device": "cuda", "exaggeration": 0.6, "cfg_weight": 0.3}}))
            self.assertEqual(b.device, "cuda")
            self.assertEqual(b.sr, 24000)
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "sub" / "line.wav"
                b.synth("नमस्ते", out, ref={"audio": str(Path(d) / "ref.wav")})
            self.assertEqual(len(self._rec["generate"]), 1)
            self.assertEqual(self._rec["written"][0][0], str(out))
            text, kw = self._rec["generate"][0]
            self.assertEqual(text, "नमस्ते")
            self.assertEqual(kw["language_id"], "hi")
            self.assertAlmostEqual(kw["exaggeration"], 0.6)
            self.assertAlmostEqual(kw["cfg_weight"], 0.3)
            self.assertTrue(kw["audio_prompt_path"].endswith("ref.wav"))
            self.assertEqual(len(self._rec["written"]), 1)
            self.assertEqual(self._rec["written"][0][2], 24000)

    def test_older_builds_without_style_kwargs_still_work(self):
        with self._install_fakes(strict_kwargs=True):
            b = tts_mod.ChatterboxBackend(Config({"target_lang": "hi", "tts": {"device": "cuda"}}))
            with tempfile.TemporaryDirectory() as d:
                b.synth("नमस्ते", Path(d) / "line.wav", ref=None)
            # first call raised TypeError on cfg_weight, the retry went through without it
            self.assertEqual(len(self._rec["generate"]), 2)
            self.assertNotIn("cfg_weight", self._rec["generate"][1][1])
            self.assertNotIn("audio_prompt_path", self._rec["generate"][1][1])

    def test_from_pretrained_positional_fallback(self):
        with self._install_fakes(from_pretrained_typeerror=True):
            b = tts_mod.ChatterboxBackend(Config({"target_lang": "hi", "tts": {"device": "cuda"}}))
            self.assertEqual(b.device, "cuda")
            self.assertEqual(len(self._rec["from_pretrained"]), 2)
            self.assertEqual(self._rec["from_pretrained"][1][0], ("ResembleAI/chatterbox",))

    def test_device_falls_back_to_cpu_without_cuda(self):
        with self._install_fakes(cuda=False):
            b = tts_mod.ChatterboxBackend(Config({"target_lang": "hi", "tts": {"device": "cuda"}}))
            self.assertEqual(b.device, "cpu")
            b2 = tts_mod.ChatterboxBackend(Config({"target_lang": "hi", "tts": {"device": "cpu"}}))
            self.assertEqual(b2.device, "cpu")

    def test_make_backend_dispatches_to_chatterbox(self):
        with self._install_fakes():
            b = tts_mod.make_backend(Config({"tts": {"backend": "chatterbox", "device": "cpu"}}))
            self.assertIsInstance(b, tts_mod.ChatterboxBackend)
            self.assertEqual(b.device, "cpu")
        with self.assertRaises(ValueError):
            tts_mod.make_backend(Config({"tts": {"backend": "nope"}}))


if __name__ == "__main__":
    unittest.main()
