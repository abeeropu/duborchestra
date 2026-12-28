"""Tests for the vocal-separated background bed and its per-shot retiming.

Demucs/torch are faked through sys.modules (no install, no 80 MB weights): the separator contract
(stereo 44.1 kHz tensors in, no_vocals out, mono wav cached) is checked end to end with real ffmpeg.
Per-shot retiming is checked with real ffmpeg atempo on a two-amplitude tone.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from duborchestra import deps
from duborchestra.config import Config
from duborchestra.stages import render
from duborchestra.utils import decode_audio, write_wav


class _FakeTensor:
    def __init__(self, arr):
        self.a = np.asarray(arr, dtype=np.float32)

    def mean(self, dim=0):
        return _FakeTensor(self.a.mean(axis=dim))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class TestBedConfigAndDeps(unittest.TestCase):
    def test_defaults(self):
        c = Config()
        self.assertEqual(c.get("render.bed"), "separated")
        self.assertEqual(c.get("render.bed_model"), "auto")
        self.assertEqual(c.get("render.bed_device"), "auto")
        self.assertEqual(c.get("render.bed_volume"), 0.30)

    def test_deps_install_demucs_only_for_separated_bed(self):
        self.assertEqual(deps.required(["render"], Config()), [("demucs", "demucs>=4.0")])
        self.assertEqual(deps.required(["render"], Config({"render": {"bed": "demucs"}})), [("demucs", "demucs>=4.0")])
        self.assertEqual(deps.required(["render"], Config({"render": {"bed": "original"}})), [])
        self.assertEqual(deps.required(["render"], Config({"render": {"bed": "none"}})), [])

    def test_bed_model_choice(self):
        self.assertEqual(render._bed_model_name(Config(), "cpu"), "htdemucs")
        self.assertEqual(render._bed_model_name(Config(), "cuda"), "htdemucs_ft")
        self.assertEqual(render._bed_model_name(Config({"render": {"bed_model": "htdemucs_ft"}}), "cpu"), "htdemucs_ft")
        self.assertEqual(render._bed_model_name(Config({"render": {"bed_model": "htdemucs"}}), "cuda"), "htdemucs")

    def test_atempo_chain(self):
        self.assertEqual(render._atempo_chain(1.1), "atempo=1.100000")
        self.assertEqual(render._atempo_chain(2.0), "atempo=2.000000")
        self.assertEqual(render._atempo_chain(3.0), "atempo=2.0,atempo=1.500000")
        self.assertEqual(render._atempo_chain(0.3), "atempo=0.5,atempo=0.600000")
        self.assertEqual(render._atempo_chain(0.2), "atempo=0.5,atempo=0.5,atempo=0.800000")


def _stereo_wav(path: Path, seconds: float = 2.0, sr: int = 44100, amp: float = 0.4) -> None:
    import wave

    t = np.arange(int(seconds * sr)) / sr
    sig = (amp * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = np.stack([sig, sig], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767).astype("<i2").tobytes())


class TestSeparateBed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.work = self.base / "work"
        self.work.mkdir()
        self.wav = self.base / "in.wav"
        _stereo_wav(self.wav)
        self.calls: list[tuple[str, str]] = []
        self.ctor_calls = 0

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_modules(self, cuda: bool = False, fail: bool = False):
        outer = self

        class Separator:
            def __init__(self, model, device):
                outer.ctor_calls += 1
                outer.calls.append((model, device))
                self.model, self.device = model, device

            def separate_tensor(self, wav, sr=44100):
                assert sr == 44100
                assert wav.a.shape[0] == 2, "separator expects stereo"
                if fail:
                    raise RuntimeError("CUDA out of memory")
                return wav, {"no_vocals": _FakeTensor(wav.a * 0.5), "vocals": _FakeTensor(wav.a * 0.5)}

        api = types.ModuleType("demucs.api")
        api.Separator = Separator
        pkg = types.ModuleType("demucs")
        pkg.api = api
        torch_mod = types.ModuleType("torch")
        torch_mod.from_numpy = lambda arr: _FakeTensor(arr)
        torch_mod.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        return {"torch": torch_mod, "demucs": pkg, "demucs.api": api}

    def test_separates_caches_and_writes_mono_bed(self):
        with mock.patch.dict(sys.modules, self._fake_modules()):
            out = render._separate_bed(self.wav, self.work, Config(), log=lambda *_: None)
            self.assertEqual(out, self.work / "bed_demucs.wav")
            self.assertTrue(out.exists())
            self.assertEqual(self.calls, [("htdemucs", "cpu")])
            mono = decode_audio(out, sr=44100)
            self.assertAlmostEqual(len(mono) / 44100, 2.0, delta=0.05)
            n = min(len(mono), 44100 * 2)
            t = np.arange(n) / 44100.0
            expected = 0.5 * 0.4 * np.sin(2 * np.pi * 440.0 * t)       # no_vocals = 0.5 x (amp 0.4 tone)
            self.assertLess(float(np.max(np.abs(mono[:n] - expected))), 0.01)
            # second call reuses the cached wav: no new Separator
            out2 = render._separate_bed(self.wav, self.work, Config(), log=lambda *_: None)
            self.assertEqual(out2, out)
            self.assertEqual(self.ctor_calls, 1)

    def test_bed_cache_is_rebuilt_when_the_input_changes(self):
        # --force with a different video in the same workdir reused the old video's music bed.
        with mock.patch.dict(sys.modules, self._fake_modules()):
            render._separate_bed(self.wav, self.work, Config(), log=lambda *_: None)
            render._separate_bed(self.wav, self.work, Config(), log=lambda *_: None)   # same input -> cached
            self.assertEqual(self.ctor_calls, 1)
            _stereo_wav(self.wav, seconds=1.0)                                         # input replaced
            out = render._separate_bed(self.wav, self.work, Config(), log=lambda *_: None)
        self.assertEqual(self.ctor_calls, 2)
        self.assertEqual(out, self.work / "bed_demucs.wav")

    def test_gpu_picks_best_model_and_cpu_override_is_respected(self):
        with mock.patch.dict(sys.modules, self._fake_modules(cuda=True)):
            render._separate_bed(self.wav, self.work, Config(), log=lambda *_: None)
        self.assertEqual(self.calls[-1], ("htdemucs_ft", "cuda"))
        # fresh workdir + explicit cpu device + explicit model
        work2 = self.base / "work2"
        work2.mkdir()
        cfg = Config({"render": {"bed_device": "cpu", "bed_model": "htdemucs"}})
        with mock.patch.dict(sys.modules, self._fake_modules(cuda=True)):
            render._separate_bed(self.wav, work2, cfg, log=lambda *_: None)
        self.assertEqual(self.calls[-1], ("htdemucs", "cpu"))

    def test_missing_dependency_returns_none(self):
        logs: list[str] = []
        with mock.patch.dict(sys.modules, {"torch": None}):
            out = render._separate_bed(self.wav, self.work, Config(), log=logs.append)
        self.assertIsNone(out)
        self.assertTrue(any("vocal separation unavailable" in ln for ln in logs))
        self.assertFalse((self.work / "bed_demucs.wav").exists())

    def test_separation_error_returns_none_and_leaves_no_cache(self):
        logs: list[str] = []
        with mock.patch.dict(sys.modules, self._fake_modules(fail=True)):
            out = render._separate_bed(self.wav, self.work, Config(), log=logs.append)
        self.assertIsNone(out)
        self.assertTrue(any("vocal separation failed" in ln and "CUDA out of memory" in ln for ln in logs))
        self.assertFalse((self.work / "bed_demucs.wav").exists())

    def test_failed_separation_drops_the_bed_instead_of_mixing_original_voices(self):
        # bed: separated, but the separator is unavailable -> NO bed at all (dubbed voices only).
        # Falling back to the original track here would play the original voices under the dub.
        cfg = Config({"render": {"bed": "separated", "bed_volume": 1.0, "audio_sr": 48000}})
        meta = {"has_audio": True, "duration": 2.0}
        info: dict = {}
        with mock.patch.dict(sys.modules, {"torch": None}):
            wav = render.build_audio(self.wav, meta, [], 2.0, cfg, self.work, self.work, info=info)
        y = decode_audio(wav, sr=48000)
        self.assertAlmostEqual(len(y) / 48000, 2.0, delta=0.05)
        self.assertLess(float(np.sqrt(np.mean(y[: 48000] ** 2))), 1e-4)   # silence: original tone NOT mixed in
        self.assertEqual(info["bed"], "none")
        self.assertTrue(info["bed_fallback"])


def _tone_input(path: Path, sr: int = 48000) -> None:
    """4 s mono: 0-2 s 440 Hz @ 0.5, 2-4 s 440 Hz @ 0.15 (amplitude marks the shot)."""
    t = np.arange(4 * sr) / sr
    sig = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    sig[2 * sr:] *= 0.3
    write_wav(sig.astype(np.float32), sr, path)


def _rms(y: np.ndarray, sr: int, a: float, b: float) -> float:
    seg = y[int(a * sr): int(b * sr)]
    return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))


class TestPerShotBedRetiming(unittest.TestCase):
    SR = 48000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.work = self.base / "work"
        self.work.mkdir()
        self.inp = self.base / "in.wav"
        _tone_input(self.inp, self.SR)
        self.cfg = Config({"render": {"bed": "original", "bed_volume": 1.0, "audio_sr": self.SR}})
        self.meta = {"has_audio": True, "duration": 4.0}
        self.hi = 0.5 / np.sqrt(2)      # RMS of the 0.5 tone
        self.lo = 0.15 / np.sqrt(2)     # RMS of the 0.15 tone

    def tearDown(self):
        self.tmp.cleanup()

    def _render(self, total_new, shots):
        out = render.build_audio(self.inp, self.meta, [], total_new, self.cfg, self.base, self.work, shots=shots)
        return decode_audio(out, sr=self.SR)

    def test_speed_up_follows_the_shot(self):
        # shot 0: 2 s -> 1.6 s (speed 1.25); shot 1: 2 s -> 2.0 s; total 3.6 s
        shots = [{"orig_start": 0.0, "orig_end": 2.0, "new_start": 0.0, "new_end": 1.6, "speed": 1.25},
                 {"orig_start": 2.0, "orig_end": 4.0, "new_start": 1.6, "new_end": 3.6, "speed": 1.0}]
        y = self._render(3.6, shots)
        self.assertAlmostEqual(len(y) / self.SR, 3.6, delta=0.03)
        self.assertAlmostEqual(_rms(y, self.SR, 0.3, 1.4), self.hi, delta=0.03)       # shot 0 kept its level
        self.assertAlmostEqual(_rms(y, self.SR, 1.65, 1.85), self.lo, delta=0.03)     # shot 1 starts at 1.6 s
        self.assertAlmostEqual(_rms(y, self.SR, 2.5, 3.4), self.lo, delta=0.03)

    def test_global_retime_would_drift(self):
        # without per-shot retiming the 1.0 boundary would sit at 4/3.6 -> 2/1.1111 = 1.8 s, not 1.6 s
        shots = [{"orig_start": 0.0, "orig_end": 2.0, "new_start": 0.0, "new_end": 1.6, "speed": 1.25},
                 {"orig_start": 2.0, "orig_end": 4.0, "new_start": 1.6, "new_end": 3.6, "speed": 1.0}]
        y_shot = self._render(3.6, shots)
        y_glob = self._render(3.6, None)
        self.assertAlmostEqual(_rms(y_shot, self.SR, 1.65, 1.75), self.lo, delta=0.03)
        self.assertAlmostEqual(_rms(y_glob, self.SR, 1.65, 1.75), self.hi, delta=0.04)   # still the loud shot

    def test_slow_down_follows_the_shot(self):
        # shot 0: 2 s -> 2.4 s (speed 0.8333); shot 1: 2 s -> 2.0 s; total 4.4 s
        shots = [{"orig_start": 0.0, "orig_end": 2.0, "new_start": 0.0, "new_end": 2.4, "speed": 0.83333},
                 {"orig_start": 2.0, "orig_end": 4.0, "new_start": 2.4, "new_end": 4.4, "speed": 1.0}]
        y = self._render(4.4, shots)
        self.assertAlmostEqual(len(y) / self.SR, 4.4, delta=0.03)
        self.assertAlmostEqual(_rms(y, self.SR, 2.25, 2.35), self.hi, delta=0.03)     # still shot 0
        self.assertAlmostEqual(_rms(y, self.SR, 2.6, 3.0), self.lo, delta=0.03)       # shot 1 at 2.4 s

    def test_unusable_shots_fall_back_to_global(self):
        bad = [{"orig_start": 0.0, "orig_end": 2.0, "speed": 1.25}]      # no new_start -> unusable
        y = self._render(3.6, bad)
        self.assertAlmostEqual(len(y) / self.SR, 3.6, delta=0.03)
        self.assertAlmostEqual(_rms(y, self.SR, 1.65, 1.75), self.hi, delta=0.04)   # global: boundary at 1.8 s

    def test_place_returns_false_for_empty_or_invalid_shots(self):
        buf = np.zeros(1000, np.float32)
        bed = np.ones(1000, np.float32)
        self.assertFalse(render._place_bed_per_shot(buf, bed, [], self.SR, 1.0))
        self.assertFalse(render._place_bed_per_shot(buf, bed, [{"orig_start": 0, "orig_end": 1, "new_start": 0, "speed": 0}], self.SR, 1.0))
        self.assertFalse(render._place_bed_per_shot(buf, bed, [{"orig_start": "x"}], self.SR, 1.0))


if __name__ == "__main__":
    unittest.main()
