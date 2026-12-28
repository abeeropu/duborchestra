"""Tests for the blueprint audio chain: sidechain-ducked bed, two-pass EBU R128 loudness,
the optional lip-sync adapter and the render QA warnings that go with them.

Ducking/loudness run through real ffmpeg on tiny synthetic tones; the lip-sync tool is a fake
argv command (a python one-liner) so no lip-sync model is needed.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra.config import Config  # noqa: E402
from duborchestra.stages import lipsync, render  # noqa: E402
from duborchestra.stages.align import solve_timeline  # noqa: E402
from duborchestra.utils import bin_path, decode_audio, probe, write_wav  # noqa: E402

SR = 48000


def _tone(path: Path, seconds: float, amp: float, sr: int = SR, freq: float = 440.0) -> None:
    t = np.arange(int(round(seconds * sr))) / sr
    write_wav((amp * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr, path)


def _rms(y: np.ndarray, sr: int, a: float, b: float) -> float:
    seg = y[int(a * sr): int(b * sr)]
    return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))


class TestDuckGain(unittest.TestCase):
    SR = 1000                                  # 1 sample = 1 ms: easy exact positions
    DEPTH = 10.0 ** (-6.0 / 20.0)              # -6 dB

    def test_disabled_cases(self):
        self.assertIsNone(render._duck_gain([], 1000, self.SR, 0.0))
        self.assertIsNone(render._duck_gain([{"audio_path": "x", "new_start": 0.1, "new_end": 0.5}], 1000, self.SR, 0.0))
        self.assertIsNone(render._duck_gain([{"audio_path": "x", "new_start": 0.1, "new_end": 0.5}], 0, self.SR, 6.0))

    def test_no_lines_is_unity(self):
        g = render._duck_gain([], 1000, self.SR, 6.0)
        self.assertEqual(g.shape, (1000,))
        self.assertTrue(np.allclose(g, 1.0))

    def test_dips_under_the_line_and_recovers_in_the_gap(self):
        lines = [{"audio_path": "line.wav", "new_start": 1.0, "new_end": 2.0}]
        g = render._duck_gain(lines, 4000, self.SR, 6.0)          # attack 40 ms, release 280 ms
        self.assertAlmostEqual(float(g[0]), 1.0, places=5)
        self.assertAlmostEqual(float(g[959]), 1.0, places=5)       # before the attack ramp (960..999)
        self.assertAlmostEqual(float(g[960]), 1.0, places=4)       # attack ramp starts from full level
        self.assertAlmostEqual(float(g[999]), self.DEPTH, places=4)
        self.assertAlmostEqual(float(g[1000]), self.DEPTH, places=4)
        self.assertAlmostEqual(float(g[1500]), self.DEPTH, places=4)
        self.assertAlmostEqual(float(g[1999]), self.DEPTH, places=4)
        self.assertAlmostEqual(float(g[2279]), 1.0, places=4)      # release ramp ends 280 ms later
        self.assertAlmostEqual(float(g[2300]), 1.0, places=5)
        self.assertAlmostEqual(float(g[3000]), 1.0, places=5)
        # linear ramps, no clicks: strictly between depth and 1.0 inside attack / release
        self.assertTrue(self.DEPTH < g[980] < 1.0)
        self.assertTrue(self.DEPTH < g[2140] < 1.0)
        self.assertGreater(g[985], g[995])                         # attack descends towards the dip
        self.assertLess(g[2100], g[2200])                          # release ascends back to full level

    def test_lines_without_audio_are_ignored_and_overlaps_take_the_deepest_dip(self):
        g = render._duck_gain([{"audio_path": "", "new_start": 0.5, "new_end": 1.5}], 2000, self.SR, 6.0)
        self.assertTrue(np.allclose(g, 1.0))
        g2 = render._duck_gain([{"audio_path": "a", "new_start": 1.0, "new_end": 2.0},
                                {"audio_path": "b", "new_start": 1.5, "new_end": 2.5}], 4000, self.SR, 6.0)
        self.assertAlmostEqual(float(g2[1700]), self.DEPTH, places=4)
        self.assertAlmostEqual(float(g2[2100]), self.DEPTH, places=4)   # still held by the second line
        self.assertAlmostEqual(float(g2[2900]), 1.0, places=4)

    def test_depth_sets_the_floor(self):
        lines = [{"audio_path": "a", "new_start": 1.0, "new_end": 2.0}]
        g = render._duck_gain(lines, 3000, self.SR, 12.0)
        self.assertAlmostEqual(float(g[1500]), 10.0 ** (-12.0 / 20.0), places=4)


class TestLoudnorm(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_quiet_tone_is_lifted_to_the_target(self):
        wav = self.dir / "quiet.wav"
        _tone(wav, 3.0, 0.05)
        before = _rms(decode_audio(wav, sr=SR), SR, 0.5, 2.5)
        info = render._loudnorm_wav(wav, Config({"render": {"loudness_lufs": -16.0, "true_peak_db": -1.5}}))
        self.assertIsNotNone(info)
        self.assertEqual(info["target_lufs"], -16.0)
        self.assertEqual(info["target_tp"], -1.5)
        self.assertLess(info["input_lufs"], -16.0)                  # it really was quiet
        after = _rms(decode_audio(wav, sr=SR), SR, 0.5, 2.5)
        self.assertGreater(after, before * 1.5)                     # lifted, not squashed
        # second pass sees the file already at the target (linear gain, no pumping)
        again = render._loudnorm_wav(wav, Config({"render": {"loudness_lufs": -16.0, "true_peak_db": -1.5}}))
        self.assertAlmostEqual(again["input_lufs"], -16.0, delta=0.6)

    def test_loud_tone_is_brought_down(self):
        wav = self.dir / "loud.wav"
        _tone(wav, 3.0, 0.9)
        before = _rms(decode_audio(wav, sr=SR), SR, 0.5, 2.5)
        info = render._loudnorm_wav(wav, Config({"render": {"loudness_lufs": -14.0, "true_peak_db": -1.5}}))
        self.assertIsNotNone(info)
        self.assertGreater(info["input_lufs"], -14.0)
        after = _rms(decode_audio(wav, sr=SR), SR, 0.5, 2.5)
        self.assertLess(after, before)
        # true-peak ceiling respected (small oversampling margin allowed)
        out_peak = float(np.max(np.abs(decode_audio(wav, sr=SR))))
        self.assertLessEqual(20 * np.log10(max(out_peak, 1e-9)), -1.5 + 0.5)

    def test_silent_file_is_left_untouched(self):
        wav = self.dir / "silence.wav"
        write_wav(np.zeros(SR, dtype=np.float32), SR, wav)
        raw = wav.read_bytes()
        self.assertIsNone(render._loudnorm_wav(wav, Config({})))
        self.assertEqual(wav.read_bytes(), raw)                     # not rewritten

    def test_unreadable_file_returns_none(self):
        wav = self.dir / "not_audio.wav"
        wav.write_bytes(b"not a wav")
        self.assertIsNone(render._loudnorm_wav(wav, Config({})))


class TestBuildAudioChain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.work = self.base / "work"
        self.work.mkdir()
        self.inp = self.base / "in.wav"
        _tone(self.inp, 4.0, 0.5)
        self.meta = {"has_audio": True, "duration": 4.0}
        self.line_wav = self.base / "line.wav"
        _tone(self.line_wav, 1.0, 0.01, freq=220.0)
        self.hi = 0.5 / np.sqrt(2)

    def tearDown(self):
        self.tmp.cleanup()

    def _lines(self):
        return [{"id": 0, "speaker": "S0", "start": 1.5, "end": 2.5, "text": "x", "translation": "x",
                 "audio_path": str(self.line_wav), "audio_dur": 1.0, "audio_speed": 1.0,
                 "new_start": 1.5, "new_end": 2.5, "flags": []}]

    def _run(self, **render_cfg):
        cfg = Config({"render": dict({"bed": "original", "bed_volume": 1.0, "audio_sr": SR,
                                      "loudnorm": False}, **render_cfg)})
        out = self.base / f"out_{len(list(self.base.glob('out_*')))}"
        out.mkdir()
        info: dict = {}
        wav = render.build_audio(self.inp, self.meta, self._lines(), 4.0, cfg, out, self.work, info=info)
        return decode_audio(wav, sr=SR), info

    def test_bed_is_ducked_under_the_dub_line_only(self):
        y, info = self._run(duck_db=6.0)
        depth = 10.0 ** (-6.0 / 20.0)
        self.assertAlmostEqual(info["duck_db"], 6.0)
        self.assertEqual(info["bed"], "original")
        self.assertEqual(info["dubbed_lines"], 1)
        self.assertIsNone(info["loudness"])
        # before the line (and before its attack ramp at 1.46 s): full bed
        self.assertAlmostEqual(_rms(y, SR, 0.3, 1.3), self.hi, delta=0.01)
        # under the line: bed dips by 6 dB (the line itself is a 0.01 tone, negligible)
        self.assertAlmostEqual(_rms(y, SR, 1.7, 2.3), self.hi * depth, delta=0.01)
        # after the release ramp (ends 2.78 s): full bed again
        self.assertAlmostEqual(_rms(y, SR, 3.2, 3.8), self.hi, delta=0.01)
        # the gap between the release and the end is never quieter than the ducked part
        self.assertGreater(_rms(y, SR, 3.2, 3.8), _rms(y, SR, 1.7, 2.3) * 1.5)

    def test_ducking_can_be_switched_off(self):
        y, info = self._run(duck_db=0.0)
        self.assertEqual(info["duck_db"], 0.0)
        self.assertAlmostEqual(_rms(y, SR, 1.7, 2.3), self.hi, delta=0.01)
        self.assertAlmostEqual(_rms(y, SR, 0.3, 1.3), self.hi, delta=0.01)

    def test_loudnorm_runs_on_the_final_mix(self):
        quiet = self.base / "quiet.wav"
        _tone(quiet, 4.0, 0.05)
        lines = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 4.0, "text": "x", "translation": "x",
                  "audio_path": str(quiet), "audio_dur": 4.0, "audio_speed": 1.0,
                  "new_start": 0.0, "new_end": 4.0, "flags": []}]
        cfg = Config({"render": {"bed": "none", "audio_sr": SR, "loudnorm": True, "loudness_lufs": -16.0}})
        out = self.base / "out_ln"
        out.mkdir()
        info: dict = {}
        wav = render.build_audio(quiet, {"has_audio": False, "duration": 4.0}, lines, 4.0, cfg, out,
                                 self.work, info=info)
        self.assertIsNotNone(info["loudness"])
        self.assertEqual(info["loudness"]["target_lufs"], -16.0)
        self.assertGreater(_rms(decode_audio(wav, sr=SR), SR, 0.5, 3.5), 0.05 / np.sqrt(2) * 1.5)


class TestLipsyncAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.video = self.dir / "final.mp4"
        self.video.write_bytes(b"v" * 100)
        self.audio = self.dir / "dub_audio.wav"
        self.audio.write_bytes(b"a" * 100)
        self.out = self.dir / "render"
        self.out.mkdir()
        self.work = self.dir / "work"
        self.work.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_command_template_placeholders(self):
        cfg = Config({"lipsync": {"command": ["musetalk", "--video", "{video}", "--audio", "{audio}",
                                              "--out", "{out}", "--tmp", "{workdir}"]}})
        cmd = lipsync.lipsync_command(cfg, self.video, self.audio, self.out / "x.mp4", self.work)
        self.assertEqual(cmd, ["musetalk", "--video", str(self.video), "--audio", str(self.audio),
                               "--out", str(self.out / "x.mp4"), "--tmp", str(self.work)])
        self.assertIsNone(lipsync.lipsync_command(Config(), self.video, self.audio, self.out / "x.mp4", self.work))
        self.assertIsNone(lipsync.lipsync_command(Config({"lipsync": {"command": "  "}}),
                                                  self.video, self.audio, self.out / "x.mp4", self.work))
        one = lipsync.lipsync_command(Config({"lipsync": {"command": ["run.sh", "{out}"]}}),
                                      self.video, self.audio, self.out / "x.mp4", self.work)
        self.assertEqual(one, ["run.sh", str(self.out / "x.mp4")])

    def test_disabled_does_nothing(self):
        logs: list[str] = []
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, Config(), log=logs.append)
        self.assertEqual(r, {"applied": False, "video": self.video, "backend": "", "reason": "disabled"})
        self.assertEqual(logs, [])

    def test_enabled_without_an_engine_keeps_the_video_and_says_why(self):
        logs: list[str] = []
        cfg = Config({"lipsync": {"enabled": True, "command": []}})
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg, log=logs.append,
                                info={"gpu": {"vendor": "none", "vram_gb": 0.0}})
        self.assertFalse(r["applied"])
        self.assertIn("needs a CUDA GPU", r["reason"])
        self.assertTrue(any("keeping the video without lip-sync" in ln for ln in logs))
        off = Config({"lipsync": {"enabled": True, "command": [], "backend": "off"}})
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, off, log=logs.append)
        self.assertEqual(r["reason"], "lipsync.backend is off")

    def test_failing_tool_never_fails_the_job(self):
        logs: list[str] = []
        cfg = Config({"lipsync": {"enabled": True, "command": [sys.executable, "-c", "import sys; sys.exit(3)"]}})
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg, log=logs.append)
        self.assertFalse(r["applied"])
        self.assertTrue(r["reason"].startswith("exit 3"))
        self.assertTrue(any("keeping the video without lip-sync" in ln for ln in logs))

    def test_tool_that_writes_nothing_is_not_applied(self):
        logs: list[str] = []
        cfg = Config({"lipsync": {"enabled": True, "command": [sys.executable, "-c", "pass"]}})
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg, log=logs.append)
        self.assertFalse(r["applied"])
        self.assertIn("exit 0", r["reason"])

    def test_missing_binary_is_caught(self):
        logs: list[str] = []
        cfg = Config({"lipsync": {"enabled": True, "command": ["definitely-not-a-real-tool-xyz", "{out}"]}})
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg, log=logs.append)
        self.assertFalse(r["applied"])
        self.assertTrue(r["reason"])

    def test_successful_tool_output_is_returned(self):
        logs: list[str] = []
        code = "import sys, pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'x' * 2000)"
        cfg = Config({"lipsync": {"enabled": True, "command": [sys.executable, "-c", code, "{out}"]}})
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg, log=logs.append)
        self.assertTrue(r["applied"])
        self.assertEqual(Path(r["video"]), (self.out / "final_lipsync.mp4").resolve())
        self.assertTrue(r["video"].exists())
        self.assertEqual(r["backend"], Path(sys.executable).name)
        self.assertTrue(any("mouth re-rendered" in ln for ln in logs))


class TestRenderQaBlueprint(unittest.TestCase):
    """End-to-end run_render on a 3 s test pattern: QA must report slow-motion shots and lip-sync state."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "in.mp4"
        subprocess.run([bin_path("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc=size=160x120:rate=25:duration=3", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(self.src)], check=True, capture_output=True)
        self.meta = probe(self.src)
        self.wav = self.dir / "line.wav"
        _tone(self.wav, 4.0, 0.3, sr=24000, freq=220.0)
        # 4 s line in a 3 s shot: even after +10% audio stretch the shot must stretch to ~0.78x
        lines = [{"id": 0, "speaker": "S0", "start": 0.1, "end": 3.0, "text": "x", "translation": "x",
                  "audio_path": str(self.wav), "audio_dur": 4.0, "flags": []}]
        timing = {"min_gap": 0.12, "max_audio_stretch": 0.10}
        self.timeline = solve_timeline(lines, [{"start": 0.0, "end": 3.0}], timing)
        self.assertTrue(any(s["speed"] < 0.94 for s in self.timeline["shots"]))   # picture bends under the long line

    def tearDown(self):
        self.tmp.cleanup()

    def _cfg(self, **lipsync_cfg):
        return Config({"render": {"bed": "none", "loudnorm": False},
                       "subtitles": {"burn": False, "language": "none"},
                       "lipsync": lipsync_cfg})

    def _run(self, cfg, name):
        out = self.dir / name
        work = self.dir / f"work_{name}"
        work.mkdir()
        return render.run_render(self.src, self.meta, self.timeline, cfg, out, work)["report"]

    def test_slow_motion_shot_is_reported_in_qa(self):
        rep = self._run(self._cfg(), "plain")
        qa = rep["qa"]
        self.assertEqual(qa["slow_shots"], 1)
        self.assertEqual(qa["fast_shots"], 0)
        self.assertEqual(qa["needs_rewrite"], 1)
        self.assertFalse(qa["ok"])
        self.assertTrue(any("slow-motion look" in w for w in qa["warnings"]))
        self.assertTrue(any("needs_rewrite" in w for w in qa["warnings"]))
        self.assertEqual(qa["lipsync"], {"enabled": False, "applied": False, "backend": "", "reason": "disabled"})
        self.assertEqual(rep["lipsync"], qa["lipsync"])
        self.assertAlmostEqual(float(rep["final_duration"]), float(self.timeline["total_new"]), delta=0.3)

    def test_requested_lipsync_without_an_engine_is_warned(self):
        rep = self._run(self._cfg(enabled=True, backend="off"), "no_tool")
        qa = rep["qa"]
        self.assertTrue(qa["lipsync"]["enabled"])
        self.assertFalse(qa["lipsync"]["applied"])
        self.assertEqual(qa["lipsync"]["reason"], "lipsync.backend is off")
        self.assertTrue(any("lip-sync was requested but not applied" in w for w in qa["warnings"]))

    def test_lipsync_tool_replaces_the_final_video(self):
        code = "import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])"
        rep = self._run(self._cfg(enabled=True, command=[sys.executable, "-c", code, "{video}", "{out}"]), "tool")
        qa = rep["qa"]
        self.assertTrue(qa["lipsync"]["applied"])
        self.assertEqual(qa["lipsync"]["backend"], Path(sys.executable).name)
        self.assertFalse(any("lip-sync was requested" in w for w in qa["warnings"]))
        self.assertAlmostEqual(float(rep["final_duration"]), float(self.timeline["total_new"]), delta=0.3)
        self.assertTrue((self.dir / "tool" / "final.mp4").exists())

    def test_lipsync_failure_keeps_the_plain_video(self):
        rep = self._run(self._cfg(enabled=True, command=[sys.executable, "-c", "import sys; sys.exit(1)"]), "fail")
        qa = rep["qa"]
        self.assertFalse(qa["lipsync"]["applied"])
        self.assertTrue(any("lip-sync was requested but not applied" in w for w in qa["warnings"]))
        self.assertAlmostEqual(float(rep["final_duration"]), float(self.timeline["total_new"]), delta=0.3)


if __name__ == "__main__":
    unittest.main()
