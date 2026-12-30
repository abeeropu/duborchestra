"""Pure-Python unit tests for the DubOrchestra core (no GPU, no model downloads).

Run:  python -m unittest discover -s tests -v   (from the duborchestra/ folder)
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra.config import Config  # noqa: E402
from duborchestra.languages import VOXCPM2_LANGS, WHISPER_LANGS, summary  # noqa: E402
from duborchestra.stages.align import solve_timeline  # noqa: E402
from duborchestra.stages.segments import build_lines, dominant_speaker  # noqa: E402
from duborchestra.stages.translate import budget_chars, build_prompt, parse_json_array  # noqa: E402
from duborchestra.utils.srt import fmt_ts, write_srt  # noqa: E402

TIMING = {"min_gap": 0.12, "max_audio_stretch": 0.05, "max_video_speed": 1.12, "min_video_speed": 0.90}


def line(i, speaker, start, end, dur, text="x", translation="y"):
    return {"id": i, "speaker": speaker, "start": start, "end": end, "text": text,
            "translation": translation, "audio_path": "", "audio_dur": dur, "flags": []}


class TestTimingSolver(unittest.TestCase):
    def test_line_fits_slot(self):
        tl = solve_timeline([line(0, "S0", 1.0, 4.0, 2.9)], [{"start": 0, "end": 10}], TIMING)
        ln, shot = tl["lines"][0], tl["shots"][0]
        self.assertAlmostEqual(ln["new_start"], 1.0, places=3)
        self.assertAlmostEqual(ln["new_end"], 3.9, places=3)
        self.assertEqual(ln["audio_speed"], 1.0)
        self.assertEqual(shot["speed"], 1.0)
        self.assertAlmostEqual(tl["total_new"], 10.0, places=3)
        self.assertEqual(tl["summary"]["needs_review"], 0)

    def test_pause_absorbs_overflow(self):
        lines = [line(0, "S0", 1.0, 4.0, 3.1), line(1, "S1", 4.5, 7.0, 2.0)]
        tl = solve_timeline(lines, [{"start": 0, "end": 10}], TIMING)
        self.assertEqual(tl["lines"][0]["audio_speed"], 1.0)
        self.assertAlmostEqual(tl["lines"][1]["new_start"], 4.5, places=3)
        self.assertEqual(tl["shots"][0]["speed"], 1.0)

    def test_micro_stretch_then_ripple(self):
        lines = [line(0, "S0", 1.0, 4.0, 3.6), line(1, "S1", 4.5, 7.0, 2.0)]
        tl = solve_timeline(lines, [{"start": 0, "end": 10}], TIMING)
        l0, l1 = tl["lines"]
        self.assertAlmostEqual(l0["audio_speed"], 1.05, places=4)      # capped at +5%
        self.assertIn("stretched", l0["flags"])
        self.assertIn("needs_rewrite", l0["flags"])                    # needed more than +5%
        self.assertIn("pushed_after_stretch", l0["flags"])
        new_dur = 3.6 / 1.05
        self.assertAlmostEqual(l0["new_end"] - l0["new_start"], new_dur, places=2)
        overflow = new_dur - (4.5 - 0.12 - 1.0)
        self.assertAlmostEqual(l1["new_start"], 4.5 + overflow, places=2)   # ripple pushed it
        shot = tl["shots"][-1]
        self.assertAlmostEqual(shot["new_end"], 10.0 + overflow, places=2)
        # the picture is retimed piecewise: only the segment under the overflowing line slows down,
        # so line 1's audio still starts exactly when its mouth appears in the retimed video
        slowed = [s for s in tl["shots"] if s["speed"] < 1.0]
        self.assertEqual(len(slowed), 1)
        self.assertIn("retimed", slowed[0]["flags"])
        self.assertAlmostEqual(slowed[0]["orig_start"], 1.0, places=3)
        self.assertAlmostEqual(slowed[0]["orig_end"], 4.5, places=3)
        self.assertAlmostEqual(slowed[0]["new_end"], 4.5 + overflow, places=2)

    def test_every_line_starts_when_its_mouth_appears_in_the_retimed_video(self):
        # Regression: a uniform per-shot retime placed lines after an overflow by the full ripple
        # (t + delta) while the picture only stretched proportionally -> mid-shot lines started late
        # (e.g. 0.65 s late in this 2-line 4 s shot). The map is now pinned at every line start.
        lines = [line(0, "S0", 0.0, 2.0, 3.5), line(1, "S1", 2.0, 4.0, 1.9)]
        tl = solve_timeline(lines, [{"start": 0.0, "end": 4.0}], TIMING)

        def mapped(t):
            for s in tl["shots"]:
                if s["orig_start"] - 1e-6 <= t <= s["orig_end"] + 1e-6:
                    return s["new_start"] + (t - s["orig_start"]) / s["speed"]
            return None

        for ln in tl["lines"]:
            self.assertAlmostEqual(mapped(ln["start"]), ln["new_start"], places=2)
        self.assertEqual([round(s["speed"], 2) for s in tl["shots"]], [0.58, 1.0])
        self.assertAlmostEqual(tl["total_new"], tl["shots"][-1]["new_end"], places=3)

    def test_translate_and_tts_flags_survive_the_solver(self):
        # Regression: the solver used to replace line["flags"] with timing flags only, so the render QA
        # block always reported translate_failed=0 / same_as_source=0 / tts_failed=0.
        a = line(0, "S0", 0.0, 2.0, 1.0)
        a["flags"] = ["over_budget", "same_as_source"]
        b = line(1, "S0", 2.0, 4.0, 0.0)
        b["flags"] = ["tts_failed"]
        tl = solve_timeline([a, b], [{"start": 0.0, "end": 4.0}], TIMING)
        self.assertEqual(tl["lines"][0]["flags"], ["over_budget", "same_as_source"])
        self.assertIn("tts_failed", tl["lines"][1]["flags"])
        self.assertIn("no_audio", tl["lines"][1]["flags"])
        self.assertEqual(tl["summary"]["lines"], 2)

    def test_timing_flags_from_an_earlier_timeline_are_recomputed(self):
        a = line(0, "S0", 0.0, 2.0, 1.0)
        a["flags"] = ["pushed", "stretched", "same_as_source"]
        tl = solve_timeline([a], [{"start": 0.0, "end": 2.0}], TIMING)
        self.assertEqual(tl["lines"][0]["flags"], ["same_as_source"])
        self.assertEqual(tl["summary"]["pushed"], 0)
        self.assertEqual(tl["summary"]["stretched"], 0)

    def test_shot_flagged_when_video_cannot_bend_enough(self):
        lines = [line(0, "S0", 0.5, 2.0, 4.0)]
        shots = [{"start": 0, "end": 3}, {"start": 3, "end": 10}]
        tl = solve_timeline(lines, shots, TIMING)
        slow = [s for s in tl["shots"] if "video_too_slow" in s["flags"]]
        self.assertEqual(len(slow), 1)
        self.assertLess(slow[0]["speed"], 0.90)
        self.assertEqual(slow[0]["orig_start"], 0.5)       # only the part under the long line slows
        self.assertEqual(slow[0]["orig_end"], 3.0)
        # 1 line flagged needs_rewrite + 1 shot flagged video_too_slow
        self.assertEqual(tl["summary"]["needs_review"], 2)

    def test_default_band_is_tight_without_lipsync_and_wider_with_lipsync(self):
        # Timing policy v2: speech pacing first (<= +10%), the picture bends only inside a natural band.
        # One 10 s shot with an 11.5 s line: even after the +10% audio stretch the line overflows.
        timing = {"min_gap": 0.12, "max_audio_stretch": 0.10}
        lines = [line(0, "S0", 0.5, 10.0, 11.5)]
        shots = [{"start": 0.0, "end": 10.0}]
        plain = solve_timeline(lines, shots, timing)
        s = [x for x in plain["shots"] if "retimed" in x["flags"]][0]
        self.assertAlmostEqual(plain["lines"][0]["audio_speed"], 1.10, places=3)
        self.assertAlmostEqual(s["speed"], 0.898, places=2)          # 9.5 s of picture under the line -> ~10.57 s
        self.assertIn("video_too_slow", s["flags"])                  # below the [0.94, 1.08] band
        self.assertEqual(plain["summary"]["slow_shots"], 1)
        self.assertEqual(plain["summary"]["fast_shots"], 0)
        self.assertEqual(plain["summary"]["needs_review"], 2)        # needs_rewrite line + slow shot
        # with lip-sync the mouth is re-rendered, so the same segment may stretch to 0.88 .. 1.12
        lip = solve_timeline(lines, shots, timing, lipsync=True)
        self.assertFalse(any("video_too_slow" in x["flags"] for x in lip["shots"]))
        self.assertEqual(lip["summary"]["slow_shots"], 0)
        self.assertEqual(lip["summary"]["needs_review"], 1)          # only the needs_rewrite line
        sl = [x for x in lip["shots"] if "retimed" in x["flags"]][0]
        self.assertAlmostEqual(sl["speed"], s["speed"], places=3)

    def test_lipsync_band_and_stretch_are_configurable(self):
        timing = {"min_gap": 0.12, "max_audio_stretch": 0.10, "lipsync_min_video_speed": 0.92}
        tl = solve_timeline([line(0, "S0", 0.5, 10.0, 11.5)], [{"start": 0.0, "end": 10.0}], timing, lipsync=True)
        slow = [x for x in tl["shots"] if "retimed" in x["flags"]]
        self.assertTrue(slow)
        self.assertIn("video_too_slow", slow[0]["flags"])            # 0.898 < 0.92
        tight = {"min_gap": 0.12, "max_audio_stretch": 0.05}
        tl2 = solve_timeline([line(0, "S0", 0.0, 4.0, 4.2)], [{"start": 0.0, "end": 4.0}], tight)
        self.assertAlmostEqual(tl2["lines"][0]["audio_speed"], 1.05, places=3)

    def test_short_line_keeps_natural_pause(self):
        tl = solve_timeline([line(0, "S0", 1.0, 4.0, 1.0)], [{"start": 0, "end": 10}], TIMING)
        self.assertAlmostEqual(tl["lines"][0]["new_end"], 2.0, places=3)
        self.assertAlmostEqual(tl["total_new"], 10.0, places=3)

    def test_no_sliver_segments_are_created(self):
        # a line starting 20 ms after a shot cut must not produce a 20 ms video segment (0 frames)
        tl = solve_timeline([line(0, "S0", 0.02, 1.0, 0.3)], [{"start": 0.0, "end": 4.0}], TIMING)
        self.assertEqual(len(tl["shots"]), 1)
        self.assertEqual(tl["shots"][0]["speed"], 1.0)
        self.assertAlmostEqual(tl["shots"][0]["orig_start"], 0.0)
        self.assertAlmostEqual(tl["shots"][0]["orig_end"], 4.0)

    def test_ripple_crosses_shot_boundary(self):
        lines = [line(0, "S0", 0.5, 1.0, 4.5), line(1, "S1", 4.2, 6.0, 1.5)]
        shots = [{"start": 0, "end": 4}, {"start": 4, "end": 8}]
        tl = solve_timeline(lines, shots, TIMING)
        l0, l1 = tl["lines"]
        segs = tl["shots"]
        overflow = 4.5 / 1.05 - (4.0 - 0.12 - 0.5)          # what the +5% stretch could not absorb
        self.assertAlmostEqual(overflow, 0.9057, places=3)
        # the shot boundary moves with the ripple, and the segments stay glued together
        for a, b in zip(segs, segs[1:]):
            self.assertAlmostEqual(a["new_end"], b["new_start"], places=3)
        shot0_end = [x for x in segs if abs(x["orig_end"] - 4.0) < 1e-6][0]
        self.assertAlmostEqual(shot0_end["new_end"], 4.0 + overflow, places=2)
        self.assertIn("video_too_slow", shot0_end["flags"])    # 3.5 s of shot 0 stretched to ~4.4 s
        self.assertAlmostEqual(segs[-1]["new_end"], 8.0 + overflow, places=2)
        shot1 = [x for x in segs if x["orig_start"] >= 4.0 - 1e-6]
        self.assertTrue(shot1 and all(x["speed"] == 1.0 for x in shot1))   # second shot was long enough
        self.assertAlmostEqual(l1["new_start"], 4.2 + overflow, places=2)
        self.assertGreaterEqual(l1["new_start"] - l0["new_end"], 0.12 - 1e-6)   # min gap kept


class TestTtsSilenceTrim(unittest.TestCase):
    """Late-onset fix: TTS clips with leading silence used to start speaking after the line start."""

    @staticmethod
    def _wav(d, lead=0.4, body=0.5, tail=0.5, sr=24000):
        import numpy as np
        from duborchestra.utils import write_wav
        t = np.arange(int(sr * body)) / sr
        tone = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        x = np.concatenate([np.zeros(int(sr * lead), dtype=np.float32), tone,
                            np.zeros(int(sr * tail), dtype=np.float32)])
        p = Path(d) / "line.wav"
        write_wav(x, sr, p)
        return p

    def test_trims_leading_and_trailing_silence(self):
        from duborchestra.stages.tts import trim_silence
        from duborchestra.utils import audio_duration
        with tempfile.TemporaryDirectory() as d:
            p = self._wav(d)
            before = audio_duration(p)
            new = trim_silence(p, Config({"tts": {}}))
            after = audio_duration(p)
        self.assertIsNotNone(new)
        self.assertAlmostEqual(before, 1.4, delta=0.05)
        self.assertAlmostEqual(after, 0.5 + 0.04 + 0.08, delta=0.08)   # body + pad_head + pad_tail
        self.assertAlmostEqual(new, after, delta=0.01)

    def test_already_tight_is_untouched(self):
        from duborchestra.stages.tts import trim_silence
        with tempfile.TemporaryDirectory() as d:
            p = self._wav(d, lead=0.0, body=0.5, tail=0.0)
            self.assertIsNone(trim_silence(p, Config({"tts": {}})))

    def test_can_be_disabled(self):
        from duborchestra.stages.tts import trim_silence
        with tempfile.TemporaryDirectory() as d:
            p = self._wav(d)
            self.assertIsNone(trim_silence(p, Config({"tts": {"trim_silence": False}})))

    def test_voice_line_uses_the_trimmed_duration(self):
        import numpy as np
        from duborchestra.stages import tts as tts_mod
        from duborchestra.utils import write_wav

        class FakeBackend:
            def synth(self, text, out_path, ref=None):
                sr = 24000
                t = np.arange(int(sr * 0.5)) / sr
                tone = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
                x = np.concatenate([np.zeros(int(sr * 0.35), dtype=np.float32), tone,
                                    np.zeros(int(sr * 0.4), dtype=np.float32)])
                write_wav(x, sr, out_path)

        ln = {"id": 0, "speaker": "S0", "translation": "नमस्ते", "flags": []}
        with tempfile.TemporaryDirectory() as d:
            tts_mod._voice_line(ln, FakeBackend(), {}, {"S0": 0}, Path(d), Config({"tts": {}}))
            self.assertTrue(Path(ln["audio_path"]).exists())
        self.assertAlmostEqual(ln["audio_dur"], 0.5 + 0.04 + 0.08, delta=0.1)


class TestSegments(unittest.TestCase):
    def test_dominant_speaker_and_merge(self):
        turns = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
                 {"start": 5.0, "end": 10.0, "speaker": "SPEAKER_01"}]
        self.assertEqual(dominant_speaker(0.5, 2.0, turns), "SPEAKER_00")
        self.assertEqual(dominant_speaker(5.2, 8.0, turns), "SPEAKER_01")
        asr = [
            {"id": 0, "start": 0.2, "end": 2.0, "text": "Merhaba"},
            {"id": 1, "start": 2.1, "end": 4.0, "text": "nasilsin"},
            {"id": 2, "start": 4.2, "end": 4.5, "text": "evet"},      # too short -> dropped
            {"id": 3, "start": 5.5, "end": 7.5, "text": "Iyiyim"},
        ]
        lines = build_lines(asr, turns, Config())
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["speaker"], "SPEAKER_00")
        self.assertEqual(lines[0]["text"], "Merhaba nasilsin")
        self.assertEqual(lines[1]["speaker"], "SPEAKER_01")
        self.assertEqual([ln["id"] for ln in lines], [0, 1])


class TestTranslateHelpers(unittest.TestCase):
    def test_budget(self):
        cfg = Config()
        self.assertEqual(budget_chars(2.0, cfg), int(round(2.0 * 15.0 * 1.08)))

    def test_parse_fenced_json(self):
        out = '```json\n[{"id": 1, "text": "नमस्ते"}, {"id": 2, "text": "कैसे हो"}]\n```'
        arr = parse_json_array(out)
        self.assertEqual(arr[1]["text"], "कैसे हो")

    def test_parse_garbage_raises(self):
        with self.assertRaises(ValueError):
            parse_json_array("sorry I cannot do that")

    def test_prompt_has_rules_and_json(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi"})
        p = build_prompt([{"id": 0, "start": 1.0, "end": 3.0, "text": "Merhaba"}], cfg)
        self.assertIn("Turkish to Hindi", p)
        self.assertIn("max_chars", p)
        self.assertIn("Merhaba", p)

    def test_malformed_batch_item_does_not_discard_the_rest(self):
        from duborchestra.stages.translate import _items_from_output, _translate_into

        class _T:
            def __init__(self):
                self.calls = 0

            def chat(self, prompt):
                self.calls += 1
                return ('[{"id": "oops", "text": "bad id"}, "not an object", {"id": 0, "text": "नमस्ते"}, '
                        '{"id": 1, "text": "कैसे हो"}]')

        cfg = Config({"source_lang": "tr", "target_lang": "hi"})
        lines = [{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [], "max_chars": 30},
                 {"id": 1, "start": 2.0, "end": 4.0, "text": "Nasılsın", "flags": [], "max_chars": 30}]
        t = _T()
        _translate_into(t, lines, cfg)
        self.assertEqual([ln["translation"] for ln in lines], ["नमस्ते", "कैसे हो"])
        self.assertEqual(t.calls, 1)                       # one batch call, no per-line retries
        self.assertFalse(any(ln["flags"] for ln in lines))
        self.assertEqual(_items_from_output('[{"id": null, "text": "x"}, {"id": 2, "text": "ok"}]'), [(2, "ok")])

    def test_over_budget_line_gets_one_shrink_pass(self):
        from duborchestra.stages.translate import _translate_into

        long_hi = "यह एक बहुत ही लंबा अनुवाद है जो समय सीमा से बाहर चला जाता है"
        short_hi = "यह छोटा है"                      # 10 characters

        class _T:
            def __init__(self, shorter=short_hi):
                self.prompts: list[str] = []
                self.shorter = shorter

            def chat(self, prompt):
                self.prompts.append(prompt)
                if "too long for its time slot" in prompt:
                    return self.shorter
                return json.dumps([{"id": 0, "text": long_hi}])

        cfg = Config({"source_lang": "tr", "target_lang": "hi"})
        lines = [{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [], "max_chars": 10}]
        t = _T()
        _translate_into(t, lines, cfg)
        self.assertEqual(lines[0]["translation"], short_hi)       # the shorter draft wins
        self.assertEqual(len(t.prompts), 2)                       # batch call + exactly one shrink pass
        self.assertIn("too long for its time slot", t.prompts[1])
        self.assertIn("max 10 characters", t.prompts[1])
        self.assertNotIn("over_budget", lines[0]["flags"])

        # a "shorter" reply that is not shorter (or is the source text) is rejected -> draft kept + flag
        lines2 = [{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [], "max_chars": 10}]
        _translate_into(_T(shorter="Merhaba"), lines2, cfg)
        self.assertEqual(lines2[0]["translation"], long_hi)
        self.assertIn("over_budget", lines2[0]["flags"])

        # a failed shrink call never loses the draft
        class _Boom(_T):
            def chat(self, prompt):
                self.prompts.append(prompt)
                if "too long for its time slot" in prompt:
                    raise RuntimeError("context overflow")
                return json.dumps([{"id": 0, "text": long_hi}])

        lines3 = [{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [], "max_chars": 10}]
        _translate_into(_Boom(), lines3, cfg)
        self.assertEqual(lines3[0]["translation"], long_hi)
        self.assertIn("over_budget", lines3[0]["flags"])

    def test_over_budget_is_flagged_just_past_the_budget(self):
        # Regression: the flag used to need > 1.35x the budget, so a 20% overflow reached the timing
        # solver unflagged and ended up as slow motion. Anything past the budget is now flagged.
        from duborchestra.stages.translate import _translate_into

        class _T:
            def chat(self, prompt):
                if "too long for its time slot" in prompt:
                    return "नमस्ते दोस्तों आज"            # still over budget after the shrink pass
                return json.dumps([{"id": 0, "text": "नमस्ते दोस्तों आज"}])

        cfg = Config({"source_lang": "tr", "target_lang": "hi"})
        lines = [{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [], "max_chars": 10}]
        _translate_into(_T(), lines, cfg)
        self.assertIn("over_budget", lines[0]["flags"])


class TestGpuMemoryRelease(unittest.TestCase):
    """Stages run one at a time and each stage hands its VRAM back before the next one starts."""

    def test_noop_when_torch_was_never_imported(self):
        from duborchestra import pipeline
        with mock.patch.dict(sys.modules, {"torch": None}):
            pipeline.release_gpu_memory()                      # must not raise

    def test_calls_empty_cache_when_cuda_is_available(self):
        from duborchestra import pipeline
        calls = []
        fake = types.SimpleNamespace(cuda=types.SimpleNamespace(
            is_available=lambda: True, empty_cache=lambda: calls.append(1)))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            pipeline.release_gpu_memory()
        self.assertEqual(calls, [1])

    def test_cuda_probe_errors_are_swallowed(self):
        from duborchestra import pipeline
        def boom():
            raise RuntimeError("no driver")
        fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=boom, empty_cache=lambda: None))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            pipeline.release_gpu_memory()                      # must not raise

    def test_run_stage_releases_after_each_stage_and_skips_cached(self):
        from duborchestra import pipeline
        with tempfile.TemporaryDirectory() as d:
            p = object.__new__(pipeline.Pipeline)
            p.workdir = Path(d)
            p.force = False
            p.log = lambda *_: None
            ran = []
            p._stage_extract = lambda: ran.append("extract")
            with mock.patch.object(pipeline, "release_gpu_memory") as rel:
                p.run_stage("extract")
                self.assertEqual(rel.call_count, 1)
                (Path(d) / "01_extract.json").write_text("{}", encoding="utf-8")
                p.run_stage("extract")                         # cached -> nothing loaded, nothing to release
                self.assertEqual(rel.call_count, 1)
            self.assertEqual(ran, ["extract"])

    def test_failed_stage_never_leaves_a_cached_artifact(self):
        # Regression: run_tts saves 07_tts.json BEFORE the 0/N gate raises, so the next run logged
        # "skip tts (cached)" and died at render with "none of the N line(s) has synthesized speech".
        from duborchestra import pipeline
        with tempfile.TemporaryDirectory() as d:
            p = object.__new__(pipeline.Pipeline)
            p.workdir = Path(d)
            p.force = False
            p.log = lambda *_: None
            calls = []

            def boom():
                calls.append(1)
                (Path(d) / "07_tts.json").write_text('[{"id": 0}]', encoding="utf-8")
                raise RuntimeError("no speech was synthesized")

            p._stage_tts = boom
            with mock.patch.object(pipeline, "release_gpu_memory"):
                with self.assertRaises(RuntimeError):
                    p.run_stage("tts")
                self.assertFalse((Path(d) / "07_tts.json").exists())
                with self.assertRaises(RuntimeError):
                    p.run_stage("tts")                     # retried, not skipped as cached
            self.assertEqual(len(calls), 2)


class TestSrtAndRouting(unittest.TestCase):
    def test_fmt_ts(self):
        self.assertEqual(fmt_ts(3725.5), "01:02:05,500")
        self.assertEqual(fmt_ts(0), "00:00:00,000")

    def test_write_srt(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.srt"
            write_srt([{"new_start": 1.0, "new_end": 2.5, "translation": "नमस्ते"}], p)
            txt = p.read_text(encoding="utf-8")
            self.assertIn("00:00:01,000 --> 00:00:02,500", txt)
            self.assertIn("नमस्ते", txt)

    def test_write_srt_numbers_only_emitted_cues(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.srt"
            write_srt([{"new_start": 0.0, "new_end": 1.0, "translation": ""},
                       {"new_start": 1.0, "new_end": 2.0, "translation": "one"},
                       {"new_start": 2.0, "new_end": 3.0, "translation": "two"}], p)
            nums = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.isdigit()]
            self.assertEqual(nums, ["1", "2"])


class TestLanguages(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(WHISPER_LANGS), 99)
        self.assertEqual(len(VOXCPM2_LANGS), 30)
        self.assertIn("hi", VOXCPM2_LANGS)
        self.assertIn("tr", VOXCPM2_LANGS)
        self.assertIn("tr", WHISPER_LANGS)
        self.assertIn("99", summary())


class TestAutoDetect(unittest.TestCase):
    def test_resolve_language(self):
        from duborchestra.stages.asr import resolve_language
        self.assertIsNone(resolve_language(Config()))                          # default: auto
        self.assertIsNone(resolve_language(Config({"source_lang": "auto"})))
        self.assertIsNone(resolve_language(Config({"source_lang": "Automatic"})))
        self.assertEqual(resolve_language(Config({"source_lang": "tr"})), "tr")

    def test_defaults_auto(self):
        cfg = Config()
        self.assertIsNone(cfg.get("diarize.num_speakers"))   # speakers always auto-detected by default
        self.assertEqual(cfg.get("source_lang"), "auto")

    def test_lang_names_cover_all_whisper_langs(self):
        from duborchestra.languages import WHISPER_LANG_NAMES
        from duborchestra.stages.translate import lang_name
        self.assertEqual(set(WHISPER_LANG_NAMES), set(WHISPER_LANGS))
        self.assertEqual(lang_name("sr"), "Serbian")
        cfg = Config({"source_lang": "sr", "target_lang": "hi"})
        self.assertIn("Serbian to Hindi", build_prompt([{"id": 0, "start": 0.0, "end": 2.0, "text": "Zdravo"}], cfg))

    def test_pipeline_skip_log(self):
        from duborchestra.pipeline import Pipeline
        with tempfile.TemporaryDirectory() as d:
            logs = []
            pipe = Pipeline(Config({"workdir": d}), "dummy.mp4", log=logs.append)
            pipe.art("extract").write_text("{}", encoding="utf-8")
            pipe.run_stage("extract")
            self.assertEqual(logs, ["[1/9] skip extract (cached)"])


class TestAsrAudioLoading(unittest.TestCase):
    """faster-whisper must receive pre-decoded samples, never its own PyAV decoder (breaks on PyAV 19)."""

    def _run(self, decoded=None, boom=False):
        from duborchestra.stages import asr
        seen = {}

        class FakeModel:
            def __init__(self, *a, **kw):
                pass

            def transcribe(self, audio, **kw):
                seen["audio"] = audio
                seen["kw"] = kw
                seg = types.SimpleNamespace(start=0.0, end=1.2, text=" merhaba", words=[
                    types.SimpleNamespace(start=0.0, end=0.6, word=" merhaba")])
                info = types.SimpleNamespace(language="tr", language_probability=0.98, duration=1.2)
                return iter([seg]), info

        def fake_decode(path, sr=16000):
            if boom:
                raise RuntimeError("ffmpeg missing")
            return decoded

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "03_asr.json"
        with mock.patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=FakeModel)}), \
                mock.patch.object(asr, "decode_audio", fake_decode):
            data = asr.run_asr(Path(tmp.name) / "source_16k.wav", Config(), out)
        return seen, data, out

    def test_passes_decoded_samples_not_the_path(self):
        import numpy as np
        samples = np.linspace(-0.5, 0.5, 32000, dtype=np.float32)
        seen, data, out = self._run(decoded=samples)
        self.assertIsInstance(seen["audio"], np.ndarray)
        self.assertEqual(seen["audio"].dtype, np.float32)
        self.assertEqual(seen["audio"].shape, (32000,))
        self.assertIsNone(seen["kw"]["language"])              # auto-detect
        self.assertTrue(seen["kw"]["word_timestamps"])
        self.assertEqual(data["language"], "tr")
        self.assertEqual(data["segments"][0]["text"], "merhaba")
        self.assertEqual(data["segments"][0]["words"][0]["word"], " merhaba")
        self.assertTrue(out.exists())

    def test_falls_back_to_path_when_decode_fails_or_is_empty(self):
        import numpy as np
        seen, _, _ = self._run(boom=True)
        self.assertIsInstance(seen["audio"], str)
        self.assertTrue(seen["audio"].endswith("source_16k.wav"))
        seen, _, _ = self._run(decoded=np.zeros(0, dtype=np.float32))
        self.assertIsInstance(seen["audio"], str)


class TestSubtitles(unittest.TestCase):
    def test_ass_color_bgr(self):
        from duborchestra.utils.ass import ass_color
        self.assertEqual(ass_color("#FFFFFF"), "&H00FFFFFF")
        self.assertEqual(ass_color("#FFE600"), "&H0000E6FF")          # RGB -> BGR
        self.assertEqual(ass_color("#000000", alpha=0x80), "&H80000000")

    def test_fmt_ass_ts(self):
        from duborchestra.utils.ass import fmt_ass_ts
        self.assertEqual(fmt_ass_ts(3725.5), "1:02:05.50")
        self.assertEqual(fmt_ass_ts(0), "0:00:00.00")

    def test_subtitle_text_selection(self):
        from duborchestra.utils.ass import subtitle_lines
        lines = [{"new_start": 1.0, "new_end": 2.5, "translation": "नमस्ते", "text": "Merhaba"}]
        self.assertEqual(subtitle_lines(lines, "target")[0]["text"], "नमस्ते")
        self.assertEqual(subtitle_lines(lines, "source")[0]["text"], "Merhaba")
        self.assertEqual(subtitle_lines(lines, "none"), [])

    def test_write_ass(self):
        from duborchestra.utils.ass import write_ass
        lines = [{"start": 1.0, "end": 2.5, "text": "नमस्ते {x}\nदो"}]
        with tempfile.TemporaryDirectory() as d:
            p = write_ass(lines, Path(d) / "a.ass", width=1920, height=1080, font="Noto Sans", font_size=56)
            txt = p.read_text(encoding="utf-8")
            self.assertIn("PlayResY: 1080", txt)
            self.assertIn("Style: Default,Noto Sans,56,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3.0,2.0,2,40,40,48,1", txt)
            self.assertIn("Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,नमस्ते (x)\\Nदो", txt)

    def test_default_subtitle_font_is_arial(self):
        from duborchestra.utils.ass import write_ass
        self.assertEqual(Config().get("subtitles.font"), "Arial")
        with tempfile.TemporaryDirectory() as d:
            txt = write_ass([{"start": 0.0, "end": 1.0, "text": "hi"}], Path(d) / "a.ass").read_text(encoding="utf-8")
        self.assertIn("Style: Default,Arial,56,", txt)

    def test_resolve_font_picks_an_installed_fallback(self):
        from duborchestra.utils import ass as ass_mod
        cases = [
            ({"arial", "liberation sans"}, "Arial", "Arial"),            # installed as asked -> unchanged
            ({"liberation sans", "dejavu sans"}, "Arial", "Liberation Sans"),  # Linux without Arial
            ({"helvetica", "dejavu sans"}, "Arial", "Helvetica"),
            ({"dejavu sans"}, "Arial", "DejaVu Sans"),
            ({"liberation sans"}, "Gotham", "Liberation Sans"),          # proprietary / missing -> clean sans
            ({"noto sans devanagari", "arial"}, "Noto Sans Devanagari", "Noto Sans Devanagari"),  # keep a real choice
            (set(), "Arial", "Arial"),                                    # no fontconfig: trust the name
        ]
        for installed, asked, expected in cases:
            with mock.patch.object(ass_mod, "installed_font_families", lambda s=frozenset(installed): s):
                self.assertEqual(ass_mod.resolve_font(asked), expected, (installed, asked))
        with mock.patch.object(ass_mod, "installed_font_families", lambda: frozenset({"arial"})):
            self.assertEqual(ass_mod.resolve_font(""), "Arial")
            self.assertEqual(ass_mod.resolve_font("   "), "Arial")
            self.assertEqual(ass_mod.resolve_font(None), "Arial")

    def test_config_defaults(self):
        cfg = Config()
        self.assertTrue(cfg.get("chunk.enabled"))          # long videos are split + stitched automatically
        self.assertEqual(cfg.get("subtitles.language"), "none")
        self.assertEqual(cfg.get("render.bed"), "separated")   # vocal-separated music/SFX bed under the dub
        self.assertEqual(cfg.get("render.bed_model"), "auto")
        self.assertEqual(cfg.get("render.bed_device"), "auto")


if __name__ == "__main__":
    unittest.main(verbosity=2)
