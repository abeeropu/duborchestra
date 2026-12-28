"""Tests for the universal (any-duration) dubbing machine: chunk planning, piece cutting,
cross-piece speaker bank, stitching, merged SRT, resume, Pipeline bank wiring, CLI flags.

Run:  python -m unittest discover -s tests -v   (from the duborchestra/ folder)
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import chunker, cli, speakers, universal  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.pipeline import Pipeline  # noqa: E402
from duborchestra.speakers import SpeakerBank  # noqa: E402
from duborchestra.utils import bin_path, fmt_ts, load_json, probe, run, save_json, stitch_videos  # noqa: E402


def _wav(path: Path, seconds: float, sr: int = 16000, freq: float | None = None) -> Path:
    n = int(round(seconds * sr))
    if freq:
        t = np.arange(n) / float(sr)
        x = (0.4 * np.sin(2 * np.pi * freq * t) * 32767.0).astype("<i2")
    else:
        x = np.zeros(n, dtype="<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return path


def _tone_silence_wav(path: Path, parts: list[tuple[float, float | None]], sr: int = 16000) -> Path:
    """parts: [(seconds, freq or None for silence)] -> 16k mono wav."""
    chunks = []
    for sec, freq in parts:
        n = int(round(sec * sr))
        if freq:
            t = np.arange(n) / float(sr)
            chunks.append(0.4 * np.sin(2 * np.pi * freq * t))
        else:
            chunks.append(np.zeros(n))
    x = (np.concatenate(chunks) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return path


def _video(path: Path, seconds: float, audio_wav: Path | None = None, size: str = "160x120", fps: int = 25) -> Path:
    """Synthetic mp4: testsrc video + (tone or the given wav) audio."""
    cmd = [bin_path("ffmpeg"), "-y", "-v", "error",
           "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}:duration={seconds}"]
    if audio_wav is not None:
        cmd += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    else:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc=0.4*sin(2*PI*440*t):d={seconds}:s=48000", "-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-q:a", "2", "-ar", "48000", str(path)]
    run(cmd)
    return path


# --------------------------------------------------------------------------- chunk planning
class TestPlanChunks(unittest.TestCase):
    """Defaults: cuts live in the 5-6 min window (min 300, max 360), target 330, hard max 480,
    a sentence pause is >= 0.6 s, a leftover tail shorter than 45 s is absorbed."""

    def test_defaults_are_the_5_to_6_minute_window(self):
        c = Config()
        self.assertEqual((c.get("chunk.min_seconds"), c.get("chunk.max_seconds")), (300, 360))
        self.assertEqual((c.get("chunk.target_seconds"), c.get("chunk.hard_max_seconds")), (330, 480))
        self.assertEqual((c.get("chunk.sentence_pause_seconds"), c.get("chunk.min_tail_seconds")), (0.6, 45))

    def test_short_video_is_single_pass(self):
        cfg = Config()
        self.assertEqual(chunker.plan_chunks(355.0, [], cfg), [{"index": 0, "start": 0.0, "end": 355.0, "duration": 355.0}])
        self.assertEqual(chunker.plan_chunks(360.0, [], cfg)[0]["duration"], 360.0)

    def test_disabled_is_single_pass(self):
        cfg = Config({"chunk": {"enabled": False}})
        self.assertEqual(len(chunker.plan_chunks(7200.0, [], cfg)), 1)

    def test_cuts_at_sentence_pauses_inside_the_window_and_covers_everything(self):
        cfg = Config()
        dur = 1500.0
        sil = [(326.0, 328.2), (655.0, 656.4), (990.0, 992.0), (1320.0, 1321.0)]
        plan = chunker.plan_chunks(dur, sil, cfg)
        self.assertEqual(plan[0]["start"], 0.0)
        self.assertEqual(plan[-1]["end"], dur)
        for a, b in zip(plan, plan[1:]):
            self.assertAlmostEqual(a["end"], b["start"], places=3)      # contiguous, no gaps / overlaps
        self.assertEqual([c["end"] for c in plan[:-1]], [327.1, 655.7, 991.0, 1320.5])   # pause midpoints
        for c in plan[:-1]:
            self.assertGreaterEqual(c["duration"], 300.0)               # 5 min minimum
            self.assertLessEqual(c["duration"], 360.0)                  # 6 min maximum
        self.assertEqual(plan[-1]["duration"], 179.5)                   # leftover tail stays as the last piece

    def test_longest_pause_in_the_window_wins(self):
        cfg = Config()
        # 5:05 is only a 0.4 s breath; the 1.5 s pause at 5:20 and the 1.2 s one at 5:45 are sentence ends
        plan = chunker.plan_chunks(1500.0, [(305.0, 305.4), (320.0, 321.5), (345.0, 346.2)], cfg)
        self.assertEqual(plan[0]["end"], 320.75)

    def test_ties_go_to_the_pause_closest_to_target(self):
        cfg = Config()
        plan = chunker.plan_chunks(1500.0, [(308.0, 309.0), (350.0, 351.0)], cfg)   # both 1.0 s; target 330 s
        self.assertEqual(plan[0]["end"], 350.5)

    def test_cut_is_never_placed_before_min_seconds(self):
        cfg = Config()
        plan = chunker.plan_chunks(1500.0, [(50.0, 53.0), (290.0, 292.0), (330.0, 331.4)], cfg)
        self.assertEqual(plan[0]["end"], 330.7)                         # 2-3 s pauses at 0:51 / 4:51 are not eligible

    def test_sentence_pause_slightly_after_window_beats_short_breath_inside(self):
        cfg = Config()
        # the window only holds a 0.4 s breath at 5:30; a real 1.2 s sentence pause sits at 6:40 (<= hard max 8 min)
        plan = chunker.plan_chunks(1500.0, [(330.0, 330.4), (400.0, 401.2)], cfg)
        self.assertEqual(plan[0]["end"], 400.6)
        self.assertLessEqual(plan[0]["duration"], 480.0)

    def test_sentence_pause_beyond_hard_max_is_not_used(self):
        cfg = Config()
        plan = chunker.plan_chunks(1500.0, [(330.0, 330.4), (485.0, 486.2)], cfg)   # 8:05 is past hard max 8:00
        self.assertEqual(plan[0]["end"], 330.2)                         # falls back to the longest pause in the window

    def test_short_pauses_inside_window_are_used_when_no_sentence_pause_exists(self):
        cfg = Config()
        plan = chunker.plan_chunks(1500.0, [(310.0, 310.4), (340.0, 340.5)], cfg)
        self.assertEqual(plan[0]["end"], 340.25)

    def test_hard_cut_at_max_only_when_there_is_no_pause_at_all(self):
        cfg = Config()
        plan = chunker.plan_chunks(1500.0, [], cfg)
        self.assertEqual([c["end"] for c in plan[:-1]], [360.0, 720.0, 1080.0, 1440.0])
        self.assertEqual([c["duration"] for c in plan], [360.0, 360.0, 360.0, 360.0, 60.0])

    def test_tail_stub_is_absorbed_into_the_last_piece(self):
        cfg = Config()
        self.assertEqual(chunker.plan_chunks(380.0, [], cfg), [{"index": 0, "start": 0.0, "end": 380.0, "duration": 380.0}])
        self.assertEqual(len(chunker.plan_chunks(400.0, [(330.0, 331.2)], cfg)), 1)     # 40 s tail < 45 s -> no split
        plan = chunker.plan_chunks(420.0, [(330.0, 331.2)], cfg)                        # 60 s tail >= 45 s -> split
        self.assertEqual([c["end"] for c in plan], [330.6, 420.0])

    def test_every_piece_stays_in_range_on_a_one_hour_video(self):
        cfg = Config()
        dur = 3600.0
        # breaths every 9 s (0.4 s) and a sentence pause every 45 s (1.3 s)
        sil = [(float(t), t + (1.3 if i % 5 == 0 else 0.4)) for i, t in enumerate(range(8, 3590, 9))]
        plan = chunker.plan_chunks(dur, sil, cfg)
        self.assertEqual(plan[0]["start"], 0.0)
        self.assertEqual(plan[-1]["end"], dur)
        for a, b in zip(plan, plan[1:]):
            self.assertAlmostEqual(a["end"], b["start"], places=3)
        for c in plan[:-1]:
            self.assertGreaterEqual(c["duration"], 300.0)
            self.assertLessEqual(c["duration"], 360.0)
        self.assertGreaterEqual(plan[-1]["duration"], 45.0)
        self.assertLessEqual(plan[-1]["duration"], 360.0 + 45.0)
        self.assertGreaterEqual(len(plan), 10)                          # ~1 hour / ~5.3 min
        # every cut landed on a sentence pause (mid of a 1.3 s pause), never on a 0.4 s breath
        mids = {(t + 0.65) for t, e in sil if round(e - t, 1) == 1.3}
        for c in plan[:-1]:
            self.assertTrue(any(abs(c["end"] - m) < 0.01 for m in mids), c)


class TestDetectSilences(unittest.TestCase):
    def test_real_ffmpeg_silencedetect(self):
        with tempfile.TemporaryDirectory() as td:
            wav = _tone_silence_wav(Path(td) / "a.wav", [(1.0, 440), (0.8, None), (1.0, 440), (0.5, None)])
            sil = chunker.detect_silences(wav, noise_db=-35, min_seconds=0.35, duration=3.3)
        self.assertEqual(len(sil), 2, sil)
        self.assertAlmostEqual(sil[0][0], 1.0, delta=0.12)
        self.assertAlmostEqual(sil[0][1], 1.8, delta=0.12)
        self.assertAlmostEqual(sil[1][0], 2.8, delta=0.12)
        self.assertAlmostEqual(sil[1][1], 3.3, delta=0.12)              # trailing silence closed at the duration


# --------------------------------------------------------------------------- real ffmpeg cut + stitch
class TestCutAndStitch(unittest.TestCase):
    def test_cut_pieces_and_stitch_back(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "in.mp4", 3.0)
            c1 = chunker.cut_chunk(src, 0.0, 1.2, td / "c1.mp4")
            c2 = chunker.cut_chunk(src, 1.2, 3.0, td / "c2.mp4")
            p1, p2 = probe(c1), probe(c2)
            self.assertAlmostEqual(p1["duration"], 1.2, delta=0.15)
            self.assertAlmostEqual(p2["duration"], 1.8, delta=0.15)
            self.assertEqual((p1["width"], p1["height"], p1["has_audio"]), (160, 120, True))
            out = td / "out.mp4"
            stitch_videos([c1, c2], out, td)
            po = probe(out)
            self.assertTrue(po["has_video"] and po["has_audio"])
            self.assertAlmostEqual(po["duration"], 3.0, delta=0.3)
            self.assertEqual((po["width"], po["height"]), (160, 120))
            # single piece: plain copy
            one = td / "one.mp4"
            stitch_videos([c1], one, td)
            self.assertTrue(one.exists() and one.stat().st_size == c1.stat().st_size)

    def test_stitch_falls_back_to_reencode(self):
        class R:
            def __init__(self, rc, err=""):
                self.returncode, self.stderr = rc, err

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            if len(calls) == 1:
                return R(1, "copy failed")
            Path(cmd[-1]).write_bytes(b"x")
            return R(0)

        with tempfile.TemporaryDirectory() as td, \
             mock.patch("duborchestra.utils.ffmpeg.subprocess.run", fake_run):
            stitch_videos([Path(td) / "a.mp4", Path(td) / "b.mp4"], Path(td) / "o.mp4", td)
        self.assertEqual(len(calls), 2)
        self.assertIn("-c", calls[0])
        self.assertIn("libx264", calls[1])

    def test_stitch_failure_raises(self):
        class R:
            returncode, stderr = 1, "boom"

        with tempfile.TemporaryDirectory() as td, \
             mock.patch("duborchestra.utils.ffmpeg.subprocess.run", lambda cmd, **kw: R()):
            with self.assertRaises(RuntimeError):
                stitch_videos([Path(td) / "a.mp4", Path(td) / "b.mp4"], Path(td) / "o.mp4", td)


# --------------------------------------------------------------------------- speaker bank
def _clip(td: Path, name: str, seconds: float = 2.0) -> Path:
    return _wav(td / name, seconds, freq=220)


class TestSpeakerBank(unittest.TestCase):
    def _bank(self, td: Path, vecs: dict[str, list[float]], cfg: Config | None = None, log=None):
        def embed(path: str) -> list[float]:
            return vecs[Path(path).name]

        return SpeakerBank(td / "bank", cfg or Config(), embed_fn=embed, log=log or (lambda m: None))

    def test_same_voice_across_chunks_and_new_voices(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vecs = {"a.wav": [1.0, 0.0, 0.0], "a2.wav": [0.95, 0.05, 0.0], "b.wav": [0.0, 1.0, 0.0],
                    "c.wav": [0.05, 0.95, 0.0], "d.wav": [0.0, 0.0, 1.0]}
            bank = self._bank(td, vecs)
            self.assertEqual(bank.assign("S0", _clip(td, "a.wav"), 0), "G0")
            self.assertEqual(bank.assign("S0", _clip(td, "a2.wav", 3.0), 1), "G0")   # same person, chunk 1
            self.assertEqual(bank.assign("S1", _clip(td, "b.wav"), 0), "G1")
            self.assertEqual(bank.assign("S0", _clip(td, "c.wav"), 1), "G1")         # host B was "S0" in piece 2
            self.assertEqual(bank.assign("S2", _clip(td, "d.wav"), 1), "G2")         # orthogonal -> new voice
            g0 = bank.data["speakers"][0]
            self.assertEqual(g0["chunks"], [0, 1])
            self.assertEqual(g0["local"], ["S0"])
            self.assertAlmostEqual(g0["seconds"], 5.0, delta=0.05)                   # reference grows across pieces
            self.assertTrue((bank.dir / "G0.wav").exists())
            self.assertEqual(set(bank.refs_for([{"speaker": "G0"}, {"speaker": "G2"}])), {"G0", "G2"})

    def test_reference_capped_at_ref_max(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vecs = {"a.wav": [1.0, 0.0], "a2.wav": [1.0, 0.0]}
            bank = self._bank(td, vecs, Config({"tts": {"ref_max_seconds": 4.0}}))
            bank.assign("S0", _clip(td, "a.wav", 2.0), 0)
            bank.assign("S0", _clip(td, "a2.wav", 3.0), 1)
            self.assertAlmostEqual(bank.data["speakers"][0]["seconds"], 4.0, delta=0.05)

    def test_bank_persists_and_continues_after_restart(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vecs = {"a.wav": [1.0, 0.0], "b.wav": [0.0, 1.0]}
            bank = self._bank(td, vecs)
            bank.reset_if_changed("video.mp4")
            bank.assign("S0", _clip(td, "a.wav"), 0)
            bank.assign("S1", _clip(td, "b.wav"), 0)
            bank.save()
            bank2 = self._bank(td, vecs)
            bank2.reset_if_changed("video.mp4")                     # same input -> keep speakers
            self.assertEqual(len(bank2.data["speakers"]), 2)
            self.assertEqual(bank2.assign("S0", _clip(td, "b.wav"), 1), "G1")
            self.assertEqual(bank2.assign("S9", _clip(td, "a.wav"), 1), "G0")
            bank2.reset_if_changed("other.mp4")                     # different input -> fresh bank
            self.assertEqual(bank2.data["speakers"], [])
            self.assertEqual(bank2.assign("S0", _clip(td, "a.wav"), 0), "G0")

    def test_embedding_failure_degrades_gracefully(self):
        def broken(_path):
            raise RuntimeError("model offline")

        logs: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            bank = SpeakerBank(td / "bank", Config(), embed_fn=broken, log=logs.append)
            g0 = bank.assign("S0", _clip(td, "a.wav"), 0)
            g1 = bank.assign("S1", _clip(td, "b.wav"), 0)
            self.assertEqual((g0, g1), ("G0", "G1"))
            self.assertTrue((bank.dir / "G0.wav").exists())          # ref still stored -> cloning still works
            self.assertEqual(sum("embedding unavailable" in m for m in logs), 1)
            self.assertIsNone(bank.data["speakers"][0]["embedding"])

    def test_assign_without_clip_creates_voice_without_ref(self):
        with tempfile.TemporaryDirectory() as td:
            bank = SpeakerBank(Path(td) / "bank", Config(), embed_fn=lambda p: [1.0], log=lambda m: None)
            gid = bank.assign("S0", None, 0)
            self.assertEqual(gid, "G0")
            self.assertEqual(bank.refs_for(), {})
            self.assertIsNone(bank.data["speakers"][0]["ref"])

    def test_assign_chunk_relabels_lines_and_turns(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = _wav(td / "in.wav", 6.0, freq=330)
            vecs = {"S0.wav": [1.0, 0.0], "S1.wav": [0.0, 1.0]}
            bank = SpeakerBank(td / "bank", Config(), embed_fn=lambda p: vecs[Path(p).name], log=lambda m: None)
            turns = [{"speaker": "S0", "start": 0.0, "end": 3.0}, {"speaker": "S1", "start": 3.0, "end": 6.0}]
            lines = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 3.0, "text": "a", "flags": []},
                     {"id": 1, "speaker": "S1", "start": 3.0, "end": 6.0, "text": "b", "flags": []}]
            mapping = speakers.assign_chunk(bank, Config(), audio, td / "w", turns, lines, chunk_index=2)
            self.assertEqual(mapping, {"S0": "G0", "S1": "G1"})
            self.assertEqual([ln["speaker"] for ln in lines], ["G0", "G1"])
            self.assertEqual([t["speaker"] for t in turns], ["G0", "G1"])
            self.assertTrue((td / "w" / "_speaker_refs" / "S0.wav").exists())
            saved = load_json(td / "w" / "_speaker_refs" / "mapping.json")
            self.assertEqual(saved["chunk"], 2)
            self.assertEqual(bank.data["speakers"][0]["chunks"], [2])

    def test_speaker_slots_are_stable_for_global_ids(self):
        from duborchestra.stages.tts import speaker_indices
        self.assertEqual(speaker_indices(["G0", "G1"]), {"G0": 0, "G1": 1})
        self.assertEqual(speaker_indices(["G1"]), {"G1": 1})            # piece with only host B -> still slot 1
        self.assertEqual(speaker_indices(["S0", "S1"]), {"S0": 0, "S1": 1})


# --------------------------------------------------------------------------- Pipeline + bank wiring
class TestPipelineSpeakerBank(unittest.TestCase):
    def test_segments_relabels_and_tts_uses_bank_refs(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            wav = _wav(td / "in.wav", 6.0, freq=300)
            cfg = Config({"workdir": str(td / "work")})
            pipe = Pipeline(cfg, str(wav), log=lambda m: None)
            save_json(pipe.art("extract"), {"input": str(wav), "meta": {"duration": 6.0}})
            save_json(pipe.art("asr"), {"language": "en", "segments": [
                {"start": 0.0, "end": 2.5, "text": "hello"}, {"start": 2.5, "end": 5.0, "text": "world"}]})
            save_json(pipe.art("diarize"), {"turns": [
                {"speaker": "S0", "start": 0.0, "end": 2.5}, {"speaker": "S1", "start": 2.5, "end": 5.0}]})
            bank = SpeakerBank(td / "bank", cfg,
                               embed_fn=lambda p: [1.0, 0.0] if Path(p).name.startswith("S0") else [0.0, 1.0],
                               log=lambda m: None)
            pipe.speaker_bank = bank
            pipe.run_stage("segments")
            lines = load_json(pipe.art("segments"))
            self.assertEqual([ln["speaker"] for ln in lines], ["G0", "G1"])
            self.assertEqual(load_json(td / "work" / "05b_speakers.json")["mapping"], {"S0": "G0", "S1": "G1"})
            self.assertEqual(set(bank.refs_for(lines)), {"G0", "G1"})

            save_json(pipe.art("translate"), lines)
            captured: dict = {}

            def fake_run_tts(lns, refs, c, workdir, out_path):
                captured["refs"] = dict(refs)
                for ln in lns:                       # a synthesized line carries its audio path
                    ln["audio_path"] = str(Path(workdir) / "tts" / f"line_{int(ln['id']):04d}.wav")
                    ln["audio_dur"] = 2.0
                save_json(out_path, lns)
                return lns

            logs: list[str] = []
            pipe.log = logs.append
            with mock.patch("duborchestra.pipeline.tts.run_tts", fake_run_tts):
                pipe.run_stage("tts")
            self.assertEqual(set(captured["refs"]), {"G0", "G1"})
            self.assertTrue(captured["refs"]["G0"].endswith("G0.wav"))
            self.assertTrue(any("bank reference clip(s)" in m for m in logs))


# --------------------------------------------------------------------------- universal orchestrator (stub pipeline)
class StubPipeline:
    """Stands in for Pipeline: writes a 'dubbed' piece = the chunk itself + fake timeline/SRT/report."""
    instances: list["StubPipeline"] = []

    def __init__(self, cfg, input_path, force=False, log=print):
        self.cfg = cfg
        self.input = str(input_path)
        self.force = force
        self.log = log
        self.speaker_bank = None
        StubPipeline.instances.append(self)

    def run(self, only=None, from_stage=None, to_stage=None):
        wd = Path(self.cfg.get("workdir"))
        out = wd / "09_render"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.input, out / "final.mp4")
        d = float(probe(self.input)["duration"])
        lines = [{"id": 0, "speaker": "G0", "start": 0.0, "end": d, "new_start": 0.1, "new_end": round(d - 0.1, 3),
                  "text": "src", "translation": "dub", "translation_en": "EN", "flags": []}]
        summary = {"lines": 1, "pushed": 0, "stretched": 0, "needs_review": 0, "shots_retimed": 0}
        tl = {"lines": lines, "summary": summary, "total_orig": d, "total_new": d, "shots": []}
        save_json(wd / "08_timeline.json", tl)
        save_json(out / "timing_report.json", {"summary": summary, "subtitles": {"mode": "burn"}})
        (out / "dub.srt").write_text("1\n00:00:00,100 --> 00:00:00,900\ndub\n", encoding="utf-8")
        return out / "final.mp4"


class PartialStubPipeline(StubPipeline):
    """Like the real Pipeline: a partial run (only / from / to stage) runs just those stages - no final.mp4."""

    def run(self, only=None, from_stage=None, to_stage=None):
        if only or from_stage or to_stage:
            wd = Path(self.cfg.get("workdir"))
            wd.mkdir(parents=True, exist_ok=True)
            save_json(wd / "06_translate.json", [])
            return wd / "09_render" / "final.mp4"
        return super().run(only, from_stage, to_stage)


class TestUniversalDubber(unittest.TestCase):
    CHUNK = {"enabled": True, "target_seconds": 1.0, "min_seconds": 0.4, "max_seconds": 1.4,
             "hard_max_seconds": 2.0, "sentence_pause_seconds": 0.2, "min_tail_seconds": 0.3,
             "silence_seconds": 0.15, "silence_db": -35.0}

    def _run(self, td: Path, src: Path, cfg_extra: dict | None = None, force: bool = False,
             only: str | None = None, pipe_cls=None):
        StubPipeline.instances = []
        cfg = Config({"workdir": str(td / "work"), "chunk": dict(self.CHUNK), **(cfg_extra or {})})
        logs: list[str] = []
        with mock.patch.object(universal, "Pipeline", pipe_cls or StubPipeline):
            out = universal.UniversalDubber(cfg, str(src), force=force, log=logs.append).run(only=only)
        return out, logs

    def test_long_video_is_chunked_dubbed_and_stitched(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            out, logs = self._run(td, src, {"subtitles": {"language": "target"}})
            work = td / "work"
            manifest = load_json(work / "chunks.json")
            self.assertEqual(len(manifest["chunks"]), 3)                    # 1.4 + 1.4 + 0.6 (no pauses -> hard cuts at max)
            self.assertEqual(len(StubPipeline.instances), 3)
            for i, inst in enumerate(StubPipeline.instances):
                self.assertEqual(Path(inst.cfg.get("workdir")), work / "chunks" / f"chunk_{i:04d}")
                self.assertTrue(Path(inst.input).exists())
                self.assertIsNotNone(inst.speaker_bank)
            final = work / "09_render" / "final.mp4"
            self.assertTrue(final.exists())
            self.assertEqual(out["chunks"], 3)
            self.assertEqual(out["final"], str(final))
            po = probe(final)
            self.assertAlmostEqual(po["duration"], 3.4, delta=0.35)         # stitched = whole video again
            self.assertTrue(po["has_audio"] and po["has_video"])
            # merged SRT: one entry per piece, shifted by the cumulative output duration
            srt = (work / "09_render" / "dub.srt").read_text(encoding="utf-8")
            offset = 0.0
            for rec in manifest["chunks"]:
                self.assertIn(fmt_ts(offset + 0.1), srt)
                self.assertIn(fmt_ts(offset + rec["out_duration"] - 0.1), srt)
                offset += rec["out_duration"]
            self.assertEqual(srt.count("dub"), 3)
            rep = load_json(work / "09_render" / "timing_report.json")
            self.assertTrue(rep["chunked"])
            self.assertEqual(rep["summary"]["lines"], 3)
            self.assertEqual(len(rep["pieces"]), 3)
            self.assertEqual(rep["subtitles"]["mode"], "burn")
            self.assertAlmostEqual(rep["total_new"], offset, delta=0.05)
            self.assertTrue(any("[plan]" in m and "3 piece(s)" in m for m in logs))
            self.assertTrue(any(m.startswith("[stitch]") for m in logs))

    def test_stitched_report_aggregates_the_piece_qa(self):
        # Long (chunked) videos: the stitched timing_report.json had no qa block -> the UI showed no
        # "Dubbed speech" line and no QA warnings for any video longer than chunk.max_seconds.
        class QaStub(StubPipeline):
            def run(self, only=None, from_stage=None, to_stage=None):
                out = super().run(only, from_stage, to_stage)
                wd = Path(self.cfg.get("workdir"))
                rep = load_json(wd / "09_render" / "timing_report.json")
                bad = int(self.cfg.get("_chunk_index", 0)) == 2
                rep["qa"] = {
                    "ok": not bad, "lines": 1, "dubbed_lines": 0 if bad else 1, "silent_lines": 1 if bad else 0,
                    "translate_failed": 0, "same_as_source": 0, "tts_failed": 1 if bad else 0, "no_audio": 0,
                    "dubbed_seconds": 0.0 if bad else 1.0, "bed": "separated", "bed_requested": "separated",
                    "warnings": ["1 line(s) failed in TTS"] if bad else [],
                }
                save_json(wd / "09_render" / "timing_report.json", rep)
                return out

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            self._run(td, src, pipe_cls=QaStub)
            rep = load_json(td / "work" / "09_render" / "timing_report.json")
        qa = rep["qa"]
        self.assertEqual(qa["lines"], 3)
        self.assertEqual(qa["dubbed_lines"], 2)
        self.assertEqual(qa["silent_lines"], 1)
        self.assertEqual(qa["tts_failed"], 1)
        self.assertEqual(qa["bed"], "separated")
        self.assertFalse(qa["ok"])
        self.assertTrue(any(w.startswith("piece 3: ") and "TTS" in w for w in qa["warnings"]))

    def test_resume_skips_finished_pieces_and_force_redoes_them(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            self._run(td, src)
            out2, logs2 = self._run(td, src)                                 # second run: everything cached
            self.assertEqual(len(StubPipeline.instances), 0)
            self.assertEqual(out2["chunks"], 3)
            self.assertTrue(any("cached" in m for m in logs2))
            self.assertTrue((td / "work" / "09_render" / "final.mp4").exists())
            self._run(td, src, force=True)                                   # --force: all pieces redone
            self.assertEqual(len(StubPipeline.instances), 3)

    def test_partial_resume_after_a_crash(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            self._run(td, src)
            work = td / "work"
            manifest = load_json(work / "chunks.json")
            manifest["chunks"][2]["status"] = "pending"                      # pretend piece 3 never finished
            save_json(work / "chunks.json", manifest)
            out, logs = self._run(td, src)
            self.assertEqual(len(StubPipeline.instances), 1)                 # only piece 3 is re-run
            self.assertEqual(Path(StubPipeline.instances[0].cfg.get("workdir")), work / "chunks" / "chunk_0002")
            self.assertEqual(out["chunks"], 3)
            self.assertTrue(any("cached" in m for m in logs))

    def test_english_subtitles_and_none_subtitles(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            self._run(td, src, {"subtitles": {"language": "english"}})
            srt = (td / "work" / "09_render" / "dub.srt").read_text(encoding="utf-8")
            self.assertEqual(srt.count("EN"), 3)
            self.assertNotIn("dub", srt)
            self._run(td, src, {"subtitles": {"language": "none"}, "chunk": dict(self.CHUNK, enabled=True)})
            srt = (td / "work" / "09_render" / "dub.srt").read_text(encoding="utf-8")
            self.assertEqual(srt.count("dub"), 3)                            # default SRT = dub language
            rep = load_json(td / "work" / "09_render" / "timing_report.json")
            self.assertEqual(rep["subtitles"]["mode"], "off")

    def test_short_video_stays_single_pass(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "short.mp4", 1.2)
            out, logs = self._run(td, src)
            self.assertEqual(len(StubPipeline.instances), 1)
            self.assertEqual(Path(StubPipeline.instances[0].cfg.get("workdir")), td / "work")   # not under chunks/
            self.assertIsNone(StubPipeline.instances[0].speaker_bank)
            self.assertEqual(out["chunks"], 1)
            self.assertTrue(any("single pass" in m for m in logs))
            self.assertTrue((td / "work" / "09_render" / "final.mp4").exists())

    def test_pauses_are_used_as_cut_points(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            wav = _tone_silence_wav(td / "a.wav", [(0.8, 440), (0.6, None), (0.8, 440), (0.6, None), (0.6, 440)])
            src = _video(td / "long.mp4", 3.4, audio_wav=wav)
            _out, logs = self._run(td, src)
            manifest = load_json(td / "work" / "chunks.json")
            cuts = [c["end"] for c in manifest["chunks"][:-1]]
            self.assertEqual(len(cuts), 2, manifest)
            self.assertAlmostEqual(cuts[0], 1.1, delta=0.2)                  # middle of the first sentence pause
            self.assertAlmostEqual(cuts[1], 2.5, delta=0.2)                  # middle of the second sentence pause

    def test_partial_stage_run_on_a_chunked_job_skips_stitch(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            out, logs = self._run(td, src, only="translate", pipe_cls=PartialStubPipeline)
            self.assertEqual(out["chunks"], 3)
            self.assertFalse((td / "work" / "09_render" / "final.mp4").exists())   # no render -> no stitch, no crash
            self.assertTrue(any("[stitch] skipped" in m for m in logs))
            self.assertEqual(len(StubPipeline.instances), 3)
            # the next full run still dubs every piece (no final existed -> nothing was wrongly cached)
            out2, _ = self._run(td, src, pipe_cls=PartialStubPipeline)
            self.assertEqual(len(StubPipeline.instances), 3)
            self.assertTrue((td / "work" / "09_render" / "final.mp4").exists())
            self.assertEqual(out2["chunks"], 3)

    def test_force_or_new_input_recuts_pieces_and_refreshes_source_wav(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _video(td / "long.mp4", 3.4)
            self._run(td, src)
            cut = td / "work" / "chunks" / "src" / "chunk_0000.mp4"
            wav = td / "work" / "source_16k.wav"
            m_cut, m_wav = cut.stat().st_mtime, wav.stat().st_mtime
            time.sleep(0.05)
            self._run(td, src, force=True)
            self.assertGreater(cut.stat().st_mtime, m_cut)                  # --force re-cuts, never reuses old pieces
            self.assertGreater(wav.stat().st_mtime, m_wav)                  # and re-reads the audio for silence detection
            src2 = _video(td / "other.mp4", 3.4)                            # different input, same duration
            m_cut2 = cut.stat().st_mtime
            time.sleep(0.05)
            self._run(td, src2)
            self.assertGreater(cut.stat().st_mtime, m_cut2)

    def test_video_without_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            silent = td / "silent.mp4"
            run([bin_path("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i",
                 "testsrc=size=160x120:rate=25:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent)])
            cfg = Config({"workdir": str(td / "work")})
            with mock.patch.object(universal, "Pipeline", StubPipeline):
                with self.assertRaises(ValueError) as cm:
                    universal.UniversalDubber(cfg, str(silent), log=lambda m: None).run()
            self.assertIn("no audio", str(cm.exception))


class TestCliUniversalFlags(unittest.TestCase):
    def test_no_chunk_flag_disables_splitting(self):
        args = cli.build_parser().parse_args(["run", "-i", "x.mp4", "--no-chunk"])
        self.assertTrue(args.no_chunk)
        cfg = Config()
        cli._apply_run_overrides(cfg, args)
        self.assertFalse(cfg.get("chunk.enabled"))
        args2 = cli.build_parser().parse_args(["run", "-i", "x.mp4"])
        self.assertFalse(args2.no_chunk)
        cfg2 = Config()
        cli._apply_run_overrides(cfg2, args2)
        self.assertTrue(cfg2.get("chunk.enabled"))

    def test_run_uses_universal_dubber(self):
        seen: dict = {}

        class FakeDub:
            def __init__(self, cfg, input_path, force=False):
                seen["input"] = input_path

            def run(self, only=None, from_stage=None, to_stage=None):
                return {"final": "X:/out/final.mp4", "srt": "X:/out/dub.srt", "report": {}, "chunks": 2}

        with mock.patch.object(cli, "UniversalDubber", FakeDub), \
             mock.patch.object(cli, "_before_job", lambda *a, **k: None), \
             mock.patch.object(cli, "hardware") as hw, \
             mock.patch.object(cli.update, "job_lock") as lock:
            lock.return_value.__enter__ = lambda *a: None
            lock.return_value.__exit__ = lambda *a: None
            rc = cli.main(["run", "-i", "x.mp4", "--target", "bn", "--no-chunk"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen["input"], "x.mp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
