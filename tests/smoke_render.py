"""End-to-end render smoke test with synthetic media (needs ffmpeg + numpy, no ML models).

Builds an 8 s two-shot test video, two fake "dub lines" (one fits, one overflows),
runs the timing solver + renderer and checks the output duration and artifacts.

Run:  python tests/smoke_render.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra.config import Config  # noqa: E402
from duborchestra.stages.align import solve_timeline  # noqa: E402
from duborchestra.stages.render import run_render  # noqa: E402
from duborchestra.utils import bin_path, probe, run, write_wav  # noqa: E402

TIMING = {"min_gap": 0.12, "max_audio_stretch": 0.05, "max_video_speed": 1.12, "min_video_speed": 0.90}


def tone(freq: float, seconds: float, sr: int = 48000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.35 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_input(path: Path) -> None:
    cmd = [
        bin_path("ffmpeg"), "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25:duration=4",
        "-f", "lavfi", "-i", "smptebars=size=320x180:rate=25:duration=4",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=8",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ]
    run(cmd)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "input.mp4"
        make_input(src)
        meta = probe(src)
        print("input:", meta)
        assert meta["has_video"] and meta["has_audio"]
        assert abs(meta["duration"] - 8.0) < 0.3

        tts_dir = tmp / "tts"
        tts_dir.mkdir()
        a0 = tts_dir / "line_0000.wav"
        a1 = tts_dir / "line_0001.wav"
        write_wav(tone(440, 1.5), 48000, a0)   # fits its slot
        write_wav(tone(660, 3.6), 48000, a1)   # overflows -> +5% stretch + ripple

        lines = [
            {"id": 0, "speaker": "S0", "start": 0.4, "end": 1.6, "text": "src-a", "translation": "dub-a",
             "audio_path": str(a0), "audio_dur": 1.5, "flags": []},
            {"id": 1, "speaker": "S1", "start": 4.5, "end": 5.8, "text": "src-b", "translation": "dub-b",
             "audio_path": str(a1), "audio_dur": 3.6, "flags": []},
        ]
        shots = [{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}]
        tl = solve_timeline(lines, shots, TIMING)
        print("timeline summary:", tl["summary"])
        print("total_orig:", tl["total_orig"], "total_new:", tl["total_new"])
        for s in tl["shots"]:
            print("  shot:", s)

        cfg = Config({"workdir": str(tmp / "work"), "render": {"bed": "original", "bed_volume": 0.2}})
        out = run_render(src, meta, tl, cfg, tmp / "work" / "09_render", tmp / "work")
        final = Path(out["final"])
        assert final.exists() and final.stat().st_size > 1000, "final.mp4 missing"
        assert Path(out["srt"]).exists()
        assert (tmp / "work" / "09_render" / "timing_report.json").exists()

        finfo = probe(final)
        print("final:", finfo)
        # video duration must follow the new (audio-driven) timeline, within a frame or two
        drift = abs(finfo["duration"] - tl["total_new"])
        print(f"duration drift: {drift:.3f}s")
        assert drift < 0.25, f"final duration {finfo['duration']} vs timeline {tl['total_new']}"
        assert finfo["has_audio"] and finfo["has_video"]

        # second pass: subtitles burned in (target language, Netflix style) + background removed
        cfg2 = Config({"workdir": str(tmp / "work2"), "render": {"bed": "none"},
                       "subtitles": {"language": "target", "font_size": 40}})
        out2 = run_render(src, meta, tl, cfg2, tmp / "work2" / "09_render", tmp / "work2")
        final2 = Path(out2["final"])
        assert final2.exists() and final2.stat().st_size > 1000, "subbed final.mp4 missing"
        assert (tmp / "work2" / "09_render" / "dub.ass").exists(), "dub.ass missing"
        assert out2["report"]["subtitles"]["burned"] is True
        assert out2["report"]["subtitles"]["lines"] == 2
        finfo2 = probe(final2)
        assert abs(finfo2["duration"] - tl["total_new"]) < 0.25, f"subbed duration {finfo2['duration']}"
        assert finfo2["has_audio"] and finfo2["has_video"]
        print("subtitles burn OK:", out2["report"]["subtitles"], "| duration:", finfo2["duration"])

        # third pass: "SRT file" mode (subtitles NOT burned in) in the original language
        cfg3 = Config({"workdir": str(tmp / "work3"), "render": {"bed": "none"},
                       "subtitles": {"language": "source", "burn": False}})
        out3 = run_render(src, meta, tl, cfg3, tmp / "work3" / "09_render", tmp / "work3")
        final3 = Path(out3["final"])
        assert final3.exists() and final3.stat().st_size > 1000
        assert out3["report"]["subtitles"] == {"language": "source", "burned": False, "mode": "file", "lines": 2}
        assert not (tmp / "work3" / "09_render" / "dub.ass").exists(), "SRT-file mode must not build/burn ASS"
        srt3 = Path(out3["srt"]).read_text(encoding="utf-8")
        assert "src-a" in srt3 and "src-b" in srt3 and "dub-a" not in srt3, srt3
        finfo3 = probe(final3)
        assert abs(finfo3["duration"] - tl["total_new"]) < 0.25, f"srt-mode duration {finfo3['duration']}"
        print("subtitles SRT-file OK:", out3["report"]["subtitles"], "| duration:", finfo3["duration"])
        print("SMOKE TEST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
