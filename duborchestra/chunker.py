"""Automatic chunk planning: split long videos into 5-6 minute pieces, each cut AFTER a sentence.

A cut is only ever placed inside a pause (silence). Inside the [chunk.min_seconds, chunk.max_seconds]
window the LONGEST pause wins - a long pause is what follows a finished sentence, while a short breath
in the middle of a sentence is passed over when a real pause exists (ties: closest to chunk.target_seconds).
If the window has no sentence-length pause (>= chunk.sentence_pause_seconds) the planner keeps looking
for one up to chunk.hard_max_seconds before falling back to the longest pause in the window, and only
hard-cuts at max_seconds when the audio has no pause at all. A leftover tail shorter than
chunk.min_tail_seconds is absorbed into the last piece instead of becoming a stub piece.
Short videos (duration <= chunk.max_seconds) stay a single pass.
`cut_chunk` writes each piece as a normal mp4 that the 9-stage pipeline dubs on its own.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .utils.ffmpeg import bin_path


def detect_silences(wav: str | Path, noise_db: float = -35.0, min_seconds: float = 0.35,
                    duration: float | None = None) -> list[tuple[float, float]]:
    """Return [(start, end)] pauses of at least `min_seconds` seconds (ffmpeg silencedetect)."""
    cmd = [
        bin_path("ffmpeg"), "-hide_banner", "-nostats", "-i", str(wav),
        "-af", f"silencedetect=noise={float(noise_db)}dB:d={float(min_seconds)}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out: list[tuple[float, float]] = []
    start: float | None = None
    for m in re.finditer(r"silence_(start|end):\s*(-?[\d.]+)", res.stderr or ""):
        val = max(0.0, float(m.group(2)))
        if m.group(1) == "start":
            start = val
        elif start is not None:
            if val > start:
                out.append((start, val))
            start = None
    if start is not None and duration:          # silence runs to the end of the file
        out.append((start, float(duration)))
    return out


def _pick_pause(silences: list[tuple[float, float]], lo: float, hi: float, target: float,
                min_len: float = 0.0) -> float | None:
    """Midpoint of the longest pause with its midpoint inside [lo, hi] (equal length -> closest to target)."""
    best = None
    for s, e in silences:
        s, e = float(s), float(e)
        mid, length = (s + e) / 2.0, e - s
        if mid < lo or mid > hi or length < min_len:
            continue
        key = (-round(length, 1), abs(mid - target))       # longest first; ties -> closest to the preferred time
        if best is None or key < best[0]:
            best = (key, mid)
    return None if best is None else best[1]


def plan_chunks(duration: float, silences: list[tuple[float, float]], cfg) -> list[dict]:
    """Split [0, duration] into pieces cut after a sentence (inside a pause) within [min_seconds, max_seconds].

    Returns [{index, start, end, duration}], contiguous and covering the whole video.
    """
    duration = round(float(duration), 3)
    enabled = bool(cfg.get("chunk.enabled", True))
    min_s = max(0.0, float(cfg.get("chunk.min_seconds", 300)))
    max_s = max(0.1, float(cfg.get("chunk.max_seconds", 360)))
    hard_max = max(max_s, float(cfg.get("chunk.hard_max_seconds", 480)))
    sent = max(0.0, float(cfg.get("chunk.sentence_pause_seconds", 0.6)))
    min_tail = max(0.0, float(cfg.get("chunk.min_tail_seconds", 45)))
    target = min(max(float(cfg.get("chunk.target_seconds", 330)), min_s), max_s)

    def single() -> list[dict]:
        return [{"index": 0, "start": 0.0, "end": duration, "duration": duration}]

    if not enabled or min_s > max_s or duration <= max_s:
        return single()

    cuts: list[float] = [0.0]
    while duration - cuts[-1] > max_s:
        pos = cuts[-1]
        lo, hi = pos + min_s, pos + max_s
        if duration - hi < min_tail:
            break                                           # leftover would be a stub -> keep it in the last piece
        aim = pos + target
        cut = _pick_pause(silences, lo, hi, aim, min_len=sent)              # sentence pause inside the 5-6 min window
        if cut is None and pos + hard_max > hi:
            cut = _pick_pause(silences, hi, min(duration - min_tail, pos + hard_max), aim, min_len=sent)
        if cut is None:
            cut = _pick_pause(silences, lo, hi, aim)                        # only short pauses -> longest one
        if cut is None:
            cut = hi                                                        # no pause at all -> hard cut at max
        cut = round(cut, 3)
        if cut - pos < 0.05:
            cut = round(hi, 3)
        cuts.append(cut)
    cuts.append(duration)

    chunks = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        chunks.append({"index": i, "start": round(a, 3), "end": round(b, 3), "duration": round(b - a, 3)})
    return chunks


def cut_chunk(src: str | Path, start: float, end: float, dst: str | Path, crf: int = 14) -> Path:
    """Cut [start, end] out of src into a standalone mp4 (frame-accurate re-encode, same fps/resolution)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.05, float(end) - float(start))
    cmd = [
        bin_path("ffmpeg"), "-y", "-v", "error", "-ss", f"{float(start):.3f}", "-i", str(src), "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-q:a", "2", "-ar", "48000", "-movflags", "+faststart", str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst
