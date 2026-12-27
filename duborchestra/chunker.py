"""Automatic chunk planning: split long videos into ~target-second pieces cut inside quiet pauses.

Short videos (duration <= chunk.max_seconds) stay a single pass. Long ones are cut at the quietest
nearby pause so no sentence is split mid-word; if no pause is found the cut falls back to the exact
target time. No piece ever exceeds chunk.max_seconds; the leftover tail stays as the last piece.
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


def plan_chunks(duration: float, silences: list[tuple[float, float]], cfg) -> list[dict]:
    """Split [0, duration] into pieces of ~chunk.target_seconds, cutting inside a pause when possible.

    Returns [{index, start, end, duration}], contiguous and covering the whole video.
    """
    duration = round(float(duration), 3)
    enabled = bool(cfg.get("chunk.enabled", True))
    target = max(0.1, float(cfg.get("chunk.target_seconds", 300)))
    min_s = max(0.0, float(cfg.get("chunk.min_seconds", 120)))
    max_s = max(0.1, float(cfg.get("chunk.max_seconds", 600)))
    search = max(0.0, float(cfg.get("chunk.search_seconds", 90)))
    target = max(0.1, min(target, max_s))
    if min_s > max_s:
        min_s = 0.0

    def single() -> list[dict]:
        return [{"index": 0, "start": 0.0, "end": duration, "duration": duration}]

    if not enabled or duration <= max_s:
        return single()

    cuts: list[float] = [0.0]
    while duration - cuts[-1] > max_s:
        pos = cuts[-1]
        aim = pos + target
        lo, hi = aim - search, aim + search
        cands = []
        for s, e in silences:
            mid = (float(s) + float(e)) / 2.0
            if float(s) >= pos + min_s and lo <= mid <= hi and mid < duration:
                cands.append((mid, float(e) - float(s)))
        if cands:
            cut = min(cands, key=lambda t: (abs(t[0] - aim), -t[1]))[0]       # closest to aim, longer pause wins ties
        else:
            cut = min(aim, duration)                                          # hard cut fallback
        cut = round(cut, 3)
        if cut - pos < 0.05:
            cut = round(min(aim, duration), 3)
        cuts.append(cut)
    # the loop only cuts while more than max_seconds remain, so no piece ever exceeds max_seconds;
    # a short leftover tail simply stays as the last piece (min_seconds only constrains where cuts go)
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
