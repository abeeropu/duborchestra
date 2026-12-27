"""Stage 4: segments — attach a speaker to every ASR line and merge tiny neighbours."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..utils import save_json


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def dominant_speaker(start: float, end: float, turns: list[dict]) -> str:
    """Speaker with the most overlap in [start, end]; nearest turn if no overlap."""
    per = defaultdict(float)
    for t in turns:
        per[t["speaker"]] += overlap(start, end, t["start"], t["end"])
    if per and max(per.values()) > 0:
        return max(per.items(), key=lambda kv: kv[1])[0]
    if not turns:
        return "SPEAKER_00"
    mid = (start + end) / 2.0
    nearest = min(turns, key=lambda t: min(abs(mid - t["start"]), abs(mid - t["end"])))
    return nearest["speaker"]


def build_lines(asr_segments: list[dict], turns: list[dict], cfg) -> list[dict]:
    min_len = float(cfg.get("segments.min_line_seconds", 0.5))
    max_len = float(cfg.get("segments.max_line_seconds", 14.0))
    merge_gap = float(cfg.get("segments.merge_gap", 0.25))

    lines: list[dict] = []
    for seg in asr_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start, end = float(seg["start"]), float(seg["end"])
        if (end - start) < min_len:
            continue  # drop backchannels / noise blips
        lines.append({
            "id": len(lines), "speaker": dominant_speaker(start, end, turns),
            "start": round(start, 3), "end": round(end, 3), "text": text,
            "translation": "", "audio_path": "", "audio_dur": 0.0, "flags": [],
        })

    # merge consecutive lines of the same speaker when the gap is tiny
    merged: list[dict] = []
    for ln in lines:
        if (
            merged
            and merged[-1]["speaker"] == ln["speaker"]
            and (ln["start"] - merged[-1]["end"]) <= merge_gap
            and (ln["end"] - merged[-1]["start"]) <= max_len
        ):
            merged[-1]["end"] = ln["end"]
            merged[-1]["text"] = (merged[-1]["text"] + " " + ln["text"]).strip()
        else:
            merged.append(dict(ln))
    for i, ln in enumerate(merged):
        ln["id"] = i
    return merged


def run_segments(asr_data: dict, diar_data: dict, cfg, out_path: str | Path) -> list[dict]:
    lines = build_lines(asr_data.get("segments", []), diar_data.get("turns", []), cfg)
    save_json(out_path, lines)
    return lines
