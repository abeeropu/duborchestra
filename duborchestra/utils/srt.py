"""SRT subtitle writer (works on the retimed dub timeline)."""

from __future__ import annotations

from pathlib import Path


def fmt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(lines: list[dict], path: str | Path, text_key: str = "translation") -> None:
    """lines: [{new_start, new_end, translation, speaker}] -> .srt file."""
    out = []
    for i, ln in enumerate(sorted(lines, key=lambda x: x["new_start"]), start=1):
        text = (ln.get(text_key) or ln.get("text") or "").strip()
        if not text:
            continue
        out.append(str(i))
        out.append(f"{fmt_ts(ln['new_start'])} --> {fmt_ts(ln['new_end'])}")
        out.append(text)
        out.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out), encoding="utf-8")
