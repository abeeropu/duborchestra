"""ASS (Advanced SubStation Alpha) subtitles: full control over font, colour, outline, shadow.

Netflix-style burn-in = bold white text, black outline, soft drop shadow, bottom centre.
`write_ass` produces a .ass file that ffmpeg's libass filter renders pixel-accurately.
"""

from __future__ import annotations

from pathlib import Path


def ass_color(hex_color: str, alpha: int = 0) -> str:
    """'#RRGGBB' -> '&HAABBGGRR' (ASS stores colours as BGR, alpha 00 = opaque, FF = transparent)."""
    s = str(hex_color or "#FFFFFF").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        s = "FFFFFF"
    r, g, b = s[0:2], s[2:4], s[4:6]
    a = max(0, min(255, int(alpha)))
    return f"&H{a:02X}{b}{g}{r}".upper()


def fmt_ass_ts(t: float) -> str:
    """Seconds -> 'H:MM:SS.cc' (ASS timestamps use centiseconds)."""
    cs = int(round(max(0.0, float(t)) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_escape(text: str) -> str:
    """Newlines -> \\N, braces neutralised (libass would read them as override tags)."""
    t = str(text or "").replace("\r", "").replace("\n", "\\N")
    return t.replace("{", "(").replace("}", ")").strip()


def subtitle_lines(lines: list[dict], language: str) -> list[dict]:
    """Pick subtitle text for `language`: 'target' = translation (dub language), 'source' = original
    text, 'english' = the English translation (lines[i]['translation_en'])."""
    lang = str(language or "none").strip().lower()
    if lang in ("none", "off", ""):
        return []
    out = []
    for ln in lines:
        if lang == "source":
            text = str(ln.get("text") or "").strip()
        elif lang == "english":
            text = str(ln.get("translation_en") or "").strip()
        else:
            text = str(ln.get("translation") or ln.get("text") or "").strip()
        if not text:
            continue
        start = float(ln.get("new_start", ln.get("start", 0.0)))
        end = float(ln.get("new_end", ln.get("end", 0.0)))
        if end <= start:
            continue
        out.append({"start": start, "end": end, "text": text})
    return out


def write_ass(
    lines: list[dict],
    out_path: str | Path,
    *,
    width: int = 1920,
    height: int = 1080,
    font: str = "Noto Sans",
    font_size: float = 56.0,
    primary_color: str = "#FFFFFF",
    outline_color: str = "#000000",
    outline: float = 3.0,
    shadow: float = 2.0,
    bold: bool = True,
    margin_v: int = 48,
) -> Path:
    """Write a one-style ASS file (bottom-centre, outline + drop shadow)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    style = ",".join([
        "Default", str(font).replace(",", " "), f"{float(font_size):.0f}",
        ass_color(primary_color), ass_color(primary_color), ass_color(outline_color),
        ass_color("#000000", alpha=0x80),          # soft semi-transparent shadow
        "-1" if bold else "0", "0", "0", "0",       # bold, italic, underline, strikeout
        "100", "100", "0", "0",                     # scale x/y, spacing, angle
        "1", f"{float(outline):.1f}", f"{float(shadow):.1f}", "2",   # border style, outline, shadow, bottom-centre
        "40", "40", str(int(margin_v)), "1",        # margin L, R, V, encoding
    ])
    rows = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {int(width)}",
        f"PlayResY: {int(height)}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: {style}",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for ln in lines:
        rows.append(
            f"Dialogue: 0,{fmt_ass_ts(ln['start'])},{fmt_ass_ts(ln['end'])},Default,,0,0,0,,{ass_escape(ln['text'])}"
        )
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out_path
