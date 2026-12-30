"""ASS (Advanced SubStation Alpha) subtitles: full control over font, colour, outline, shadow.

Netflix-style burn-in = bold white text, black outline, soft drop shadow.
Placement is configurable (`subtitles.position`): the default is the **3/4 line** - the text
block's bottom edge sits three-quarters of the way down the frame, so on vertical reels it
clears the TikTok / Reels / Shorts bottom UI instead of hiding under it. `bottom` restores the
classic bottom-centre spot, `middle` and `top` are also available, or any fraction of the height
(e.g. `0.72`).
`write_ass` produces a .ass file that ffmpeg's libass filter renders pixel-accurately.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

# Default placement: text block bottom edge at 75% of the frame height (three-quarters down from top).
THREE_QUARTER = 0.75

# Official-looking clean sans first (Arial), then the usual metric-compatible stand-ins a Linux box has.
FONT_FALLBACKS = ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "Noto Sans")


@lru_cache(maxsize=1)
def installed_font_families() -> frozenset[str]:
    """Lower-cased font families fontconfig knows (`fc-list : family`); empty when fc-list is unavailable."""
    try:
        r = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=15)
    except Exception:  # noqa: BLE001 - no fontconfig (vanilla Windows / minimal container): trust the name
        return frozenset()
    if getattr(r, "returncode", 1) != 0:
        return frozenset()
    fams = set()
    for line in (r.stdout or "").splitlines():
        for fam in line.split(","):
            fam = fam.strip()
            if fam:
                fams.add(fam.lower())
    return frozenset(fams)


def resolve_font(font: str) -> str:
    """`font` when this machine has it, else the closest installed sans (Arial -> Liberation Sans on Linux).

    libass picks fonts through fontconfig: asking for Arial on a box that lacks it silently falls back to
    whatever fontconfig calls "sans" (often wide DejaVu). Choosing the first installed fallback keeps
    burned-in subtitles looking like Arial on Colab / Kaggle as well as on a PC.
    """
    name = str(font or "").strip() or "Arial"
    fams = installed_font_families()
    if not fams or name.lower() in fams:
        return name
    for alt in FONT_FALLBACKS:
        if alt.lower() in fams:
            return alt
    return name

# `subtitles.position` names -> canonical placement
SUBTITLE_POSITION_ALIASES = {
    "three_quarter": "three_quarter", "three-quarter": "three_quarter", "threequarter": "three_quarter",
    "3/4": "three_quarter", "3-4": "three_quarter", "lower": "three_quarter", "reel": "three_quarter",
    "bottom": "bottom",
    "middle": "middle", "center": "middle", "centre": "middle",
    "top": "top",
}


def subtitle_placement(
    position="three_quarter",
    *,
    width: int = 1920,
    height: int = 1080,
    margin_v: float = 48.0,
    scale: float = 1.0,
) -> tuple[int, int]:
    """Map `subtitles.position` to ASS (alignment, MarginV) for a width x height frame.

    - ``three_quarter`` (default): bottom-centre (alignment 2); the text block's bottom edge sits on
      the 3/4 line of the frame (75% down from the top). The margin is a share of the real frame
      height, so vertical 1080x1920 reels get 480 px from the bottom and 1920x1080 gets 270 px.
    - ``bottom``: classic bottom-centre, `margin_v` px above the bottom edge (scaled by `scale`).
    - ``middle``: centred vertically (alignment 5).
    - ``top``: top-centre (alignment 8), `margin_v` px below the top edge (scaled by `scale`).
    - a number (``0.72``, ``"0.72"``, ``"72%"``): fraction of the frame height from the top
      (0 = top, 1 = bottom) for the text block's bottom edge.
    Unknown values fall back to ``three_quarter`` so a typo never breaks a render.
    """
    h = max(1, int(height or 1080))
    m = max(0, int(round(float(margin_v or 0) * float(scale or 1.0))))
    raw = str(position if position is not None else "three_quarter").strip().lower()
    name = SUBTITLE_POSITION_ALIASES.get(raw)
    if name is None:
        frac = None
        try:
            frac = float(raw[:-1]) / 100.0 if raw.endswith("%") else float(raw)
        except (TypeError, ValueError):
            frac = None
        if frac is not None:
            if frac > 1.0:                      # "75" without the % sign -> percent
                frac /= 100.0
            if frac <= 0.02:
                name = "top"
            elif frac >= 0.98:
                name = "bottom"
            else:
                return 2, max(0, int(round(h * (1.0 - frac))))
        else:
            name = "three_quarter"
    if name == "bottom":
        return 2, m
    if name == "top":
        return 8, m
    if name == "middle":
        return 5, 0
    return 2, max(0, int(round(h * (1.0 - THREE_QUARTER))))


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
    font: str = "Arial",
    font_size: float = 56.0,
    primary_color: str = "#FFFFFF",
    outline_color: str = "#000000",
    outline: float = 3.0,
    shadow: float = 2.0,
    bold: bool = True,
    margin_v: int = 48,
    alignment: int = 2,
) -> Path:
    """Write a one-style ASS file (outline + drop shadow). `alignment` is the ASS numpad code:
    2 = bottom-centre (default), 5 = middle-centre, 8 = top-centre; see `subtitle_placement`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    style = ",".join([
        "Default", str(font).replace(",", " "), f"{float(font_size):.0f}",
        ass_color(primary_color), ass_color(primary_color), ass_color(outline_color),
        ass_color("#000000", alpha=0x80),          # soft semi-transparent shadow
        "-1" if bold else "0", "0", "0", "0",       # bold, italic, underline, strikeout
        "100", "100", "0", "0",                     # scale x/y, spacing, angle
        "1", f"{float(outline):.1f}", f"{float(shadow):.1f}", str(int(alignment)),  # border style, outline, shadow, alignment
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
