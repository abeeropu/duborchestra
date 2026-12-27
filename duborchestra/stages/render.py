"""Stage 8: render — retime each shot, place the dub lines, mix the bed, mux, write SRT."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import (
    burn_subtitles,
    concat_videos,
    decode_audio,
    fmt_ts,
    mux,
    probe,
    run,
    bin_path,
    subtitle_lines,
    write_ass,
    write_wav,
    save_json,
)
from ..utils.srt import write_srt


# ------------------------------------------------------------------------ video
def retime_video(input_path: str | Path, shots: list[dict], meta: dict, cfg, out_dir: Path, workdir: Path) -> Path:
    """Cut each shot, apply setpts=PTS/speed, concat. Video only (no audio)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = cfg.get("render.fps") or meta.get("fps") or 25
    crf = int(cfg.get("render.crf", 18))
    preset = str(cfg.get("render.preset", "fast"))
    parts: list[Path] = []

    for k, s in enumerate(shots):
        orig_dur = float(s["orig_end"]) - float(s["orig_start"])
        rate = float(s["speed"]) or 1.0
        out = out_dir / f"shot_{k:03d}.mp4"
        vf = f"setpts=(PTS-STARTPTS)/{rate:.6f},fps={fps}"
        cmd = [
            bin_path("ffmpeg"), "-y", "-ss", f"{float(s['orig_start']):.3f}", "-i", str(input_path),
            "-t", f"{orig_dur:.3f}", "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", str(out),
        ]
        run(cmd)
        parts.append(out)

    video = out_dir / "video_retimed.mp4"
    concat_videos(parts, video, workdir)
    return video


# ------------------------------------------------------------------------ audio
def _demucs_bed(input_path: str | Path, workdir: Path) -> Path | None:
    """Separate music/background (no_vocals) with Demucs; None on failure."""
    try:
        from demucs.api import Separator, save_audio

        sep = Separator(model="htdemucs")
        _origin, separated = sep.separate_audio_file(str(input_path))
        out = workdir / "bed_demucs.wav"
        save_audio(separated["no_vocals"], str(out), samplerate=sep.samplerate)
        return out
    except Exception as exc:  # noqa: BLE001 - optional dependency
        print(f"[render] demucs unavailable ({exc}); falling back to the original track as bed")
        return None


def build_audio(
    input_path: str | Path,
    meta: dict,
    lines: list[dict],
    total_new: float,
    cfg,
    out_dir: Path,
    workdir: Path,
) -> Path:
    """Assemble the dub track on the new timeline: lines + (optional) music bed."""
    sr = int(cfg.get("render.audio_sr", 48000))
    total_samples = int(round(total_new * sr))
    buf = np.zeros(total_samples + sr, dtype=np.float32)

    for ln in lines:
        ap = ln.get("audio_path")
        if not ap:
            continue
        speed = float(ln.get("audio_speed") or 1.0)
        af = f"atempo={speed:.4f}" if speed > 1.0005 else None
        samples = decode_audio(ap, sr=sr, af=af)
        pos = int(round(float(ln["new_start"]) * sr))
        end = min(len(buf), pos + len(samples))
        if end > pos:
            buf[pos:end] += samples[: end - pos]

    bed_mode = str(cfg.get("render.bed", "none"))
    if bed_mode in ("original", "demucs") and meta.get("has_audio") and total_new > 0:
        orig_total = float(meta.get("duration") or 0.0)
        bed_src: str | Path = input_path
        if bed_mode == "demucs":
            bed_src = _demucs_bed(input_path, workdir) or input_path
        rate = (orig_total / total_new) if orig_total > 0 else 1.0
        af = f"atempo={rate:.6f}" if abs(rate - 1.0) > 1e-4 and 0.5 <= rate <= 2.0 else None
        bed = decode_audio(bed_src, sr=sr, af=af)
        gain = float(cfg.get("render.bed_volume", 0.30))
        m = min(len(buf), len(bed))
        buf[:m] += bed[:m] * gain

    peak = float(np.max(np.abs(buf))) if buf.size else 1.0
    if peak > 1.0:
        buf = buf / peak * 0.98

    out_wav = out_dir / "dub_audio.wav"
    write_wav(buf[:total_samples], sr, out_wav)
    return out_wav


# ------------------------------------------------------------------------ stage
def subtitle_scale(width: int, height: int) -> float:
    """Style sizes are authored for 1080p on the SHORT side, so vertical and horizontal videos
    get the same text proportion (1920x1080 -> 1.0, 1080x1920 -> 1.0, 1280x720 -> 0.667,
    720x1280 -> 0.667, 3840x2160 -> 2.0)."""
    return min(int(width or 1920), int(height or 1080)) / 1080.0


def run_render(
    input_path: str | Path,
    meta: dict,
    timeline: dict,
    cfg,
    out_dir: Path,
    workdir: Path,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video = retime_video(input_path, timeline["shots"], meta, cfg, out_dir, workdir)
    audio = build_audio(input_path, meta, timeline["lines"], float(timeline["total_new"]), cfg, out_dir, workdir)

    final = out_dir / "final.mp4"
    mux(video, audio, final)
    srt_path = out_dir / "dub.srt"

    # subtitles: none | english | target (dub language) | source (original language)
    # burn: True -> burned into the video (Netflix-style) | False -> delivered as dub.srt only
    sub_lang = str(cfg.get("subtitles.language", "none") or "none").strip().lower()
    if sub_lang in ("off", ""):
        sub_lang = "none"
    subs = subtitle_lines(timeline["lines"], sub_lang)
    if subs:
        # dub.srt carries the chosen subtitle language, so "SRT file" mode delivers the same text
        rows = [{"new_start": s["start"], "new_end": s["end"], "text": s["text"]} for s in subs]
        write_srt(rows, srt_path, text_key="text")
    else:
        write_srt(timeline["lines"], srt_path)      # default: dub-language SRT of every line
    sub_info = {"language": sub_lang, "burned": False, "mode": "off", "lines": len(subs)}

    if subs:
        if bool(cfg.get("subtitles.burn", True)):
            width = int(meta.get("width") or 1920)
            height = int(meta.get("height") or 1080)
            scale = subtitle_scale(width, height)   # style sizes are authored at 1080p (short side)
            ass_path = write_ass(
                subs, out_dir / "dub.ass",
                width=width, height=height,
                font=str(cfg.get("subtitles.font", "Noto Sans")),
                font_size=float(cfg.get("subtitles.font_size", 56)) * scale,
                primary_color=str(cfg.get("subtitles.primary_color", "#FFFFFF")),
                outline_color=str(cfg.get("subtitles.outline_color", "#000000")),
                outline=float(cfg.get("subtitles.outline", 3.0)),
                shadow=float(cfg.get("subtitles.shadow", 2.0)),
                bold=bool(cfg.get("subtitles.bold", True)),
                margin_v=int(round(float(cfg.get("subtitles.margin_v", 48)) * scale)),
            )
            burned = out_dir / "final_subs.mp4"
            burn_subtitles(final, ass_path.name, burned, cwd=out_dir,
                           crf=int(cfg.get("render.crf", 18)), preset=str(cfg.get("render.preset", "fast")))
            burned.replace(final)
            sub_info.update({"burned": True, "mode": "burn"})
        else:
            sub_info.update({"burned": False, "mode": "file"})

    report = {
        "summary": timeline.get("summary", {}),
        "total_orig": timeline.get("total_orig"),
        "total_new": timeline.get("total_new"),
        "final_duration": probe(final).get("duration"),
        "background": str(cfg.get("render.bed", "original")),
        "subtitles": sub_info,
        "lines": [
            {
                "id": ln["id"], "speaker": ln["speaker"],
                "orig_start": ln["start"], "orig_end": ln["end"],
                "new_start": ln["new_start"], "new_end": ln["new_end"],
                "audio_dur": ln.get("audio_dur"), "audio_speed": ln.get("audio_speed"),
                "flags": ln.get("flags", []),
            }
            for ln in timeline["lines"]
        ],
        "shots": timeline["shots"],
    }
    save_json(out_dir / "timing_report.json", report)
    return {"final": str(final), "audio": str(audio), "video": str(video), "srt": str(srt_path), "report": report}
