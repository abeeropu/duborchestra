"""ffmpeg / ffprobe helpers: probe, extract, cut, decode to numpy, write wav, concat, mux."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .jsonio import save_json


def bin_path(name: str) -> str:
    return shutil.which(name) or name


def run(cmd: list[str], capture: bool = False, cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    if capture:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=cwd)
    return subprocess.run(cmd, check=True, cwd=cwd)


def rotation_of(stream: dict) -> int:
    """Display rotation (0/90/180/270) of a video stream from the display matrix or the legacy rotate tag."""
    rot = 0.0
    for sd in stream.get("side_data_list") or []:
        if isinstance(sd, dict) and sd.get("rotation") is not None:
            try:
                rot = float(sd["rotation"])
            except (TypeError, ValueError):
                rot = 0.0
            break
    else:
        tag = (stream.get("tags") or {}).get("rotate")
        if tag is not None:
            try:
                rot = float(tag)
            except (TypeError, ValueError):
                rot = 0.0
    return int(round(rot)) % 360


def probe(path: str | Path) -> dict:
    """Return {duration, width, height, fps, rotation, has_video, has_audio, sample_rate}.

    width/height are the DISPLAY dimensions: phone videos are often stored landscape with a
    rotation flag, and ffmpeg auto-rotates them on decode, so the reported size is swapped
    for 90/270 degree rotations (the size the rendered frames actually have).
    """
    cmd = [
        bin_path("ffprobe"), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    data = json.loads(run(cmd, capture=True).stdout or "{}")
    out = {
        "duration": float((data.get("format") or {}).get("duration") or 0.0),
        "width": None, "height": None, "fps": None, "rotation": 0,
        "has_video": False, "has_audio": False, "sample_rate": None,
    }
    for s in data.get("streams", []):
        kind = s.get("codec_type")
        if kind == "video" and not out["has_video"]:
            out["has_video"] = True
            w, h = s.get("width"), s.get("height")
            rot = rotation_of(s)
            out["rotation"] = rot
            if rot in (90, 270) and w and h:
                w, h = h, w
            out["width"] = w
            out["height"] = h
            rate = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
            try:
                n, d = rate.split("/")
                out["fps"] = float(n) / float(d) if float(d) else None
            except Exception:
                out["fps"] = None
        elif kind == "audio" and not out["has_audio"]:
            out["has_audio"] = True
            out["sample_rate"] = int(s.get("sample_rate") or 0)
    return out


def extract_wav(src: str | Path, dst: str | Path, sr: int = 16000, mono: bool = True) -> None:
    """Extract the audio track as PCM wav (16 kHz mono by default, for ASR/diarization)."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = [bin_path("ffmpeg"), "-y", "-i", str(src), "-vn", "-ac", "1" if mono else "2",
           "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)]
    run(cmd)


def cut_audio(src: str | Path, dst: str | Path, start: float, duration: float, sr: int = 16000) -> None:
    """Cut [start, start+duration] from src into a mono wav (sample-accurate)."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = [bin_path("ffmpeg"), "-y", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
           "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)]
    run(cmd)


def decode_audio(path: str | Path, sr: int = 48000, af: str | None = None) -> np.ndarray:
    """Decode any audio/video file to mono float32 numpy samples at `sr` Hz."""
    cmd = [bin_path("ffmpeg"), "-v", "error", "-i", str(path)]
    if af:
        cmd += ["-af", af]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav(samples: np.ndarray, sr: int, dst: str | Path) -> None:
    """Write mono float32 samples to a PCM wav file using ffmpeg (no soundfile needed)."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0).tobytes()
    cmd = [bin_path("ffmpeg"), "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
           "-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True, input=data)


def audio_duration(path: str | Path) -> float:
    return float(probe(path).get("duration") or 0.0)


def input_stamp(path: str | Path) -> dict:
    """Identity of a source file (path, size, mtime) used to validate cached artifacts cut from it."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return {}
    return {"input": str(p), "size": int(st.st_size), "mtime": round(float(st.st_mtime), 3)}


def concat_videos(parts: list[str | Path], dst: str | Path, workdir: str | Path) -> None:
    """Concat same-codec video parts with the concat demuxer (stream copy)."""
    if not parts:
        raise ValueError("no parts to concat")
    if len(parts) == 1:
        shutil.copyfile(parts[0], dst)
        return
    list_file = Path(workdir) / "concat_list.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + str(Path(p).resolve()).replace("'", "'\\''") + "'\n")
    cmd = [bin_path("ffmpeg"), "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
           "-c", "copy", str(dst)]
    run(cmd)


def stitch_videos(parts: list[str | Path], dst: str | Path, workdir: str | Path) -> None:
    """Concatenate rendered pieces into one file. Tries a lossless stream copy first and re-encodes
    only when the pieces' timestamps/codec params do not line up."""
    parts = [Path(p).resolve() for p in parts]
    if not parts:
        raise ValueError("no parts to stitch")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if len(parts) == 1:
        shutil.copyfile(parts[0], dst)
        return
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    list_file = workdir / "stitch_list.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + str(p).replace("'", "'\\''") + "'\n")
    base = [bin_path("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file)]
    res = subprocess.run(base + ["-c", "copy", "-movflags", "+faststart", str(dst)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
        return
    res = subprocess.run(
        base + ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-q:a", "2", "-ar", "48000", "-movflags", "+faststart", str(dst)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"stitch failed: {(res.stderr or '')[-400:]}")


def mux(video: str | Path, audio: str | Path, dst: str | Path) -> None:
    """Replace the audio track of `video` with `audio` (video stream copied).

    AAC is encoded in VBR mode (`-q:a 2`): bitrate mode (`-b:a`) can stall in the
    native AAC encoder on some ffmpeg builds (seen on 9.1 with mono 48 kHz input).
    """
    cmd = [bin_path("ffmpeg"), "-y", "-i", str(video), "-i", str(audio),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-q:a", "2",
           "-movflags", "+faststart", "-shortest", str(dst)]
    run(cmd)


def burn_subtitles(
    video: str | Path,
    ass_name: str,
    dst: str | Path,
    *,
    cwd: str | Path,
    crf: int = 18,
    preset: str = "fast",
) -> None:
    """Burn an ASS subtitle file into the video (libass).

    `ass_name` is the file name relative to `cwd` (the ASS file's folder) so the
    filtergraph never sees a Windows drive colon or spaces; video/dst are absolute.
    Audio is stream-copied, video is re-encoded with libx264.
    """
    cmd = [
        bin_path("ffmpeg"), "-y", "-i", str(Path(video).resolve()),
        "-vf", f"ass={ass_name}",
        "-c:v", "libx264", "-preset", str(preset), "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", str(Path(dst).resolve()),
    ]
    run(cmd, cwd=cwd)


def dump_probe(path: str | Path, dst: str | Path) -> dict:
    info = probe(path)
    save_json(dst, info)
    return info
