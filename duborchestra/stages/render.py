"""Stage 8: render — retime each shot, place the dub lines, mix the bed, mux, write SRT."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..utils import (
    burn_subtitles,
    concat_videos,
    decode_audio,
    fmt_ts,
    input_stamp,
    load_json,
    mux,
    probe,
    resolve_font,
    run,
    bin_path,
    subtitle_lines,
    subtitle_placement,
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
        # -t is an INPUT option here (before -i): it trims the source segment, then setpts slows or
        # speeds it. As an output option it also capped the OUTPUT length, so a slowed shot
        # (speed < 1, when dub lines push the timeline) came out at its original length instead of
        # being stretched -> the video stayed short while the dub audio followed the stretched
        # timeline: progressive A/V drift and the tail of the dub cut off by mux -shortest.
        cmd = [
            bin_path("ffmpeg"), "-y", "-ss", f"{float(s['orig_start']):.3f}", "-t", f"{orig_dur:.3f}",
            "-i", str(input_path), "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", str(out),
        ]
        run(cmd)
        parts.append(out)

    video = out_dir / "video_retimed.mp4"
    concat_videos(parts, video, workdir)
    return video


# ------------------------------------------------------------------------ audio
def _decode_stereo(path: str | Path, sr: int) -> np.ndarray:
    """Decode any audio/video file to stereo float32 (2, n) at `sr` Hz (for the separator, which expects stereo)."""
    cmd = [bin_path("ffmpeg"), "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()


def _bed_model_name(cfg, device: str) -> str:
    want = str(cfg.get("render.bed_model", "auto") or "auto").strip().lower()
    if want in ("auto", ""):
        return "htdemucs_ft" if device == "cuda" else "htdemucs"
    return want


def _stems_from_output(separated: dict, mix):
    """(bed_tensor, vocals_tensor | None) from the separator's output dict.

    demucs.api's `Separator.separate_tensor` returns {source_name: tensor} keyed by the model's own
    stems - htdemucs / htdemucs_ft give 'drums', 'bass', 'other', 'vocals'. There is NO 'no_vocals'
    key (assuming one raised KeyError on every real run -> the bed was silently dropped). The music /
    SFX bed is every non-vocal stem summed; a build that does provide 'no_vocals' is used directly;
    with only vocal stems the bed is the mix minus the vocals.
    """
    separated = dict(separated or {})
    if not separated:
        raise RuntimeError("separator returned no stems")
    vocals = [v for k, v in separated.items() if "vocal" in str(k).lower()]
    if "no_vocals" in separated:
        return separated["no_vocals"], (vocals[0] if vocals else None)
    others = [v for k, v in separated.items() if "vocal" not in str(k).lower()]
    if others:
        bed = others[0]
        for t in others[1:]:
            bed = bed + t
        return bed, (vocals[0] if vocals else None)
    if vocals and mix is not None:
        voc = vocals[0]
        for t in vocals[1:]:
            voc = voc + t
        return mix - voc, voc
    raise RuntimeError(f"separator returned no non-vocal stem (keys: {sorted(separated)})")


def _roformer_stems(input_path: str | Path, workdir: Path, cfg, log=print) -> dict | None:
    """Mel-Band RoFormer stems via `audio-separator` (vocals SDR ~12.9 vs ~8.4 for htdemucs_ft).

    Cached as <workdir>/bed_roformer.wav + vocals_roformer.wav (stamp bed_roformer.json, keyed to the
    input and the model file). Returns None on any problem so the caller can fall back to Demucs.
    """
    workdir = Path(workdir)
    out_bed = workdir / "bed_roformer.wav"
    out_voc = workdir / "vocals_roformer.wav"
    stamp_path = workdir / "bed_roformer.json"
    model = str(cfg.get("render.roformer_model", "model_mel_band_roformer_ep_317_sdr_12.9755.ckpt"))
    base_stamp = input_stamp(input_path)
    stamp = dict(base_stamp or {}, separator="roformer", model=model)
    if out_bed.exists() and out_bed.stat().st_size > 1000 and base_stamp and load_json(stamp_path, {}) == stamp:
        voc_ok = out_voc.exists() and out_voc.stat().st_size > 1000
        return {"bed": out_bed, "vocals": out_voc if voc_ok else None}
    try:
        from audio_separator.separator import Separator
    except Exception as exc:  # noqa: BLE001 - optional dependency
        log(f"[render] RoFormer separator unavailable ({type(exc).__name__}: {exc}); using Demucs")
        return None
    try:
        sep_dir = workdir / "roformer"
        sep_dir.mkdir(parents=True, exist_ok=True)
        log(f"[render] separating music/background from speech (Mel-Band RoFormer {model}, first run downloads the weights) ...")
        sep = Separator(output_dir=str(sep_dir), output_format="WAV")
        sep.load_model(model_filename=model)
        files = [Path(f) for f in (sep.separate(str(input_path)) or [])]
        voc = next((f for f in files if "vocals" in f.name.lower() and f.exists()), None)
        ins = next((f for f in files if ("instrumental" in f.name.lower() or "other" in f.name.lower()) and f.exists()), None)
        if voc is None:
            log("[render] RoFormer returned no vocals stem; using Demucs")
            return None
        vmono = decode_audio(voc, sr=44100).astype(np.float32)
        if ins is not None:
            bmono = decode_audio(ins, sr=44100).astype(np.float32)
        else:
            mix = decode_audio(input_path, sr=44100).astype(np.float32)   # vocals-only result -> bed = mix - vocals
            m = min(len(mix), len(vmono))
            bmono = mix[:m] - vmono[:m]
        write_wav(bmono, 44100, out_bed)
        write_wav(vmono, 44100, out_voc)
        if base_stamp:
            save_json(stamp_path, stamp)
        log(f"[render] vocal separation done -> {out_bed.name} ({len(bmono) / 44100:.1f}s) + {out_voc.name}")
        return {"bed": out_bed, "vocals": out_voc}
    except Exception as exc:  # noqa: BLE001 - never fail the render over the bed
        log(f"[render] RoFormer separation failed ({type(exc).__name__}: {exc}); using Demucs")
        return None


def separate_stems(input_path: str | Path, workdir: Path, cfg, log=print) -> dict:
    """Run the separator once for this input: {"bed": wav | None, "vocals": wav | None}.

    bed    = music / SFX only (every non-vocal stem), cached as <workdir>/bed_demucs.wav
             (or bed_roformer.wav with render.bed_separator: roformer / auto)
    vocals = the isolated speech, cached as <workdir>/vocals_demucs.wav (used as the clean voice
             reference for cloning when available)
    Both caches are keyed to the input file (bed_demucs.json stamp) and reused on resume and by the
    TTS stage, so the separator runs once per piece. Never raises: returns None values on failure and
    the caller renders the dubbed voices only (it never falls back to the original voices).
    """
    workdir = Path(workdir)
    sep_mode = str(cfg.get("render.bed_separator", "demucs") or "demucs").strip().lower()
    if sep_mode in ("roformer", "mel_band_roformer", "auto"):
        # "auto" only tries RoFormer when audio-separator is installed; explicit roformer falls back to Demucs on failure
        if sep_mode != "auto" or importlib.util.find_spec("audio_separator") is not None:
            res = _roformer_stems(input_path, workdir, cfg, log=log)
            if res is not None:
                return res
    out_bed = workdir / "bed_demucs.wav"
    out_voc = workdir / "vocals_demucs.wav"
    stamp_path = workdir / "bed_demucs.json"
    stamp = input_stamp(input_path)             # the stems belong to ONE input video
    if out_bed.exists() and out_bed.stat().st_size > 1000 and stamp and load_json(stamp_path, {}) == stamp:
        voc_ok = out_voc.exists() and out_voc.stat().st_size > 1000
        return {"bed": out_bed, "vocals": out_voc if voc_ok else None}
    try:
        import torch
        from demucs.api import Separator
    except Exception as exc:  # noqa: BLE001 - optional dependency (auto-installed by deps)
        log(f"[render] vocal separation unavailable ({type(exc).__name__}: {exc})")
        return {"bed": None, "vocals": None}
    try:
        want_dev = str(cfg.get("render.bed_device", "auto") or "auto").strip().lower()
        cuda = bool(torch.cuda.is_available())
        device = "cuda" if cuda and want_dev != "cpu" else "cpu"
        model = _bed_model_name(cfg, device)
        log(f"[render] separating music/background from speech (Demucs {model} on {device}, first run downloads the weights) ...")
        sep = Separator(model=model, device=device)
        wav = torch.from_numpy(_decode_stereo(input_path, 44100))
        _origin, separated = sep.separate_tensor(wav, sr=44100)
        bed_t, voc_t = _stems_from_output(separated, wav)
        mono = bed_t.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        write_wav(mono, 44100, out_bed)
        if voc_t is not None:
            vmono = voc_t.mean(dim=0).detach().cpu().numpy().astype(np.float32)
            write_wav(vmono, 44100, out_voc)
        if stamp:
            save_json(stamp_path, stamp)        # cached stems are only reused for this exact input
        log(f"[render] vocal separation done -> {out_bed.name} ({len(mono) / 44100:.1f}s)"
            + (f" + {out_voc.name}" if voc_t is not None else ""))
        return {"bed": out_bed, "vocals": out_voc if voc_t is not None else None}
    except Exception as exc:  # noqa: BLE001 - never fail the render over the bed
        log(f"[render] vocal separation failed ({type(exc).__name__}: {exc}); rendering with dubbed voices only (no music bed)")
        return {"bed": None, "vocals": None}


def _separate_bed(input_path: str | Path, workdir: Path, cfg, log=print) -> Path | None:
    """Music / sound-effects bed (Demucs non-vocal stems) as a cached mono wav, or None on failure."""
    return separate_stems(input_path, workdir, cfg, log=log)["bed"]


def _atempo_chain(speed: float) -> str:
    """ffmpeg atempo filter string for any speed (atempo itself only accepts 0.5..2.0, so chain it)."""
    parts: list[str] = []
    s = float(speed)
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.6f}")
    return ",".join(parts)


def _atempo(samples: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Pitch-preserving time stretch of a mono float32 clip through ffmpeg (stdin/stdout f32le)."""
    cmd = [bin_path("ffmpeg"), "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
           "-af", _atempo_chain(speed), "-f", "f32le", "-ar", str(sr), "-ac", "1", "-"]
    raw = subprocess.run(cmd, check=True, input=np.ascontiguousarray(samples, dtype=np.float32).tobytes(),
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def _place_bed_per_shot(buf: np.ndarray, bed: np.ndarray, shots: list[dict], sr: int, gain: float) -> bool:
    """Lay each shot's slice of the bed (original timeline) onto its new position, retimed by the shot's speed.

    The video is retimed shot by shot (setpts=PTS/speed), so the bed must follow the same speed changes;
    a single global atempo drifts against the video wherever shots were sped up or slowed down.
    Returns False (caller falls back to the global retime) when the shot list is unusable.
    """
    if not shots:
        return False
    placed = 0
    for s in shots:
        try:
            a, b = float(s["orig_start"]), float(s["orig_end"])
            ns = float(s["new_start"])
            sp = s.get("speed", 1.0)
            speed = 1.0 if sp is None else float(sp)
        except (KeyError, TypeError, ValueError):
            return False
        if speed <= 0.0 or b <= a or ns < 0.0:
            return False
        s0, s1 = max(0, int(round(a * sr))), min(len(bed), int(round(b * sr)))
        if s1 <= s0:
            continue
        seg = bed[s0:s1]
        if abs(speed - 1.0) > 1e-4:
            seg = _atempo(seg, sr, speed)
        pos = int(round(ns * sr))
        end = min(len(buf), pos + len(seg))
        if end > pos:
            buf[pos:end] += seg[: end - pos] * gain
            placed += 1
    return placed > 0


def _duck_gain(lines: list[dict], n: int, sr: int, depth_db: float,
               attack_ms: float = 40.0, release_ms: float = 280.0):
    """Per-sample gain for the music/SFX bed: 1.0 in pauses, 10^(-depth_db/20) while a dub line speaks.

    A linear attack ramp runs just before each line and a release ramp just after it, so the music
    dips under the voice without clicking and comes back up in the gaps. None when ducking is off.
    """
    if depth_db <= 0 or n <= 0:
        return None
    depth = float(10.0 ** (-abs(depth_db) / 20.0))
    duck = np.ones(n, dtype=np.float32)
    att = max(1, int(round(attack_ms / 1000.0 * sr)))
    rel = max(1, int(round(release_ms / 1000.0 * sr)))
    for ln in lines:
        if not ln.get("audio_path"):
            continue
        try:
            a = int(round(float(ln.get("new_start", 0.0)) * sr))
            b = int(round(float(ln.get("new_end", ln.get("new_start", 0.0))) * sr))
        except (TypeError, ValueError):
            continue
        if b <= a:
            continue
        a0, b1 = max(0, a - att), min(n, b + rel)
        if b1 <= a0:
            continue
        prof = np.full(b1 - a0, depth, dtype=np.float32)
        if a > a0:
            prof[: a - a0] = np.linspace(1.0, depth, a - a0, dtype=np.float32)
        if b1 > b:
            prof[b - a0:] = np.linspace(depth, 1.0, b1 - b, dtype=np.float32)
        duck[a0:b1] = np.minimum(duck[a0:b1], prof)
    return duck


def _loudnorm_wav(wav: Path, cfg) -> dict | None:
    """Two-pass EBU R128 loudness normalisation of a wav (ffmpeg loudnorm, linear=true, no pumping).

    Pass 1 measures, pass 2 applies the measured values linearly; returns the measured stats or None
    when ffmpeg/loudnorm is unavailable or the audio is silent (the mix is then left untouched).
    """
    target_i = float(cfg.get("render.loudness_lufs", -14.0))
    tp = float(cfg.get("render.true_peak_db", -1.5))
    sr = int(cfg.get("render.audio_sr", 48000))
    ff = bin_path("ffmpeg")
    base = f"loudnorm=I={target_i}:TP={tp}:LRA=11"
    try:
        r1 = subprocess.run([ff, "-hide_banner", "-nostats", "-i", str(wav), "-af", base + ":print_format=json",
                             "-f", "null", "-"], capture_output=True, text=True)
    except Exception:  # noqa: BLE001 - loudness is polish, never a job failure
        return None
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", (r1.stderr or "") + (r1.stdout or ""), re.S)
    if not m:
        return None
    try:
        st = json.loads(m.group(0))
        measured = {k: float(st[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh")}
        offset = float(st.get("target_offset", 0.0))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if any(v != v or abs(v) == float("inf") for v in measured.values()):   # NaN / -inf (silent input)
        return None
    af = (f"{base}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
          f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
          f"offset={offset}:linear=true")
    tmp = wav.with_name(wav.stem + "_ln.wav")
    try:
        r2 = subprocess.run([ff, "-y", "-hide_banner", "-nostats", "-i", str(wav), "-af", af,
                             "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)], capture_output=True, text=True)
        if r2.returncode != 0 or not tmp.exists() or tmp.stat().st_size <= 44:
            return None
        tmp.replace(wav)
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return {"input_lufs": round(measured["input_i"], 2), "input_tp": round(measured["input_tp"], 2),
            "target_lufs": target_i, "target_tp": tp}


def build_audio(
    input_path: str | Path,
    meta: dict,
    lines: list[dict],
    total_new: float,
    cfg,
    out_dir: Path,
    workdir: Path,
    shots: list[dict] | None = None,
    info: dict | None = None,
) -> Path:
    """Assemble the dub track on the new timeline: lines + (optional, ducked) music bed, then loudness.

    `info` (optional dict) is filled with what actually went into the mix:
    {"bed": "none"|"original"|"separated", "bed_requested": ..., "bed_fallback": bool,
     "duck_db": float, "loudness": {...} | None}.
    """
    sr = int(cfg.get("render.audio_sr", 48000))
    total_samples = int(round(total_new * sr))
    buf = np.zeros(total_samples + sr, dtype=np.float32)
    dubbed_lines = 0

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
            dubbed_lines += 1

    bed_mode = str(cfg.get("render.bed", "separated") or "none").strip().lower()
    bed_used = "none"
    bed_fallback = False
    duck_db = float(cfg.get("render.duck_db", 6.0) or 0.0)
    duck_used = False
    if bed_mode in ("original", "demucs", "separated") and meta.get("has_audio") and total_new > 0:
        orig_total = float(meta.get("duration") or 0.0)
        bed_src: str | Path = input_path
        if bed_mode in ("demucs", "separated"):
            # music / SFX only: the original speech is separated out so it never plays under the dub
            sep = _separate_bed(input_path, workdir, cfg)
            if sep is None:
                # NEVER fall back to the original track here: that would play the original voices
                # under the dub. Separation failed -> voices only (no music bed).
                bed_fallback = True
                bed_used = "none"
                print("[render] WARNING: vocal separation failed - rendering WITHOUT a music bed "
                      "(dubbed voices only; the original voices are never mixed under the dub)")
                bed_src = None
            else:
                bed_src = sep
                bed_used = "separated"
        else:
            bed_used = "original"
        if bed_src is not None:
            gain = float(cfg.get("render.bed_volume", 0.45))
            bed = decode_audio(bed_src, sr=sr)
            bed_buf = np.zeros_like(buf)              # mixed in after ducking so only the bed is ducked
            placed = False
            if shots:
                try:
                    placed = _place_bed_per_shot(bed_buf, bed, shots, sr, gain)
                except Exception as exc:  # noqa: BLE001 - any ffmpeg hiccup -> global retime below
                    print(f"[render] per-shot bed retime failed ({type(exc).__name__}: {exc}); using a single global retime")
                    placed = False
            if not placed:
                bed_buf[:] = 0.0
                rate = (orig_total / total_new) if orig_total > 0 else 1.0
                af = f"atempo={rate:.6f}" if abs(rate - 1.0) > 1e-4 and 0.5 <= rate <= 2.0 else None
                bed_g = decode_audio(bed_src, sr=sr, af=af)
                m = min(len(bed_buf), len(bed_g))
                bed_buf[:m] += bed_g[:m] * gain
            duck = _duck_gain(lines, len(bed_buf), sr, duck_db) if bed_used != "none" else None
            if duck is not None:
                bed_buf *= duck
                duck_used = True
            buf += bed_buf

    peak = float(np.max(np.abs(buf))) if buf.size else 1.0
    if peak > 1.0:
        buf = buf / peak * 0.98

    out_wav = out_dir / "dub_audio.wav"
    write_wav(buf[:total_samples], sr, out_wav)
    loud = None
    if bool(cfg.get("render.loudnorm", True)):
        loud = _loudnorm_wav(out_wav, cfg)
        if loud is None:
            print("[render] loudness normalisation skipped (ffmpeg loudnorm unavailable or silent mix)")

    if info is not None:
        info.update({"bed": bed_used, "bed_requested": bed_mode, "bed_fallback": bed_fallback,
                     "dubbed_lines": dubbed_lines, "duck_db": duck_db if duck_used else 0.0,
                     "loudness": loud})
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

    lines = timeline.get("lines") or []
    voiced = [ln for ln in lines if ln.get("audio_path")]
    # Hard gate: a video with no dubbed line would carry only the original/music audio - never ship that.
    if not voiced:
        raise RuntimeError(
            f"render: none of the {len(lines)} line(s) has synthesized speech - refusing to write a video "
            "with only the original audio; see the [tts] / [translate] lines above"
        )

    video = retime_video(input_path, timeline["shots"], meta, cfg, out_dir, workdir)
    mix_info: dict = {}
    audio = build_audio(input_path, meta, lines, float(timeline["total_new"]), cfg, out_dir, workdir,
                        shots=timeline.get("shots"), info=mix_info)

    final = out_dir / "final.mp4"
    mux(video, audio, final)
    # optional lip-sync (re-renders the mouth to the dub audio) runs on the muxed video, before the
    # subtitles are burned in, so captions stay crisp; a failure keeps the non-lip-synced video
    from . import lipsync as lipsync_stage
    lip_plan = {
        "total_new": timeline.get("total_new"),
        "shots": [{"orig_start": s.get("orig_start"), "orig_end": s.get("orig_end"),
                   "new_start": s.get("new_start"), "new_end": s.get("new_end"), "speed": s.get("speed")}
                  for s in (timeline.get("shots") or [])],
        "lines": [{"id": ln.get("id"), "speaker": ln.get("speaker"),
                   "new_start": ln.get("new_start"), "new_end": ln.get("new_end")} for ln in lines],
    }
    lip = lipsync_stage.run_lipsync(final, audio, out_dir, workdir, cfg, plan=lip_plan)
    if lip.get("applied"):
        Path(lip["video"]).replace(final)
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
            # placement: default 3/4 line (text bottom edge at 75% of the frame height, clear of the
            # TikTok/Reels/Shorts bottom UI); `subtitles.position` can say bottom | middle | top | 0.72
            alignment, margin_v = subtitle_placement(
                cfg.get("subtitles.position", "three_quarter"),
                width=width, height=height,
                margin_v=float(cfg.get("subtitles.margin_v", 48)),
                scale=scale,
            )
            ass_path = write_ass(
                subs, out_dir / "dub.ass",
                width=width, height=height,
                font=resolve_font(str(cfg.get("subtitles.font", "Arial"))),
                font_size=float(cfg.get("subtitles.font_size", 56)) * scale,
                primary_color=str(cfg.get("subtitles.primary_color", "#FFFFFF")),
                outline_color=str(cfg.get("subtitles.outline_color", "#000000")),
                outline=float(cfg.get("subtitles.outline", 3.0)),
                shadow=float(cfg.get("subtitles.shadow", 2.0)),
                bold=bool(cfg.get("subtitles.bold", True)),
                margin_v=margin_v,
                alignment=alignment,
            )
            burned = out_dir / "final_subs.mp4"
            burn_subtitles(final, ass_path.name, burned, cwd=out_dir,
                           crf=int(cfg.get("render.crf", 18)), preset=str(cfg.get("render.preset", "fast")))
            burned.replace(final)
            sub_info.update({"burned": True, "mode": "burn"})
        else:
            sub_info.update({"burned": False, "mode": "file"})

    all_flags = [f for ln in lines for f in (ln.get("flags") or [])]
    qa_warnings: list[str] = []
    silent = len(lines) - len(voiced)
    n_tr_failed = sum(1 for f in all_flags if str(f).endswith("translate_failed"))
    n_tts_failed = sum(1 for f in all_flags if f == "tts_failed")
    n_same = sum(1 for f in all_flags if f == "same_as_source")
    n_rewrite = sum(1 for f in all_flags if f == "needs_rewrite")
    shots_rep = timeline.get("shots") or []
    slow_shots = sum(1 for s in shots_rep if "video_too_slow" in (s.get("flags") or []))
    fast_shots = sum(1 for s in shots_rep if "video_too_fast" in (s.get("flags") or []))
    if n_tr_failed:
        qa_warnings.append(f"{n_tr_failed} line(s) kept the source-language text (translation failed)")
    if n_same:
        qa_warnings.append(f"{n_same} line(s) have a translation identical to the source text")
    if n_tts_failed:
        qa_warnings.append(f"{n_tts_failed} line(s) failed in TTS")
    if silent:
        qa_warnings.append(f"{silent} of {len(lines)} line(s) have no dubbed audio (silent gaps)")
    if slow_shots:
        qa_warnings.append(
            f"{slow_shots} shot(s) had to be slowed below the natural band (slow-motion look) - "
            "tighten the translation or enable lip-sync"
        )
    if fast_shots:
        qa_warnings.append(f"{fast_shots} shot(s) had to be sped up above the natural band")
    if n_rewrite:
        qa_warnings.append(f"{n_rewrite} line(s) still overflow their slot (needs_rewrite)")
    if mix_info.get("bed_fallback"):
        qa_warnings.append("vocal separation failed: the music bed was dropped (dubbed voices only)")
    if bool(cfg.get("lipsync.enabled", False)) and not lip.get("applied"):
        qa_warnings.append(f"lip-sync was requested but not applied ({lip.get('reason') or 'unknown reason'})")
    final_duration = probe(final).get("duration")
    total_new = float(timeline.get("total_new") or 0.0)
    if final_duration and total_new > 0 and abs(float(final_duration) - total_new) > 0.5:
        # the retimed video must be as long as the dub timeline (dub lines are placed on that timeline)
        qa_warnings.append(
            f"rendered video is {float(final_duration):.2f}s but the dub timeline is {total_new:.2f}s - "
            "audio and video may drift out of sync"
        )
    lip_info = {"enabled": bool(cfg.get("lipsync.enabled", False)), "applied": bool(lip.get("applied")),
                "backend": lip.get("backend", ""), "reason": lip.get("reason", "")}
    qa = {
        "ok": not qa_warnings,
        "lines": len(lines),
        "dubbed_lines": len(voiced),
        "silent_lines": silent,
        "translate_failed": n_tr_failed,
        "same_as_source": n_same,
        "tts_failed": n_tts_failed,
        "no_audio": sum(1 for f in all_flags if f == "no_audio"),
        "needs_rewrite": n_rewrite,
        "slow_shots": slow_shots,
        "fast_shots": fast_shots,
        "dubbed_seconds": round(sum(float(ln.get("audio_dur") or 0.0) for ln in voiced), 2),
        "bed": mix_info.get("bed", "none"),
        "bed_requested": mix_info.get("bed_requested", str(cfg.get("render.bed", "separated"))),
        "duck_db": mix_info.get("duck_db", 0.0),
        "loudness": mix_info.get("loudness"),
        "lipsync": lip_info,
        "warnings": qa_warnings,
    }
    report = {
        "summary": timeline.get("summary", {}),
        "total_orig": timeline.get("total_orig"),
        "total_new": timeline.get("total_new"),
        "final_duration": final_duration,
        "background": str(cfg.get("render.bed", "separated")),
        "lipsync": lip_info,
        "qa": qa,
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
