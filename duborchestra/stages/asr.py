"""Stage 2: asr — faster-whisper large-v3-turbo transcription with word timestamps."""

from __future__ import annotations

from pathlib import Path

from ..utils import decode_audio, save_json


def _choice(cfg) -> tuple[str, str, str]:
    """(device, compute_type, model name). CTranslate2 speaks "cuda" or "cpu" only."""
    device = str(cfg.get("asr.device", cfg.get("device", "auto")) or "auto").strip().lower()
    if device not in ("cuda", "cpu"):
        device = "cpu"
    compute_type = str(cfg.get("asr.compute_type", "auto"))
    if compute_type == "auto":      # normally resolved by hardware.resolve(); safe fallback for direct calls
        compute_type = "float16" if device == "cuda" else "int8"
    name = cfg.get("asr.model", "large-v3-turbo")
    return device, compute_type, name


def _load_model(cfg):
    """(WhisperModel, device in use). Falls back to cpu/int8 when CUDA cannot be used."""
    from faster_whisper import WhisperModel

    device, compute_type, name = _choice(cfg)
    if device == "cuda":
        # CTranslate2 dlopen()s cublas 12 / cudnn 9 by bare name. A CUDA 13 runtime (Colab's torch, or a
        # CUDA 13 toolkit on Windows) only ships cublas 13 -> add the cu12 cublas/runtime wheels, then
        # preload the libs so the dlopen finds them without LD_LIBRARY_PATH / PATH. Without them the CUDA
        # model can only fail at the first encode - stay on cpu/int8 directly.
        from .. import deps

        if deps.cuda12_missing():
            deps.install_cuda12_libs(log=print)
        deps.preload_cuda_libs()
        missing = deps.cuda12_missing()
        if missing:
            print(f"[asr] CUDA 12 runtime libs are not available on this machine ({', '.join(missing)}) - "
                  "running faster-whisper on cpu/int8")
            return WhisperModel(name, device="cpu", compute_type="int8"), "cpu"
    try:
        return WhisperModel(name, device=device, compute_type=compute_type), device
    except Exception as exc:  # noqa: BLE001 - no CUDA / unsupported compute type -> CPU fallback
        if device == "cuda" and "compute type" in str(exc).lower():
            # Pascal (compute 6.1) has no fp16 kernels: CTranslate2 rejects float16 / int8_float16 with
            # ValueError; int8_float32 runs on the card instead of dropping the whole stage to the CPU.
            try:
                print(f"[asr] cuda/{compute_type} is not supported by this GPU ({exc}); using cuda/int8_float32")
                return WhisperModel(name, device="cuda", compute_type="int8_float32"), "cuda"
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
        print(f"[asr] {device}/{compute_type} unavailable ({exc}); falling back to cpu/int8")
        return WhisperModel(name, device="cpu", compute_type="int8"), "cpu"


AUTO_LANGS = ("auto", "automatic", "")


def resolve_language(cfg) -> str | None:
    """None means auto-detect (Whisper decides the source language)."""
    src = str(cfg.get("source_lang", "auto") or "auto").strip().lower()
    return None if src in AUTO_LANGS else src


def load_audio(wav_path: str | Path):
    """Return the wav as float32 16 kHz mono samples decoded by ffmpeg (never by faster-whisper's PyAV path).

    faster-whisper 1.2 decodes non-array inputs through PyAV: `av.open(..., metadata_errors="ignore")`.
    PyAV 19.0 dropped that argument -> `TypeError: open() got an unexpected keyword argument
    'metadata_errors'` on fresh installs (Kaggle, Python 3.13). Handing transcribe() a numpy array
    skips faster-whisper's decoder completely; if ffmpeg cannot read the file we fall back to the path.
    """
    try:
        samples = decode_audio(wav_path, sr=16000)
        if samples.size:
            return samples
    except Exception as exc:  # noqa: BLE001 - fall back to faster-whisper's own decoder
        print(f"[asr] ffmpeg pre-decode failed ({exc}); letting faster-whisper read the file")
    return str(wav_path)


def _transcribe(model, audio, language, cfg) -> tuple[list[dict], object]:
    """Run the model and consume the segment generator (errors surface here, not at transcribe() call time)."""
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=int(cfg.get("asr.beam_size", 5)),
        vad_filter=bool(cfg.get("asr.vad_filter", True)),
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    out = []
    for seg in segments:
        words = [{"start": float(w.start), "end": float(w.end), "word": w.word} for w in (seg.words or [])]
        text = (seg.text or "").strip()
        if not text:
            continue
        out.append({"id": len(out), "start": float(seg.start), "end": float(seg.end), "text": text, "words": words})
    return out, info


def run_asr(wav_path: str | Path, cfg, out_path: str | Path) -> dict:
    model, device = _load_model(cfg)
    language = resolve_language(cfg)  # None -> faster-whisper auto-detects
    audio = load_audio(wav_path)
    try:
        out, info = _transcribe(model, audio, language, cfg)
    except Exception as exc:  # noqa: BLE001
        if device != "cuda":
            raise
        # The CUDA build loaded but failed at run time (e.g. "Library libcublas.so.12 is not found or
        # cannot be loaded" on a Colab session whose CUDA libs are pip nvidia-* wheels): a CPU
        # transcript is still a correct dub, so retry on CPU instead of failing the job.
        print(f"[asr] cuda transcription failed ({exc}); retrying on cpu/int8")
        from faster_whisper import WhisperModel

        _, _, name = _choice(cfg)
        model = WhisperModel(name, device="cpu", compute_type="int8")
        out, info = _transcribe(model, audio, language, cfg)
    data = {
        "language": getattr(info, "language", None) or language,
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "requested_language": language,
        "duration": float(getattr(info, "duration", 0.0) or 0.0),
        "segments": out,
    }
    save_json(out_path, data)
    return data
