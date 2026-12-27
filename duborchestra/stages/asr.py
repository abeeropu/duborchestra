"""Stage 2: asr — faster-whisper large-v3-turbo transcription with word timestamps."""

from __future__ import annotations

from pathlib import Path

from ..utils import save_json


def _load_model(cfg):
    from faster_whisper import WhisperModel

    # CTranslate2 speaks "cuda" or "cpu" only (any other torch device falls back to CPU)
    device = str(cfg.get("asr.device", cfg.get("device", "auto")) or "auto").strip().lower()
    if device not in ("cuda", "cpu"):
        device = "cpu"
    compute_type = str(cfg.get("asr.compute_type", "auto"))
    if compute_type == "auto":      # normally resolved by hardware.resolve(); safe fallback for direct calls
        compute_type = "float16" if device == "cuda" else "int8"
    name = cfg.get("asr.model", "large-v3-turbo")
    try:
        return WhisperModel(name, device=device, compute_type=compute_type)
    except Exception as exc:  # noqa: BLE001 - no CUDA / unsupported compute type -> CPU fallback
        print(f"[asr] {device}/{compute_type} unavailable ({exc}); falling back to cpu/int8")
        return WhisperModel(name, device="cpu", compute_type="int8")


AUTO_LANGS = ("auto", "automatic", "")


def resolve_language(cfg) -> str | None:
    """None means auto-detect (Whisper decides the source language)."""
    src = str(cfg.get("source_lang", "auto") or "auto").strip().lower()
    return None if src in AUTO_LANGS else src


def run_asr(wav_path: str | Path, cfg, out_path: str | Path) -> dict:
    model = _load_model(cfg)
    language = resolve_language(cfg)  # None -> faster-whisper auto-detects
    segments, info = model.transcribe(
        str(wav_path),
        language=language,
        beam_size=int(cfg.get("asr.beam_size", 5)),
        vad_filter=bool(cfg.get("asr.vad_filter", True)),
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    out = []
    for i, seg in enumerate(segments):
        words = [{"start": float(w.start), "end": float(w.end), "word": w.word} for w in (seg.words or [])]
        text = (seg.text or "").strip()
        if not text:
            continue
        out.append({"id": len(out), "start": float(seg.start), "end": float(seg.end), "text": text, "words": words})
    data = {
        "language": getattr(info, "language", None) or language,
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "requested_language": language,
        "duration": float(getattr(info, "duration", 0.0) or 0.0),
        "segments": out,
    }
    save_json(out_path, data)
    return data
