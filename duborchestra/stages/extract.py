"""Stage 1: extract — probe the input video and pull a 16 kHz mono wav for ASR/diarization."""

from __future__ import annotations

from pathlib import Path

from ..utils import extract_wav, probe, save_json


def run_extract(input_path: str | Path, workdir: str | Path) -> dict:
    workdir = Path(workdir)
    meta = probe(input_path)
    if not meta.get("has_audio"):
        raise ValueError(f"input has no audio stream: {input_path}")
    wav = workdir / "source_16k.wav"
    extract_wav(input_path, wav, sr=16000, mono=True)
    data = {"input": str(Path(input_path).resolve()), "meta": meta, "source_wav": str(wav)}
    save_json(workdir / "01_extract.json", data)
    return data
