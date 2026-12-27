"""Stage 3: diarize — pyannote.audio speaker diarization (who spoke when)."""

from __future__ import annotations

import os
from pathlib import Path

from ..utils import save_json


def _load_pipeline(cfg):
    from pyannote.audio import Pipeline

    token = cfg.get("diarize.hf_token") or os.environ.get("HF_TOKEN")
    model = cfg.get("diarize.model", "pyannote/speaker-diarization-community-1")
    try:
        return Pipeline.from_pretrained(model, token=token)  # pyannote.audio >= 4
    except TypeError:
        return Pipeline.from_pretrained(model, use_auth_token=token)  # pyannote.audio 3.x


def _torch_device_name(cfg) -> str:
    """Which PyTorch device the diarizer should use: cuda | xpu | mps | cpu."""
    want = str(cfg.get("diarize.device", cfg.get("device", "cpu")) or "cpu").strip().lower()
    return want if want in ("cuda", "xpu", "mps") else "cpu"


def run_diarize(wav_path: str | Path, cfg, out_path: str | Path) -> dict:
    pipe = _load_pipeline(cfg)
    want = _torch_device_name(cfg)
    if want != "cpu":
        try:
            import torch

            ok = {"cuda": torch.cuda.is_available,
                  "xpu": getattr(getattr(torch, "xpu", None), "is_available", lambda: False),
                  "mps": getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)}[want]()
            if ok:
                pipe.to(torch.device(want))
        except Exception:  # noqa: BLE001 - unsupported op / missing backend -> stay on CPU
            pass
    kwargs = {}
    n = cfg.get("diarize.num_speakers")
    if n:
        kwargs["num_speakers"] = int(n)
    output = pipe(str(wav_path), **kwargs)

    # pyannote 4.x returns a DiarizeOutput with .speaker_diarization (overlap-aware);
    # 3.x returns an Annotation directly.
    ann = getattr(output, "speaker_diarization", output)
    turns = []
    for turn, _track, label in ann.itertracks(yield_label=True):
        turns.append({"start": float(turn.start), "end": float(turn.end), "speaker": str(label)})
    turns.sort(key=lambda t: (t["start"], t["end"]))
    data = {"turns": turns}
    save_json(out_path, data)
    return data
