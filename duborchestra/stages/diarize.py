"""Stage 3: diarize - who spoke when.

Two backends:
  * pyannote (default when a Hugging Face token is available): pyannote/speaker-diarization-community-1,
    the most accurate open diarizer. The weights are gated on Hugging Face, so it needs HF_TOKEN
    (free account + accept the license) - see README 'Hugging Face token'.
  * sherpa (token-free): sherpa-onnx ONNX diarization (pyannote segmentation-3.0 + NeMo TitaNet
    embeddings + agglomerative clustering). Models come from GitHub releases - no account, no token,
    downloaded once into <home>/models/sherpa. Used automatically when no HF_TOKEN is set, or with
    `diarize.backend: sherpa`.
If the pyannote backend fails for any reason (no token, gated model, download error) the stage
falls back to sherpa, so a job never dies on the diarizer.
"""

from __future__ import annotations

import os
from pathlib import Path

from .. import deps, sherpa_diarize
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


def _run_pyannote(wav_path: str | Path, cfg) -> list[dict]:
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
    return turns


def run_diarize(wav_path: str | Path, cfg, out_path: str | Path, log=print) -> dict:
    backend = deps.diarize_backend(cfg)
    used = backend
    turns = None
    if backend == "pyannote":
        try:
            turns = _run_pyannote(wav_path, cfg)
        except Exception as exc:  # noqa: BLE001 - never let the diarizer kill the job
            first = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:160]
            log(f"[diarize] pyannote backend unavailable ({type(exc).__name__}: {first}) - "
                f"using the token-free sherpa-onnx backend instead")
            turns = None
    if turns is None:
        used = "sherpa"
        turns = sherpa_diarize.diarize(wav_path, cfg, log=log)
    data = {"turns": turns, "backend": used}
    save_json(out_path, data)
    return data
