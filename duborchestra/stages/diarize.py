"""Stage 3: diarize - who spoke when.

Three backends, best first:
  * nemotron (default, token-free): NVIDIA Nemotron 3 Diarization on ONNX Runtime - the most accurate
    open diarizer for up to 8 speakers (see nemotron_diarize.py). No account, no token; the 398 MB
    ONNX export is downloaded once into <home>/models/nemotron3.
  * pyannote (with a Hugging Face token): pyannote/speaker-diarization-community-1. The weights are
    gated on Hugging Face, so it needs HF_TOKEN (free account + accept the license) - see README
    'Hugging Face token'. Strongest option for more than 8 speakers.
  * sherpa (token-free fallback): sherpa-onnx ONNX diarization (pyannote segmentation-3.0 + NeMo
    TitaNet embeddings + agglomerative clustering), models from GitHub releases.
Fallback chain: nemotron -> pyannote (only when a token is available) -> sherpa, so a job never dies
on the diarizer. `diarize.backend`: auto (default) = nemotron; "nemotron" / "pyannote" / "sherpa"
force one backend (sherpa still falls back to nothing else, pyannote falls back to sherpa).
"""

from __future__ import annotations

import os
from pathlib import Path

from .. import deps, nemotron_diarize, sherpa_diarize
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


def _has_token(cfg) -> bool:
    return bool(str(cfg.get("diarize.hf_token") or os.environ.get("HF_TOKEN") or "").strip())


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
    if backend == "nemotron":
        # pyannote community-1 is the second choice, but its weights are gated: without a token skip it
        order = ["nemotron", "pyannote", "sherpa"] if _has_token(cfg) else ["nemotron", "sherpa"]
    elif backend == "pyannote":
        order = ["pyannote", "sherpa"]
    else:
        order = ["sherpa"]
    runners = {
        "nemotron": lambda: nemotron_diarize.diarize(wav_path, cfg, log=log),
        "pyannote": lambda: _run_pyannote(wav_path, cfg),
        "sherpa": lambda: sherpa_diarize.diarize(wav_path, cfg, log=log),
    }
    errors: list[str] = []
    turns = None
    used = None
    for i, name in enumerate(order):
        try:
            turns = runners[name]()
            used = name
            break
        except Exception as exc:  # noqa: BLE001 - never let one diarizer kill the job
            first = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:160]
            errors.append(f"{name}: {type(exc).__name__}: {first}")
            if i == len(order) - 1:
                raise RuntimeError("all diarizer backends failed - " + " | ".join(errors)) from exc
            nxt = order[i + 1]
            if name == "pyannote" or nxt == "sherpa":
                log(f"[diarize] {name} backend unavailable ({type(exc).__name__}: {first}) - "
                    f"using the token-free sherpa-onnx backend instead")
            else:
                log(f"[diarize] {name} backend unavailable ({type(exc).__name__}: {first}) - "
                    f"trying the {nxt} backend instead")
    data = {"turns": turns, "backend": used}
    save_json(out_path, data)
    return data
