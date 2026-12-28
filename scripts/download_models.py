#!/usr/bin/env python
"""Pre-fetch DubOrchestra model weights into the Hugging Face cache.

    python scripts/download_models.py                      # everything
    python scripts/download_models.py --only hy-mt3 voxcpm2
    python scripts/download_models.py --check              # show what is already cached

After this, `duborchestra run` works fully offline.
"""

from __future__ import annotations

import argparse
import os
import sys

TARGETS = {
    "whisper": "faster-whisper large-v3-turbo (ASR, ~1.6 GB)",
    "hy-mt3": "tencent/Hy-MT3-7B-GGUF Q4_K_M (translation, ~5.1 GB)",
    "voxcpm2": "openbmb/VoxCPM2 (voice cloning, ~4-5 GB)",
    "nemotron": "NVIDIA Nemotron 3 Diarization ONNX (default diarizer, token-free, ~398 MB)",
    "sherpa": "sherpa-onnx diarization + TitaNet embedding (token-free fallback, ~46 MB, GitHub releases)",
    "pyannote": "pyannote/speaker-diarization-community-1 (optional second diarizer, ~30 MB, gated - needs HF_TOKEN)",
    "embedding": "pyannote/embedding (same voice across the chunks of a long video, ~30 MB, needs HF_TOKEN)",
}
PYANNOTE_URL = "https://huggingface.co/pyannote/speaker-diarization-community-1"
WHISPER_REPOS = (
    "Systran/faster-whisper-large-v3-turbo",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "deepdml/faster-whisper-large-v3-turbo-ct2",
)


def cache_report() -> None:
    try:
        from huggingface_hub import scan_cache_dir
    except Exception as exc:  # noqa: BLE001
        print("huggingface_hub not installed:", exc)
        return
    repos = {r.repo_id: r.size_on_disk for r in scan_cache_dir().repos}
    print(f"{len(repos)} repo(s) in the Hugging Face cache:")
    for repo, size in sorted(repos.items(), key=lambda kv: -kv[1]):
        print(f"  {size / 1e9:7.2f} GB  {repo}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-fetch DubOrchestra model weights")
    ap.add_argument("--only", nargs="*", choices=list(TARGETS), default=None)
    ap.add_argument("--check", action="store_true", help="only show what is already cached")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--gguf", default="*Q4_K_M*.gguf")
    ap.add_argument("--voxcpm-model", default="openbmb/VoxCPM2")
    args = ap.parse_args()

    if args.check:
        cache_report()
        return 0

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    ok, failed = [], []

    for name in (args.only or list(TARGETS)):
        print(f"\n== {name}: {TARGETS[name]}")
        try:
            if name == "whisper":
                from faster_whisper.utils import download_model

                path = download_model(args.whisper_model)
            elif name == "hy-mt3":
                from huggingface_hub import snapshot_download

                path = snapshot_download("tencent/Hy-MT3-7B-GGUF", allow_patterns=[args.gguf])
            elif name == "voxcpm2":
                from huggingface_hub import snapshot_download

                path = snapshot_download(args.voxcpm_model)
            elif name == "embedding":
                from huggingface_hub import snapshot_download

                path = snapshot_download("pyannote/embedding", token=token or None)
            elif name == "nemotron":
                from duborchestra.config import Config
                from duborchestra.nemotron_diarize import ensure_models

                path = str(ensure_models(Config(), log=print).parent)
            elif name == "sherpa":
                from duborchestra.config import Config
                from duborchestra.sherpa_diarize import ensure_models

                paths = ensure_models(Config(), log=print)
                path = str(paths["segmentation"].parent)
            else:
                if not token:
                    raise RuntimeError(
                        "HF_TOKEN not set — accept the terms at " + PYANNOTE_URL + " then export HF_TOKEN=hf_xxx"
                    )
                from huggingface_hub import snapshot_download

                path = snapshot_download("pyannote/speaker-diarization-community-1", token=token)
            print("   cached at:", path)
            ok.append(name)
        except Exception as exc:  # noqa: BLE001 - report and continue with the other targets
            print("   FAILED:", exc)
            if name == "pyannote":
                print("   hint: accept the model terms at", PYANNOTE_URL, "and set HF_TOKEN.")
            elif name == "nemotron":
                print("   hint: token-free download from https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX")
            elif name == "embedding":
                print("   hint: optional - long videos then fall back to per-piece speaker ids (cloning still works)")
            failed.append(name)

    print("\nDone. ok:", ok, "| failed:", failed)
    if failed:
        print("Re-run with --only <name> once the issue is fixed.")
    print("\nCache overview:")
    cache_report()
    print("\nTip: with all weights cached, `duborchestra run` needs no network at all.")
    return 0 if ok or not failed else 1


if __name__ == "__main__":
    sys.exit(main())
