#!/usr/bin/env bash
# DubOrchestra one-command installer (Linux / macOS / WSL)
set -euo pipefail
cd "$(dirname "$0")"

say() { printf "\n==> %s\n" "$1"; }

# 1) Python 3.10-3.12
PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "python3 not found. Install Python 3.10-3.12 first." >&2
  exit 1
fi
"$PY" - <<'EOF' || { echo "DubOrchestra needs Python 3.10-3.12 (found a different version)." >&2; exit 1; }
import sys
v = sys.version_info[:2]
raise SystemExit(0 if (3, 10) <= v <= (3, 12) else 1)
EOF

# 2) ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg not found. Install it first:" >&2
  echo "  Ubuntu/Debian: sudo apt install ffmpeg" >&2
  echo "  macOS:         brew install ffmpeg" >&2
  echo "  Windows:       winget install Gyan.FFmpeg" >&2
  exit 1
fi

say "Creating virtualenv .venv"
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q -U pip wheel

say "Detecting GPU for the right PyTorch build"
TORCH_INDEX=""
if command -v nvidia-smi >/dev/null 2>&1; then
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)"
  case "$CC" in
    5.*|6.*|7.0|7.5) TORCH_INDEX="https://download.pytorch.org/whl/cu126" ;;   # Pascal/Volta need cu126
    *)               TORCH_INDEX="https://download.pytorch.org/whl/cu128" ;;
  esac
elif [ "$(uname -s)" = "Linux" ] && ls /sys/class/drm/card*/device/vendor >/dev/null 2>&1; then
  if grep -qs 0x1002 /sys/class/drm/card*/device/vendor; then
    TORCH_INDEX="https://download.pytorch.org/whl/rocm6.4"
  elif grep -qs 0x8086 /sys/class/drm/card*/device/vendor; then
    TORCH_INDEX="https://download.pytorch.org/whl/xpu"
  fi
fi
if [ -n "$TORCH_INDEX" ]; then
  say "Installing PyTorch GPU build ($TORCH_INDEX)"
  pip install -q torch --index-url "$TORCH_INDEX" || echo "GPU torch wheel failed - will use the CPU build"
fi

say "Installing DubOrchestra + stage backends (5-15 min the first time)"
pip install -q -e ".[asr,diarize,translate,tts,draft,shots,ui]"

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "created config.yaml from config.example.yaml"
fi

say "Done."
cat <<'MSG'

Next steps:
  1) source .venv/bin/activate
  2) duborchestra                       # plug and play: opens the web UI on http://127.0.0.1:7860
     or: duborchestra run -i episode.mp4
     (before every job it auto-updates if a safe update exists and auto-installs missing deps)
  3) export HF_TOKEN=hf_xxx             # free token; accept pyannote/speaker-diarization-community-1 terms once
  4) python scripts/download_models.py  # optional: pre-fetch ~12-15 GB of weights now instead of on first job
MSG
