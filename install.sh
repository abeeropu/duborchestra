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
  2) export HF_TOKEN=hf_xxx                # free token; accept pyannote/speaker-diarization-community-1 terms once
  3) python scripts/download_models.py     # pre-fetch ~12-15 GB of weights (optional, recommended)
  4) duborchestra run -i episode.mp4 -c config.yaml
     or: duborchestra ui -c config.yaml    # browser UI at http://127.0.0.1:7860
MSG
