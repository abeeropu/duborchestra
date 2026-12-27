#!/bin/sh
# DubOrchestra - one-line launcher for Linux / macOS / WSL / Kaggle / Colab.
#
#   curl -fsSL https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.sh | sh -s -- run episode.mp4
#
# It downloads quickstart.py (the Python bootstrapper), which installs DubOrchestra and starts it:
# no arguments = the web UI (browser locally, public link on Kaggle, tab on Colab).
set -eu

URL="${DUBORCHESTRA_QUICKSTART_URL:-https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.py}"

# first interpreter (PYTHON=... override, then the usual names) that is Python 3.10+
find_python() {
  for c in "${PYTHON:-}" python3.13 python3.12 python3.11 python3.10 python3 python; do
    [ -n "$c" ] || continue
    if command -v "$c" >/dev/null 2>&1 \
        && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      printf '%s\n' "$c"
      return 0
    fi
  done
  return 1
}

PY="$(find_python || true)"

if [ -z "$PY" ]; then
  echo "[duborchestra] Python 3.10+ not found - trying to install it..."
  if command -v apt-get >/dev/null 2>&1; then
    (sudo -n apt-get update -qq && sudo -n apt-get install -y -qq python3 python3-venv) || true
  elif command -v dnf >/dev/null 2>&1; then
    sudo -n dnf install -y -q python3 || true
  elif command -v brew >/dev/null 2>&1; then
    brew install python || true
  fi
  PY="$(find_python || true)"
fi

if [ -z "$PY" ]; then
  echo "[duborchestra] Python 3.10+ is required. Install it from https://www.python.org/downloads/ and run this line again."
  exit 1
fi

TMP="${TMPDIR:-/tmp}/duborchestra-quickstart-$$.py"
if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$URL" -o "$TMP" || { echo "[duborchestra] download failed - check your internet connection"; exit 1; }
elif command -v wget >/dev/null 2>&1; then
  wget -qO "$TMP" "$URL" || { echo "[duborchestra] download failed - check your internet connection"; exit 1; }
else
  "$PY" -c "import sys,urllib.request;urllib.request.urlretrieve(sys.argv[1],sys.argv[2])" "$URL" "$TMP" || { echo "[duborchestra] download failed - check your internet connection"; exit 1; }
fi

exec "$PY" "$TMP" "$@"
