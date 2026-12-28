#!/usr/bin/env python3
"""DubOrchestra - one-line bootstrapper (standard library only).

Fetched and executed by the one-liner in the README, e.g.:

    python -c "import urllib.request as u;exec(u.urlopen('https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.py').read())"

What it does (idempotent - run the same line as often as you like):
  1. gets the code: git clone / git pull into the app folder (~/.duborchestra/app locally,
     /kaggle/working/duborchestra on Kaggle, /content/duborchestra on Colab), or the source
     archive when git is not installed;
  2. picks the interpreter: a private virtualenv at ~/.duborchestra/venv on a local machine
     (nothing is installed into the system Python); on Kaggle / Colab the managed environment
     of the notebook is used;
  3. pip-installs DubOrchestra (editable) - skipped on later runs unless pyproject.toml changed;
  4. hands over to `python -m duborchestra.bootstrap [args]`, which provisions the machine-aware
     stack (ffmpeg, GPU PyTorch wheel, prebuilt llama.cpp wheel, TTS, gradio ...) and starts:
         (no args)              -> web UI (browser locally, public link on Kaggle, tab on Colab)
         run <video|url> [...]  -> dub that video / YouTube link (headless)
         doctor | ui | fetch | update | langs | stages ...  -> passed straight to the CLI

Environment overrides (optional): DUBORCHESTRA_HOME (app home, default ~/.duborchestra),
DUBORCHESTRA_APP (use an existing checkout instead of cloning).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/abeeropu/duborchestra"
ZIP_URL = "https://github.com/abeeropu/duborchestra/archive/refs/heads/main.zip"
MIN_PY = (3, 10)
# cwd is dropped from sys.path before importing the package: a folder named `duborchestra` in the current
# directory (e.g. a clone of the repo root) would otherwise be imported as an empty namespace package
# instead of the installed one. Works on every Python version (no -P needed).
_NO_CWD = ("import os, sys; c = os.getcwd(); "
           "sys.path[:] = [p for p in sys.path if p not in ('', '.', c)]; ")
_BOOT = _NO_CWD + "from duborchestra.bootstrap import main; raise SystemExit(main(sys.argv[1:]))"
# clean-process import check + repair (runs before the app process imports numpy, so even a numpy that
# cannot be imported at all is repaired instead of crashing the hand-over)
_PREFLIGHT = _NO_CWD + "from duborchestra.preflight import cli; raise SystemExit(cli(sys.argv[1:]))"


def say(msg: str) -> None:
    print(f"[duborchestra] {msg}", flush=True)


def env_kind(env=None) -> str:
    env = os.environ if env is None else env
    # Kaggle first: if both ever appear, the notebook host is Kaggle
    if any(k in env for k in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE", "KAGGLE_NOTEBOOK_ID", "KAGGLE_DATA_PROXY_URL")):
        return "kaggle"
    if any(k in env for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_TPU_ADDR", "COLAB_JUPYTER_IP")):
        return "colab"
    return "local"


def home_dir(env=None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("DUBORCHESTRA_HOME") or (Path.home() / ".duborchestra")).expanduser()


def app_dir(kind: str, env=None, home: Path | None = None) -> Path:
    env = os.environ if env is None else env
    if env.get("DUBORCHESTRA_APP"):
        return Path(env["DUBORCHESTRA_APP"]).expanduser()
    if kind == "kaggle":
        return Path("/kaggle/working/duborchestra")
    if kind == "colab":
        return Path("/content/duborchestra")
    return (home or home_dir(env)) / "app"


def venv_python(venv: Path) -> Path:
    return Path(venv) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(cmd, **kw):
    kw.setdefault("encoding", "utf-8")
    kw.setdefault("errors", "replace")
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def _download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "duborchestra-quickstart"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def pyproject_hash(app: Path) -> str:
    """Fingerprint of the dependency declarations (CRLF-normalised) to skip redundant reinstalls."""
    h = hashlib.sha256()
    for name in ("pyproject.toml", "requirements.txt"):
        p = Path(app) / name
        if p.exists():
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


_AUTO = object()


def fetch_source(app: Path, log=say, git=_AUTO) -> str:
    """Clone or update the code into `app`. Returns 'git' or 'zip'. Pass git=None to force the zip path."""
    app = Path(app)
    git = shutil.which("git") if git is _AUTO else git
    if (app / ".git").exists() and git:
        r = _run([git, "-C", app, "pull", "--ff-only", "-q"])
        log("code: git pull " + ("ok" if r.returncode == 0 else "skipped (offline or local changes)"))
        return "git"
    if not git and (app / "duborchestra" / "__init__.py").exists() and (app / "pyproject.toml").exists():
        # source-archive install from an earlier run, and no git to update it: keep it instead of re-downloading
        log("code: using the existing copy (git is not installed, so it cannot auto-update)")
        return "zip"
    if app.exists():
        shutil.rmtree(app, ignore_errors=True)
    app.parent.mkdir(parents=True, exist_ok=True)
    if git:
        log(f"code: git clone {REPO}")
        r = _run([git, "clone", "-q", REPO, app])
        if r.returncode == 0:
            return "git"
        log("git clone failed - falling back to the source archive")
        if app.exists():
            shutil.rmtree(app, ignore_errors=True)
    log("code: downloading the source archive")
    tmp = Path(tempfile.mkdtemp(prefix="dub-src-"))
    try:
        zpath = tmp / "src.zip"
        _download(ZIP_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        roots = [p for p in tmp.iterdir() if p.is_dir()]
        if not roots:
            raise RuntimeError("the source archive was empty")
        shutil.move(str(roots[0]), str(app))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "zip"


def load_state(home: Path) -> dict:
    try:
        return json.loads((Path(home) / "state.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def save_state(home: Path, state: dict) -> None:
    try:
        Path(home).mkdir(parents=True, exist_ok=True)
        (Path(home) / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    except OSError:
        pass


def ensure_env(kind: str, home: Path, log=say) -> Path:
    """Interpreter that runs DubOrchestra: the current one on Kaggle/Colab, a private venv locally."""
    if kind in ("kaggle", "colab"):
        return Path(sys.executable)
    venv = Path(home) / "venv"
    vpy = venv_python(venv)
    if vpy.exists():
        return vpy
    log(f"creating a private environment: {venv}")
    venv.parent.mkdir(parents=True, exist_ok=True)
    r = _run([sys.executable, "-m", "venv", venv])
    if r.returncode != 0 or not vpy.exists():
        raise RuntimeError("could not create the virtualenv: " + (r.stderr or r.stdout or "unknown error").strip()[-300:])
    return vpy


def install(py: Path, app: Path, home: Path, log=say) -> None:
    """pip-install the package editable into `py`; skipped when nothing changed since the last run."""
    state = load_state(home)
    digest = pyproject_hash(app)
    if state.get("pip_hash") == digest:
        probe = _run([py, "-c", _NO_CWD + "import duborchestra;print(duborchestra.__version__)"])
        if probe.returncode == 0:
            log(f"code: DubOrchestra {probe.stdout.strip()} already installed")
            return
    log("installing DubOrchestra ...")
    r = _run([py, "-m", "pip", "install", "-q", "-e", app])
    if r.returncode != 0:
        tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
        raise RuntimeError("pip install failed: " + (tail[-1][:300] if tail else "unknown error"))
    state["pip_hash"] = digest
    save_state(home, state)


def main(argv=None, log=say) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if sys.version_info < MIN_PY:
        log(f"Python {MIN_PY[0]}.{MIN_PY[1]}+ is required (this is {sys.version.split()[0]}). "
            "Install a newer Python and run the same line again.")
        return 1
    kind = env_kind()
    home = home_dir()
    pinned = os.environ.get("DUBORCHESTRA_APP")
    log(f"machine: {kind} | python {sys.version.split()[0]} | home: {home}")
    try:
        if pinned:
            app = Path(pinned).expanduser().resolve()
            log(f"code: using {app} (DUBORCHESTRA_APP)")
        else:
            app = app_dir(kind, home=home)
            fetch_source(app, log)
        py = ensure_env(kind, home, log)
        install(py, app, home, log)
    except Exception as exc:  # noqa: BLE001 - one clear line instead of a traceback
        log(f"setup failed: {exc}")
        return 1
    env = os.environ.copy()
    env["DUBORCHESTRA_HOME"] = str(home)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONSAFEPATH"] = "1"                  # children too (UI jobs, update re-exec) stay immune to cwd shadowing
    if kind in ("kaggle", "colab"):
        # notebook hosts ship a preinstalled Python stack that pip can leave half-upgraded (e.g. a mixed
        # numpy -> "AttributeError: 'numpy.ufunc' object has no attribute '__qualname__'"). Check the
        # imports in a clean process and cleanly reinstall a broken library before starting the app.
        rc = subprocess.call([str(py), "-c", _PREFLIGHT, *argv], env=env)
        if rc != 0:
            log("note: some preinstalled packages look broken - the setup will try to repair or isolate them")
    return subprocess.call([str(py), "-c", _BOOT, *argv], env=env)


if __name__ == "__main__":
    sys.exit(main())
