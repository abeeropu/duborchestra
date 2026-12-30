"""One-line bootstrap: make this machine ready, then start DubOrchestra.

The repo-root `quickstart.py` (fetched and executed by the README one-liner) installs the
package and then runs `python -m duborchestra.bootstrap [args]`. This module:

    1. loads HF_TOKEN from Kaggle / Colab notebook secrets when it is not in the environment;
    2. makes sure ffmpeg + ffprobe exist (downloads a static build into <home>/tools if missing);
    3. provisions every package the planned pipeline needs - hardware-aware: GPU PyTorch wheel
       when the card is worth it, a prebuilt llama-cpp-python wheel (CUDA / Metal / CPU, no
       compiler), voxcpm or edge-tts, gradio, faster-whisper, pyannote, scenedetect; on a CUDA GPU the
       built-in lip-sync engine (MuseTalk 1.5) is installed into its own venv when none is ready yet
       (`lipsync.auto_setup`, DUBORCHESTRA_AUTO_LIPSYNC=0 turns it off);
    4. puts a `duborchestra` command on PATH (local installs);
    5. runs the CLI:
         (no args)              -> web UI (opens in your browser; public link on Kaggle/Colab)
         run <video|url> [...]  -> dub that video (a YouTube link is imported first)
         anything else          -> passed straight to the CLI (doctor, ui, fetch, update, langs ...)
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

from . import cli, deps, fetch, hardware, preflight, update
from .config import Config
from .pipeline import STAGES

# static ffmpeg builds (BtbN/FFmpeg-Builds, GPL) for machines that have no ffmpeg on PATH
FFMPEG_BUILDS = {
    ("win32", "amd64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
    ("linux", "x86_64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
    ("linux", "amd64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
    ("linux", "aarch64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz",
    ("linux", "arm64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz",
}
COMMANDS = ("ui", "run", "fetch", "update", "doctor", "lipsync-setup", "stages", "langs")
CLOUD_KEYS = {
    "colab": ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_TPU_ADDR", "COLAB_JUPYTER_IP"),
    "kaggle": ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE", "KAGGLE_NOTEBOOK_ID", "KAGGLE_DATA_PROXY_URL"),
}
DEFAULT_WORKDIRS = {"kaggle": "/kaggle/temp/work", "colab": "/content/work"}
EXPORT_DIRS = {"kaggle": "/kaggle/working/out", "colab": "/content/out"}


# ------------------------------------------------------------------ places
def env_kind(env=None) -> str:
    """'kaggle' | 'colab' | 'local' - where are we running?"""
    env = os.environ if env is None else env
    for kind in ("kaggle", "colab"):            # Kaggle first: if both ever appear, the notebook host is Kaggle
        if any(k in env for k in CLOUD_KEYS[kind]):
            return kind
    return "local"


def home_dir(env=None) -> Path:
    env = os.environ if env is None else env
    if env.get("DUBORCHESTRA_HOME"):
        return Path(env["DUBORCHESTRA_HOME"]).expanduser()
    try:
        return Path.home() / ".duborchestra"
    except RuntimeError:                       # no HOME / USERPROFILE in a stripped environment
        return Path(env.get("USERPROFILE") or env.get("HOME") or os.getcwd()) / ".duborchestra"


def default_workdir(kind: str, home) -> Path:
    if kind in DEFAULT_WORKDIRS:
        return Path(DEFAULT_WORKDIRS[kind])
    return Path(home) / "work"


def export_dir(kind: str) -> Path | None:
    """Where finished files are copied after a headless run on a notebook host (kept as output)."""
    return Path(EXPORT_DIRS[kind]) if kind in EXPORT_DIRS else None


# ------------------------------------------------------------------ cloud cache (Kaggle / Colab)
# Notebook sessions start on a brand-new machine every time, so anything under ~/.cache or ~/.duborchestra is
# wiped when the session ends. Kaggle keeps /kaggle/working when the notebook is saved ("Save Version") and
# Colab keeps Google Drive, so the model weights (+ pip wheels on Kaggle) are parked there instead: the first
# run downloads once, every later session starts with the models already on disk.
CLOUD_CACHE_NAME = "duborchestra_cache"
KAGGLE_WORKING = Path("/kaggle/working")
COLAB_DRIVE = Path("/content/drive/MyDrive")
_CLOUD_OFF = ("0", "off", "false", "no", "none")
_PIP_CACHE_MAX_GB = 4.0


def _cloud_disabled(env) -> bool:
    return str(env.get("DUBORCHESTRA_CLOUD_CACHE", "") or "").strip().lower() in _CLOUD_OFF


def cloud_cache_root(kind: str, env=None) -> Path | None:
    """Folder that survives between notebook sessions (None = no persistent place / disabled).

    Kaggle: <KAGGLE_WORKING>/duborchestra_cache (kept by "Save Version"); Colab: <Drive>/duborchestra_cache
    (only when Google Drive is mounted). DUBORCHESTRA_CLOUD_CACHE=0 turns it off, =/some/path overrides it.
    """
    env = os.environ if env is None else env
    raw = str(env.get("DUBORCHESTRA_CLOUD_CACHE", "") or "").strip()
    if raw.lower() in _CLOUD_OFF:
        return None
    if raw:
        return Path(raw).expanduser()
    if kind == "kaggle":
        return KAGGLE_WORKING / CLOUD_CACHE_NAME if KAGGLE_WORKING.is_dir() else None
    if kind == "colab":
        return COLAB_DRIVE / CLOUD_CACHE_NAME if COLAB_DRIVE.is_dir() else None
    return None


def _home_or_none() -> Path | None:
    try:
        return Path.home()
    except RuntimeError:                       # stripped environment: no HOME / USERPROFILE
        return None


def _supports_symlinks(d: Path) -> bool:
    """The HF cache keeps snapshots as symlinks to blobs; on a filesystem without symlinks it would copy
    every weight twice (Google Drive on some setups), so the persistent cache is only used where they work."""
    probe = Path(d) / f".symlink_probe_{os.getpid()}"
    target = Path(d) / f".symlink_target_{os.getpid()}"
    try:
        target.write_bytes(b"x")
        try:
            os.symlink(target.name, probe)
            return True
        finally:
            for p in (probe, target):
                try:
                    p.unlink()
                except OSError:
                    pass
    except OSError:
        return False


def _move_tree(src: Path, dst: Path) -> None:
    """Move a file or folder keeping symlinks intact (rename first, symlink-aware copy across filesystems)."""
    try:
        os.rename(src, dst)
        return
    except OSError:
        pass
    if src.is_dir() and not src.is_symlink():
        shutil.copytree(src, dst, symlinks=True)
        shutil.rmtree(src, ignore_errors=True)
        return
    shutil.copy2(src, dst, follow_symlinks=False)   # a plain file (or a symlink): copytree would fail on it
    try:
        os.unlink(src)
    except OSError:
        pass


def _adopt_cache(src: Path, dst: Path, log=print) -> None:
    """First run with the persistent cache: move an existing default cache (same session) into it."""
    try:
        if not src.is_dir():
            return
        dst.mkdir(parents=True, exist_ok=True)
        if any(dst.iterdir()):
            return
        moved = 0
        for item in src.iterdir():
            target = dst / item.name
            if not target.exists():
                _move_tree(item, target)
                moved += 1
        if moved:
            log(f"[setup] moved existing cache {src} -> {dst} (no re-download needed)")
    except Exception as exc:  # noqa: BLE001 - best effort; whatever is missing is simply downloaded again
        log(f"[setup] could not move existing cache {src} ({exc}) - it will be downloaded again")


def configure_cloud_cache(kind: str, log=print, env=None) -> Path | None:
    """Point HF / torch / app / pip caches at the notebook's persistent folder so the next session is instant.

    Variables the user already set always win; DUBORCHESTRA_CLOUD_CACHE=0 disables the whole thing.
    Returns the cache root that is in use (None on local machines / when disabled / unavailable).
    """
    env = os.environ if env is None else env
    root = cloud_cache_root(kind, env)
    if root is None:
        if kind == "colab" and not _cloud_disabled(env):
            log("[setup] tip: mount Google Drive before starting (from google.colab import drive; "
                "drive.mount('/content/drive')) and the model cache is kept for the next session")
        return None
    home = _home_or_none()
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not _supports_symlinks(root):
            log(f"[setup] cloud cache skipped: {root} does not support symlinks (the HF cache needs them)")
            return None
        legacy = {
            "HF_HOME": home / ".cache" / "huggingface" if home is not None else None,
            "TORCH_HOME": home / ".cache" / "torch" if home is not None else None,
        }
        for key, d in (("HF_HOME", root / "hf"), ("TORCH_HOME", root / "torch")):
            d.mkdir(parents=True, exist_ok=True)
            if not env.get(key):
                if legacy[key] is not None:
                    _adopt_cache(legacy[key], d, log)
                env[key] = str(d)
        home_env = env.get("DUBORCHESTRA_HOME")
        default_home = str(home / ".duborchestra") if home is not None else ""
        if not home_env or home_env == default_home:       # default home (also what quickstart passes on) -> keep it
            (root / "home").mkdir(parents=True, exist_ok=True)
            if home is not None:
                _adopt_cache(home / ".duborchestra", root / "home", log)
            env["DUBORCHESTRA_HOME"] = str(root / "home")
        pip_cache = False
        if kind == "kaggle" and str(env.get("DUBORCHESTRA_CLOUD_PIP_CACHE", "1") or "1").strip().lower() not in _CLOUD_OFF:
            (root / "pip").mkdir(parents=True, exist_ok=True)
            if not env.get("PIP_CACHE_DIR"):
                env["PIP_CACHE_DIR"] = str(root / "pip")
            pip_cache = True
    except OSError as exc:
        log(f"[setup] cloud cache unavailable ({exc}) - models are downloaded normally")
        return None
    kept = ("kept across sessions with Persistence: Files only (or press Save Version before closing)" if kind == "kaggle"
            else "kept on your Google Drive")
    log(f"[setup] cloud cache: {root} (models{' + pip wheels' if pip_cache else ''} reused next session - {kept})")
    return root


def prune_cache(directory, max_bytes: int) -> int:
    """Delete the oldest files in a cache folder until it is under max_bytes. Returns the bytes freed."""
    d = Path(directory)
    if max_bytes <= 0 or not d.is_dir():
        return 0
    files: list[tuple[float, int, Path]] = []
    total = 0
    try:
        for p in d.rglob("*"):
            if p.is_file() and not p.is_symlink():
                try:
                    st = p.stat()
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
                total += st.st_size
    except OSError:
        return 0
    if total <= max_bytes:
        return 0
    files.sort(key=lambda t: t[0])
    freed = 0
    for _, size, p in files:
        if total - freed <= max_bytes:
            break
        try:
            p.unlink()
            freed += size
        except OSError:
            pass
    return freed


# ------------------------------------------------------------------ secrets
def load_cloud_secrets(log=print, env=None) -> str | None:
    """Put HF_TOKEN into the environment from Kaggle / Colab notebook secrets. Returns its source or None."""
    env = os.environ if env is None else env
    if env.get("HF_TOKEN"):
        return "env"
    if any(k in env for k in CLOUD_KEYS["kaggle"]):
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            val = UserSecretsClient().get_secret("HF_TOKEN")
            if val:
                env["HF_TOKEN"] = str(val)
                log("[setup] HF token loaded from Kaggle secrets")
                return "kaggle"
        except Exception:  # noqa: BLE001 - not on Kaggle, or no secret named HF_TOKEN
            pass
    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get("HF_TOKEN")
        if val:
            env["HF_TOKEN"] = str(val)
            log("[setup] HF token loaded from Colab secrets")
            return "colab"
    except Exception:  # noqa: BLE001 - not on Colab
        pass
    return None


# ------------------------------------------------------------------ ffmpeg
def _is_windows(platform_name: str | None = None) -> bool:
    return (platform_name or sys.platform).lower().startswith("win")


def _exe(name: str, platform_name: str | None = None) -> str:
    return name + ".exe" if _is_windows(platform_name) else name


def ffmpeg_tools_dir(home) -> Path:
    return Path(home) / "tools" / "ffmpeg" / "bin"


def ffmpeg_build_url(platform_name: str | None = None, machine: str | None = None) -> str | None:
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        plat = "win32"
    if machine is None:
        if plat == "win32":
            # the host may not be Windows (tests / cross-platform callers): pick the machine for the
            # REQUESTED platform, never the host's uname (which says "x86_64", not "amd64", on Linux)
            import platform as _platform

            m = (os.environ.get("PROCESSOR_ARCHITECTURE") or _platform.machine() or "amd64").lower()
            machine = {"x86_64": "amd64", "x64": "amd64", "aarch64": "arm64"}.get(m, m) or "amd64"
        elif hasattr(os, "uname"):
            machine = os.uname().machine
        else:
            import platform as _platform

            machine = _platform.machine()
    return FFMPEG_BUILDS.get((plat, (machine or "").lower()))


def _download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "duborchestra-quickstart"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def _prepend_path(d: Path) -> None:
    cur = os.environ.get("PATH", "")
    if str(d) not in cur.split(os.pathsep):
        os.environ["PATH"] = str(d) + os.pathsep + cur


def _extract_binaries(archive: Path, tools: Path, names: tuple[str, ...]) -> None:
    """Copy just ffmpeg/ffprobe out of a static-build archive (zip or tar.xz) into `tools`."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                base = Path(member).name
                if base in names and not member.endswith("/"):
                    with z.open(member) as src, open(tools / base, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    else:
        with tarfile.open(archive, "r:xz") as t:
            for m in t.getmembers():
                base = Path(m.name).name
                if m.isfile() and base in names:
                    src = t.extractfile(m)
                    if src is not None:
                        with src, open(tools / base, "wb") as dst:
                            shutil.copyfileobj(src, dst)
    for n in names:
        p = tools / n
        if p.exists():
            try:
                p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            except OSError:
                pass


def ensure_ffmpeg(home, log=print, downloader=None, platform_name: str | None = None) -> str | None:
    """Make ffmpeg + ffprobe available. Returns the directory to keep on PATH, or None when nothing to do."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return None
    tools = ffmpeg_tools_dir(home)
    names = (_exe("ffmpeg", platform_name), _exe("ffprobe", platform_name))
    if all((tools / n).exists() for n in names):
        _prepend_path(tools)
        return str(tools)
    url = ffmpeg_build_url(platform_name)
    if not url:
        log("[setup] ffmpeg not found - install it once (macOS: brew install ffmpeg | Linux: sudo apt install ffmpeg | "
            "Windows: winget install Gyan.FFmpeg) and run the line again")
        return None
    log("[setup] ffmpeg not found - downloading a static build (~120 MB, once)...")
    tmp = Path(tempfile.mkdtemp(prefix="dub-ffmpeg-"))
    try:
        tools.mkdir(parents=True, exist_ok=True)
        arc = tmp / ("ffmpeg.zip" if url.endswith(".zip") else "ffmpeg.tar.xz")
        (downloader or _download)(url, arc)
        _extract_binaries(arc, tools, names)
        if not all((tools / n).exists() for n in names):
            raise RuntimeError("archive did not contain ffmpeg/ffprobe")
        _prepend_path(tools)
        log(f"[setup] ffmpeg ready: {tools}")
        return str(tools)
    except Exception as exc:  # noqa: BLE001
        log(f"[setup] ffmpeg download failed ({exc}) - install ffmpeg manually and run the line again")
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ PATH / shim
def merge_path(existing: str, entry: str, sep: str = os.pathsep, case_insensitive: bool | None = None) -> str:
    """Append `entry` to a PATH-like string unless it is already there (pure)."""
    if case_insensitive is None:
        case_insensitive = os.name == "nt"
    existing = existing or ""

    def norm(s: str) -> str:
        s = s.strip().strip('"').rstrip("\\/")
        return s.lower() if case_insensitive else s

    parts = [p for p in existing.split(sep) if p]
    if any(norm(p) == norm(entry) for p in parts):
        return existing
    return (existing + sep + entry) if existing else entry


def _add_windows_path(entry: str, log=print, env=None) -> bool:
    env = os.environ if env is None else env
    if any(p.strip('"').rstrip("\\/").lower() == entry.rstrip("\\/").lower()
           for p in env.get("PATH", "").split(os.pathsep) if p):
        return False
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE)
        try:
            cur, typ = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            cur, typ = "", winreg.REG_EXPAND_SZ
        new = merge_path(cur, entry, sep=";", case_insensitive=True)
        if new != cur:
            winreg.SetValueEx(key, "Path", 0, typ, new)
            try:
                import ctypes

                ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 5000, None)
            except Exception:  # noqa: BLE001 - the registry value is written; new terminals pick it up anyway
                pass
        winreg.CloseKey(key)
        if new != cur:
            log(f"[setup] added {entry} to your user PATH (open a new terminal to use `duborchestra`)")
            return True
        return False
    except Exception as exc:  # noqa: BLE001 - never break the launch because of PATH
        log(f"[setup] could not update PATH ({exc}) - run `{entry}\\duborchestra` directly")
        return False


def add_to_path(bin_dir, log=print, platform_name: str | None = None, env=None) -> bool:
    """Persist <bin_dir> on the user PATH (Windows: HKCU\\Environment; POSIX: shell rc file). Best effort."""
    plat = (platform_name or sys.platform).lower()
    env = os.environ if env is None else env
    entry = str(bin_dir)
    if plat.startswith("win"):
        return _add_windows_path(entry, log, env)
    if any(p.rstrip("/") == entry.rstrip("/") for p in env.get("PATH", "").split(os.pathsep) if p):
        return False
    home = Path(env.get("HOME") or str(Path.home()))
    line = f'export PATH="{entry}:$PATH"  # duborchestra'
    rc_files = [home / n for n in (".bashrc", ".zshrc", ".profile") if (home / n).exists()]
    if not rc_files:
        rc_files = [home / (".zshrc" if plat == "darwin" else ".bashrc")]
    touched = False
    for rc in rc_files:
        try:
            txt = rc.read_text(encoding="utf-8", errors="ignore") if rc.exists() else ""
            if "# duborchestra" not in txt:
                sep = "\n" if txt and not txt.endswith("\n") else ""
                rc.write_text(txt + sep + line + "\n", encoding="utf-8")
            touched = True
        except OSError:
            pass
    if touched:
        log(f"[setup] added {entry} to PATH (open a new terminal to use `duborchestra`)")
    return touched


def install_shim(home, log=print, platform_name: str | None = None, python_exe: str | None = None) -> Path:
    """Write the `duborchestra` launcher into <home>/bin and put that directory on PATH (best effort).

    The launcher runs a tiny script next to it (not `-m duborchestra`): with a script, sys.path[0] is the
    bin folder, so a `duborchestra` folder in the user's current directory can never shadow the package.
    """
    bin_dir = Path(home) / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py = python_exe or sys.executable
    launcher = bin_dir / "_duborchestra.py"
    launcher.write_text(
        "import sys\n"
        "from duborchestra.bootstrap import main\n"
        "if __name__ == '__main__':\n"
        "    sys.exit(main(sys.argv[1:]))\n",
        encoding="utf-8")
    if (platform_name or sys.platform).lower().startswith("win"):
        shim = bin_dir / "duborchestra.cmd"
        shim.write_text(f'@"{py}" "{launcher}" %*\r\n', encoding="utf-8")
    else:
        shim = bin_dir / "duborchestra"
        shim.write_text(f'#!/bin/sh\nexec "{py}" "{launcher}" "$@"\n', encoding="utf-8")
        try:
            shim.chmod(0o755)
        except OSError:
            pass
    add_to_path(bin_dir, log=log, platform_name=platform_name)
    return shim


# ------------------------------------------------------------------ provisioning
def provision(cfg=None, log=print, runner=None, info=None, stages=None) -> dict:
    """pip-install everything the planned pipeline needs. Never raises; returns a summary dict."""
    cfg = cfg if cfg is not None else Config.load(None)
    res = deps.ensure(cfg, list(stages or (["ui"] + list(STAGES))), log=log, runner=runner, info=info)
    prof = hardware.describe(hardware.resolve(cfg))
    return {"summary": res, "profile": prof}


# ------------------------------------------------------------------ preflight / self-heal
# Import verification + clean self-heal lives in duborchestra.preflight (stdlib only) so it can
# also run in a clean process before the app process imports numpy (see quickstart.py).

_BOOT_CHILD = ("import os, sys; c = os.getcwd(); "
               "sys.path[:] = [p for p in sys.path if p not in ('', '.', c)]; "
               "from duborchestra.bootstrap import main; raise SystemExit(main(sys.argv[1:]))")


def _venv_python(venv: Path) -> Path:
    return Path(venv) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def fallback_venv(home, argv, log=print) -> int:
    """The notebook's system Python packages are broken beyond repair: run from a private venv."""
    venv = Path(home) / "venv"
    vpy = _venv_python(venv)
    app = Path(__file__).resolve().parents[1]
    if not (app / "pyproject.toml").exists():
        log(f"[setup] cannot locate the source folder to install from ({app})")
        return 1
    if not vpy.exists():
        log(f"[setup] creating a private environment: {venv}")
        try:
            r = subprocess.run([sys.executable, "-m", "venv", str(venv)], capture_output=True, text=True, timeout=600)
        except Exception as exc:  # noqa: BLE001
            log(f"[setup] could not create a virtualenv: {exc}")
            return 1
        if r.returncode != 0 or not vpy.exists():
            tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
            log("[setup] could not create a virtualenv: " + (tail[-1][:200] if tail else "unknown error"))
            return 1
    log("[setup] installing DubOrchestra into the private environment ...")
    try:
        r = subprocess.run([str(vpy), "-m", "pip", "install", "-q", "-e", str(app)],
                           capture_output=True, text=True, timeout=1800)
    except Exception as exc:  # noqa: BLE001
        log(f"[setup] install into the private environment failed: {exc}")
        return 1
    if r.returncode != 0:
        tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
        log("[setup] install into the private environment failed: " + (tail[-1][:240] if tail else "unknown error"))
        return 1
    env = os.environ.copy()
    env["DUBORCHESTRA_HOME"] = str(home)
    env["DUBORCHESTRA_IN_VENV"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    return subprocess.call([str(vpy), "-c", _BOOT_CHILD, *argv], env=env)


# ------------------------------------------------------------------ argv mapping
def _looks_like_input(s: str, cwd: str | None = None) -> bool:
    if re.match(r"^https?://", s or "", flags=re.I):
        return True
    p = Path(s).expanduser()
    if not p.is_absolute() and cwd:
        p = Path(cwd) / p
    return p.exists()


def resolve_argv(argv, cwd: str | None = None) -> list[str]:
    """Map the friendly one-liner arguments onto the real CLI.

    []                         -> ["ui"]
    ["run", "ep.mp4", ...]     -> ["run", "--input", "ep.mp4", ...]
    ["ep.mp4"] / ["<url>"]     -> ["run", "--input", <that>]
    anything else              -> unchanged (doctor, ui --port 8080, fetch <url>, update, langs, --version ...)
    """
    args = list(argv or [])
    if not args:
        return ["ui"]
    first = args[0]
    if first in COMMANDS or first.startswith("-"):
        if first == "run" and len(args) >= 2 and not args[1].startswith("-") \
                and "--input" not in args and "-i" not in args:
            return ["run", "--input", args[1]] + args[2:]
        return args
    if _looks_like_input(first, cwd):
        return ["run", "--input", first] + args[1:]
    return args


def _opt(argv, names) -> str | None:
    """Value of an option like --config X / --config=X, or None."""
    for i, a in enumerate(argv):
        if a in names and i + 1 < len(argv):
            return argv[i + 1]
        for n in names:
            if n.startswith("--") and a.startswith(n + "="):
                return a.split("=", 1)[1]
    return None


def _input_of(argv) -> str | None:
    if argv[:1] != ["run"]:
        return None
    return _opt(argv, ("--input", "-i"))


def _replace_input(argv, new_input: str) -> list[str]:
    out = list(argv)
    for i, a in enumerate(out):
        if a in ("--input", "-i") and i + 1 < len(out):
            out[i + 1] = new_input
            return out
        if a.startswith("--input="):
            out[i] = "--input=" + new_input
            return out
    return out


def export_outputs(workdir, dest, names=("final.mp4", "dub.srt", "timing_report.json")) -> list[Path]:
    """Copy the finished render files into `dest` (notebook output folder). Returns the copied paths."""
    src = Path(workdir) / "09_render"
    dest = Path(dest)
    if not src.exists():
        return []
    copied: list[Path] = []
    try:
        dest.mkdir(parents=True, exist_ok=True)
        for n in names:
            f = src / n
            if f.exists():
                shutil.copy2(f, dest / n)
                copied.append(dest / n)
    except OSError:
        pass
    return copied


# ------------------------------------------------------------------ main
def _can_prompt() -> bool:
    """Ask for the HF token only once, only on an interactive local terminal (never on notebooks / CI)."""
    if os.environ.get("DUBORCHESTRA_NO_PROMPT") or os.environ.get("DUBORCHESTRA_PROMPT_DONE"):
        return False
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except Exception:  # noqa: BLE001
        return False


def main(argv=None, log=print) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("PYTHONSAFEPATH", "1")     # child `python -m duborchestra ...` jobs ignore cwd (3.11+)
    kind = env_kind()
    log("")
    log("DubOrchestra - one-line setup")
    cloud_root = configure_cloud_cache(kind, log=log)   # sets DUBORCHESTRA_HOME / HF_HOME / TORCH_HOME / PIP_CACHE_DIR
    home = home_dir()
    log(f"[setup] machine: {kind} | python {sys.version.split()[0]} | home: {home}")

    load_cloud_secrets(log)
    if not os.environ.get("HF_TOKEN"):
        from . import hftoken

        saved = hftoken.load_token()                 # saved earlier by `duborchestra token` or the web UI token box
        if saved:
            os.environ["HF_TOKEN"] = saved
            log(f"[setup] HF token loaded from {hftoken.token_path()} ({hftoken.mask(saved)})")
        elif kind == "local" and _can_prompt():
            log("[setup] Optional: a free Hugging Face token unlocks pyannote community-1 as a second diarizer "
                "(strongest above 8 speakers); the default diarizer (NVIDIA Nemotron 3) needs no token.")
            log("[setup]   1) accept the terms: https://huggingface.co/pyannote/speaker-diarization-community-1")
            log("[setup]   2) create a Read token: https://huggingface.co/settings/tokens")
            try:
                ans = input("[setup] paste the token here (or press Enter to skip - the token-free diarizer is used): ").strip()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            os.environ["DUBORCHESTRA_PROMPT_DONE"] = "1"
            if ans:
                res = hftoken.check_token(ans)
                if res.get("ok") or res.get("unverified"):
                    try:
                        hftoken.save_token(ans)
                        log(f"[setup] {res['message']}")
                    except ValueError as exc:
                        log(f"[setup] {exc} - continuing without a token (token-free diarizer)")
                else:
                    log(f"[setup] {res['message']} - continuing without a token (token-free diarizer)")
    if not os.environ.get("HF_TOKEN"):
        log("[setup] note: HF_TOKEN is not set - the default diarizer (NVIDIA Nemotron 3, token-free) works without one; "
            "a free token adds pyannote community-1 as the fallback (strongest above 8 speakers): paste it in the web "
            "UI ('Hugging Face token' box) or run `duborchestra token hf_...` (accept "
            "https://huggingface.co/pyannote/speaker-diarization-community-1, create a Read token at "
            "https://huggingface.co/settings/tokens)")

    if not os.environ.get("DUBORCHESTRA_WORKDIR"):
        os.environ["DUBORCHESTRA_WORKDIR"] = str(default_workdir(kind, home))

    ensure_ffmpeg(home, log)

    cfg = cli._load_cfg(SimpleNamespace(config=_opt(argv, ("--config", "-c")), workdir=_opt(argv, ("--workdir", "-w"))))
    workdir = Path(cfg.get("workdir", "work"))
    if not workdir.is_absolute():
        workdir = update.project_root() / workdir
    cfg.set("workdir", str(workdir))

    argv2 = resolve_argv(argv)
    fetch_only = argv2[:1] == ["fetch"]
    if fetch_only:
        # A link import only needs the downloader (yt-dlp, installed by fetch itself). Skip provisioning and
        # the import self-heal: pip-installing pipeline packages (torch, CUDA wheels, llama.cpp) or repairing
        # numpy from an import child would modify the environment it was started from - possibly a live UI.
        log("[setup] fetch: downloader only - pipeline packages are left untouched")
    else:
        res = provision(cfg, log=log)
        s = res["summary"]
        log(f"[setup] plan: {res['profile']}")
        if kind in ("kaggle", "colab") and "no GPU" in str(res["profile"]):
            how = ("open the right sidebar (Session options) -> Accelerator -> GPU T4 x2"
                   if kind == "kaggle" else "open Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU")
            log(f"[setup] tip: this {kind.capitalize()} session has no GPU - {how}, restart the session and "
                "run the cell again (much faster)")
        if s.get("installed"):
            log(f"[setup] installed: {', '.join(s['installed'])}")
        if s.get("failed"):
            log(f"[setup] WARNING: could not install {', '.join(s['failed'])} - the job will retry before it starts")
        if cloud_root is not None and os.environ.get("PIP_CACHE_DIR") == str(cloud_root / "pip"):
            freed = prune_cache(cloud_root / "pip", int(_PIP_CACHE_MAX_GB * 1e9))
            if freed:
                log(f"[setup] pip wheel cache trimmed to {_PIP_CACHE_MAX_GB:.0f} GB ({freed / 1e9:.1f} GB freed)")

        prov_round = int(os.environ.get("DUBORCHESTRA_PROVISION_ROUND", "0") or 0)
        if s.get("installed") and prov_round < 2:
            # pip may have replaced numpy/pandas/torch on disk while THIS process already imported the old
            # build (bootstrap -> cli -> pipeline -> speakers -> numpy). Old compiled core + new .py files
            # is what breaks `import gradio` with "'numpy.ufunc' object has no attribute '__qualname__'".
            # Never run the app in a process that loaded a library pip just replaced: start clean.
            log("[setup] restarting in a fresh interpreter (packages were installed)")
            env = os.environ.copy()
            env["DUBORCHESTRA_PROVISION_ROUND"] = str(prov_round + 1)
            env["PYTHONSAFEPATH"] = "1"
            return subprocess.call([sys.executable, "-c", _BOOT_CHILD, *argv], env=env)

    healed: list[str] = []
    if fetch_only:
        ok, err = True, ""                 # never reinstall packages from an import child (see above)
    else:
        ok, err = preflight.heal(sys.executable, preflight.modules_for(argv2), log=log, healed=healed)
    round_no = int(os.environ.get("DUBORCHESTRA_HEAL_ROUND", "0") or 0)
    if ok and healed and round_no < 3:
        # a library was replaced on disk; this process already imported the old numpy -> start clean
        log(f"[setup] restarting in a fresh interpreter (repaired: {', '.join(healed)})")
        env = os.environ.copy()
        env["DUBORCHESTRA_HEAL_ROUND"] = str(round_no + 1)
        env["PYTHONSAFEPATH"] = "1"
        return subprocess.call([sys.executable, "-c", _BOOT_CHILD, *argv], env=env)
    if not ok:
        tail = ((err or "").strip().splitlines() or ["unknown error"])[-1][:240]
        log(f"[setup] WARNING: a package is broken in this Python environment ({tail}) and could not be repaired")
        if kind in ("kaggle", "colab") and not os.environ.get("DUBORCHESTRA_IN_VENV"):
            log("[setup] switching to a private environment (isolated from the preinstalled packages) ...")
            return fallback_venv(home, argv, log=log)

    if argv2[:1] in (["ui"], ["run"]) and not os.environ.get("DUBORCHESTRA_LIPSYNC_AUTO_DONE"):
        # One-line setup wires lip-sync on its own: when the GPU plan picks a built-in engine (MuseTalk 1.5 on
        # 6-16 GB, 24 GB cards too) and none is installed yet, install it into an isolated venv (Kaggle/Colab:
        # /kaggle/temp/engines or /content/engines) and save lipsync.repo_dir + lipsync.python. Never fatal.
        os.environ["DUBORCHESTRA_LIPSYNC_AUTO_DONE"] = "1"
        try:
            from . import lipsync_setup
            lipsync_setup.auto_setup(cfg, kind=kind, config_path=_opt(argv, ("--config", "-c")), log=log)
        except Exception as exc:  # noqa: BLE001 - lip-sync is optional; the launch must go on
            log(f"[setup] lip-sync auto-install skipped ({exc})")

    if kind == "local" and sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        try:
            install_shim(home, log)
        except Exception as exc:  # noqa: BLE001
            log(f"[setup] could not create the `duborchestra` command ({exc})")

    inp = _input_of(argv2)
    if inp and re.match(r"^https?://", inp, flags=re.I):
        log(f"[setup] importing {inp} ...")
        got = fetch.fetch(inp, workdir, log=log, max_height=int(cfg.get("import.max_height", 0) or 0))
        if not got.get("ok"):
            log(f"[setup] could not import that link: {got.get('error')}")
            return 1
        argv2 = _replace_input(argv2, str(got["path"]))

    log(f"[setup] starting: duborchestra {' '.join(argv2)}")
    rc = cli.main(argv2)
    if argv2[:1] == ["run"] and rc == 0:
        dest = export_dir(kind)
        if dest is not None:
            for p in export_outputs(workdir, dest):
                log(f"[setup] saved {p}")
        else:
            log(f"[setup] result: {workdir / '09_render' / 'final.mp4'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
