"""One-command setup for the built-in lip-sync engine (MuseTalk 1.5) on a real GPU card.

`duborchestra lipsync-setup` does what the manual MuseTalk install does, in one go and without
touching DubOrchestra's own environment:

  1. clones https://github.com/TMElyralab/MuseTalk (git clone --depth 1) into <engines>/MuseTalk
  2. creates an isolated Python 3.10 virtualenv there (uv, or a local python3.10)
  3. installs the engine's packages INTO THAT VENV: torch 2.0.1+cu118, the inference requirements
     (no tensorflow/gradio training extras), and the OpenMMLab pose stack (mmengine, mmcv 2.0.1,
     mmdet 3.1.0, mmpose 1.1.0) that MuseTalk uses for face landmarks
  4. downloads the weights from Hugging Face / pytorch.org / Google Drive into <repo>/models
     (skipping files that are already there)
  5. verifies the imports and writes `lipsync.repo_dir` + `lipsync.python` into config.yaml

Every step is resumable: an existing checkout, weights or finished venv are reused. The engine is
never imported into DubOrchestra's process; `lipsync.python` points at the venv interpreter.

The one-line setup calls `auto_setup()` on every `ui` / `run` launch: when the GPU plan picks MuseTalk and
no engine is ready yet (and `lipsync.auto_setup` is true, the default), the same install runs by itself -
on Kaggle into /kaggle/temp/engines, on Colab into /content/engines, locally into <home>/engines.
`DUBORCHESTRA_AUTO_LIPSYNC=0` turns that off.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from . import hardware
from .bootstrap import home_dir

MUSETALK_GIT = "https://github.com/TMElyralab/MuseTalk.git"
MUSETALK_DIRNAME = "MuseTalk"
VENV_MARKER = ".duborchestra_musetalk_ok"
AUTO_ENV = "DUBORCHESTRA_AUTO_LIPSYNC"
_AUTO_OFF = ("0", "off", "false", "no", "none")
# Where the one-line setup puts the engine on a notebook host: /kaggle/working has a 20 GB quota that the
# model cache already fills, while /kaggle/temp (and /content) are large scratch disks (wiped per session).
CLOUD_ENGINES = {"kaggle": "/kaggle/temp/engines", "colab": "/content/engines"}

# (Hugging Face repo, file in repo, destination relative to the MuseTalk checkout)
MUSETALK_WEIGHTS = [
    ("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "models/musetalkV15/unet.pth"),
    ("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "models/musetalkV15/musetalk.json"),
    ("TMElyralab/MuseTalk", "musetalk/pytorch_model.bin", "models/musetalk/pytorch_model.bin"),
    ("TMElyralab/MuseTalk", "musetalk/musetalk.json", "models/musetalk/musetalk.json"),
    ("stabilityai/sd-vae-ft-mse", "config.json", "models/sd-vae/config.json"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.bin", "models/sd-vae/diffusion_pytorch_model.bin"),
    ("openai/whisper-tiny", "config.json", "models/whisper/config.json"),
    ("openai/whisper-tiny", "pytorch_model.bin", "models/whisper/pytorch_model.bin"),
    ("openai/whisper-tiny", "preprocessor_config.json", "models/whisper/preprocessor_config.json"),
    ("yzd-v/DWPose", "dw-ll_ucoco_384.pth", "models/dwpose/dw-ll_ucoco_384.pth"),
    ("ByteDance/LatentSync", "latentsync_syncnet.pt", "models/syncnet/latentsync_syncnet.pt"),
]
EXTRA_WEIGHTS = [
    ("https://download.pytorch.org/models/resnet18-5c106cde.pth", "models/face-parse-bisent/resnet18-5c106cde.pth"),
]
FACE_PARSE_GDRIVE_ID = "154JgKpzCPW82qINcVieuPH3fZ2e0P812"
FACE_PARSE_WEIGHT = "models/face-parse-bisent/79999_iter.pth"

# +cu118 pins: the PyPI build of torch 2.0.1 is a different CUDA build, and the mmcv 2.0.1 wheel from
# openmmlab is compiled for torch 2.0 + cu118 - the local version pins make pip/uv take the cu118 wheel.
MUSETALK_TORCH = ["torch==2.0.1+cu118", "torchvision==0.15.2+cu118", "torchaudio==2.0.2+cu118"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu118"
# What MuseTalk's scripts/inference.py actually imports (its requirements.txt minus the training / UI
# extras: tensorflow, tensorboard, gradio, moviepy) + the OpenMMLab stack installed with mim below.
MUSETALK_PACKAGES = [
    "diffusers==0.30.2", "accelerate==0.28.0", "numpy==1.23.5", "opencv-python-headless==4.9.0.80",
    "soundfile==0.12.1", "transformers==4.39.2", "huggingface_hub==0.30.2", "librosa==0.11.0",
    "einops==0.8.1", "omegaconf", "ffmpeg-python", "imageio[ffmpeg]", "requests",
    "face-alignment==1.4.1", "openmim", "gdown",
]
MMLAB = ["mmengine", "mmcv==2.0.1", "mmdet==3.1.0", "mmpose==1.1.0"]
VERIFY_CODE = (
    "import torch, diffusers, transformers, mmpose, mmdet, mmcv, face_detection; "
    "print('ok', torch.__version__, 'cuda', torch.cuda.is_available())"
)


def engines_root(cfg) -> Path:
    """Where the engine checkout goes: $DUBORCHESTRA_ENGINES_DIR, lipsync.repo_dir, else <home>/engines."""
    env = str(os.environ.get("DUBORCHESTRA_ENGINES_DIR", "") or "").strip()
    if env:
        return Path(env).expanduser()
    rd = str(cfg.get("lipsync.repo_dir", "") or "").strip()
    if rd:
        p = Path(rd).expanduser()
        # repo_dir may point straight at the checkout (/x/MuseTalk) or at the folder that holds it
        if _looks_like_checkout(p) or p.name.lower() in ("musetalk", "musetalk-1.5", "musetalk1.5"):
            return p.parent
        return p
    return home_dir() / "engines"


def auto_setup_enabled(cfg, env=None) -> bool:
    """Should the one-line setup install the engine on its own? Env override wins over lipsync.auto_setup."""
    env = os.environ if env is None else env
    raw = str(env.get(AUTO_ENV, "") or "").strip().lower()
    if raw in _AUTO_OFF:
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    return bool(cfg.get("lipsync.auto_setup", True))


def default_target(kind: str) -> str | None:
    """Folder the one-line setup installs into on a notebook host (None = engines_root(cfg))."""
    return CLOUD_ENGINES.get(kind)


def _existing_repo(cfg, target_dir: str | Path | None = None) -> Path:
    """The MuseTalk checkout the auto-install looks at: an existing one under target_dir / lipsync.repo_dir /
    engines_root, else the path a fresh install would clone into."""
    rd = str(cfg.get("lipsync.repo_dir", "") or "").strip()
    base = engines_root(cfg)
    cands: list[Path] = []
    for raw in (target_dir, rd, base):
        if raw:
            p = Path(raw).expanduser()
            cands += [p, p / MUSETALK_DIRNAME]
    for c in cands:
        if _looks_like_checkout(c):
            return c
    root = Path(target_dir).expanduser() if target_dir else base
    return root if _looks_like_checkout(root) else root / MUSETALK_DIRNAME


def installed_ok(cfg, target_dir: str | Path | None = None) -> bool:
    """Cheap 'is the engine ready?' check without running anything: checkout + weights + venv + marker."""
    repo = _existing_repo(cfg, target_dir)
    venv = repo / ".venv"
    return (_looks_like_checkout(repo) and venv_python(venv).is_file()
            and (venv / VENV_MARKER).is_file() and not missing_weights(repo))


def _looks_like_checkout(p: Path) -> bool:
    try:
        return (p / "scripts" / "inference.py").is_file() and (p / "musetalk").is_dir()
    except OSError:
        return False


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(cmd: list[str], cwd: Path | None = None, log=print, env: dict | None = None,
         timeout: float = 7200) -> tuple[int, str]:
    """Run one setup command; returns (returncode, last output lines). Output goes to setup.log."""
    log(f"[lipsync-setup] $ {' '.join(str(c) for c in cmd)}")
    try:
        r = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env,
                           capture_output=True, text=True, errors="replace", timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - reported as a failed step
        return 127, f"{type(exc).__name__}: {exc}"
    tail = "\n".join([ln for ln in ((r.stdout or "") + "\n" + (r.stderr or "")).splitlines() if ln.strip()][-12:])
    return r.returncode, tail


def download(url: str, dest: Path, log=print, timeout: float = 120) -> int:
    """Stream `url` to `dest` (via a .part file); returns the number of bytes written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "duborchestra-lipsync-setup"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, mark = 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done - mark >= max(total // 4, 64 << 20):
                mark = done
                log(f"[lipsync-setup]   {dest.name}: {done / (1 << 20):.0f} / {total / (1 << 20):.0f} MB")
    tmp.replace(dest)
    return done


def _find_uv(runner) -> list[str]:
    """The uv launcher (installs Python 3.10 + packages in seconds); [] when unavailable."""
    for name in ("uv", "uv.exe"):
        p = shutil.which(name)
        if p:
            return [p]
    exe = Path(sys.executable)
    for name in ("uv", "uv.exe"):
        cand = exe.with_name(name)
        if cand.is_file():
            return [str(cand)]
    rc, _ = runner([sys.executable, "-m", "pip", "install", "--quiet", "uv"])
    if rc == 0:
        for name in ("uv", "uv.exe"):
            cand = exe.with_name(name)
            if cand.is_file():
                return [str(cand)]
            p = shutil.which(name)
            if p:
                return [p]
    return []


def _pip_installer(runner, venv: Path) -> dict:
    """How to create the venv and pip-install into it: uv when available, else python3.10 + pip."""
    py = venv_python(venv)
    uv = _find_uv(runner)
    if uv:
        return {
            "venv": [*uv, "venv", "--python", "3.10", "--seed", str(venv)],
            "pip": [*uv, "pip", "install", "--python", str(py)],
            "name": "uv",
        }
    py310 = shutil.which("python3.10") or shutil.which("python3.10.exe")
    if py310:
        return {
            "venv": [py310, "-m", "venv", str(venv)],
            "pip": [str(py), "-m", "pip", "install"],
            "name": "python3.10",
        }
    return {}


def _mim_cmd(venv: Path) -> list[str]:
    py = venv_python(venv)
    for name in ("mim", "mim.exe"):
        cand = py.with_name(name)
        if cand.is_file():
            return [str(cand)]
    return [str(py), "-m", "mim"]


def _hf_url(repo: str, filename: str) -> str:
    base = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{base}/{repo}/resolve/main/{filename}"


def missing_weights(repo: Path) -> list[str]:
    """Relative paths of the MuseTalk weights that are not on disk yet."""
    out = []
    for _repo, _file, rel in MUSETALK_WEIGHTS:
        p = repo / rel
        if not p.is_file() or p.stat().st_size < 1024:
            out.append(rel)
    for _url, rel in EXTRA_WEIGHTS:
        p = repo / rel
        if not p.is_file() or p.stat().st_size < 1024:
            out.append(rel)
    p = repo / FACE_PARSE_WEIGHT
    if not p.is_file() or p.stat().st_size < 1024:
        out.append(FACE_PARSE_WEIGHT)
    return out


def _step(res: dict, name: str, ok: bool, reason: str = "") -> bool:
    res["steps"].append({"name": name, "ok": bool(ok), "reason": reason})
    if not ok:
        res["ok"] = False
        res["reason"] = reason or f"{name} failed"
    return ok


def _clone(repo: Path, log, runner) -> tuple[bool, str]:
    git = shutil.which("git")
    if not git:
        return False, "git is not installed - install git or clone MuseTalk yourself into lipsync.repo_dir"
    repo.parent.mkdir(parents=True, exist_ok=True)
    rc, tail = runner([git, "clone", "--depth", "1", MUSETALK_GIT, str(repo)])
    if rc != 0 or not _looks_like_checkout(repo):
        return False, f"git clone failed (exit {rc}): {tail[-200:]}"
    return True, ""


def _setup_venv(repo: Path, venv: Path, log, runner) -> tuple[bool, str]:
    if venv_python(venv).is_file() and (venv / VENV_MARKER).is_file():
        log(f"[lipsync-setup] venv already ready: {venv}")
        return True, ""
    inst = _pip_installer(runner, venv)
    if not inst:
        return False, ("no uv and no python3.10 found - install uv (`pip install uv`) or python3.10, then rerun "
                       "`duborchestra lipsync-setup`")
    if not venv_python(venv).is_file():
        rc, tail = runner(inst["venv"], cwd=repo)
        if rc != 0 or not venv_python(venv).is_file():
            return False, f"creating the Python 3.10 venv failed (exit {rc}): {tail[-200:]}"
    steps = [
        ("torch 2.0.1 + cu118", [*inst["pip"], "--extra-index-url", TORCH_INDEX, *MUSETALK_TORCH]),
        ("requirements", [*inst["pip"], *MUSETALK_PACKAGES]),
    ]
    for name, cmd in steps:
        log(f"[lipsync-setup] installing {name} into {venv} ({inst['name']})")
        rc, tail = runner(cmd, cwd=repo)
        if rc != 0:
            return False, f"installing {name} failed (exit {rc}): {tail[-200:]}"
    mim = _mim_cmd(venv)
    for pkg in MMLAB:
        log(f"[lipsync-setup] installing {pkg} (mim)")
        rc, tail = runner([*mim, "install", pkg], cwd=repo)
        if rc != 0:
            return False, f"installing {pkg} failed (exit {rc}): {tail[-200:]}"
    return True, ""


def _verify(venv: Path, log, runner) -> tuple[bool, str]:
    rc, tail = runner([str(venv_python(venv)), "-c", VERIFY_CODE], cwd=venv)
    if rc != 0:
        return False, f"engine environment check failed (exit {rc}): {tail[-200:]}"
    log(f"[lipsync-setup] engine environment ok: {tail.splitlines()[-1] if tail else 'imports ok'}")
    return True, ""


def _download_weights(repo: Path, venv: Path, log, runner, downloader) -> tuple[bool, str]:
    have = set(missing_weights(repo))
    for hf_repo, filename, rel in MUSETALK_WEIGHTS:
        if rel not in have:
            continue
        dest = repo / rel
        log(f"[lipsync-setup] downloading {rel} ({hf_repo})")
        try:
            downloader(_hf_url(hf_repo, filename), dest)
        except Exception as exc:  # noqa: BLE001 - reported as a failed step
            return False, f"downloading {rel} failed ({type(exc).__name__}: {exc})"
    for url, rel in EXTRA_WEIGHTS:
        if rel not in have:
            continue
        log(f"[lipsync-setup] downloading {rel}")
        try:
            downloader(url, repo / rel)
        except Exception as exc:  # noqa: BLE001
            return False, f"downloading {rel} failed ({type(exc).__name__}: {exc})"
    if FACE_PARSE_WEIGHT in have:
        log(f"[lipsync-setup] downloading {FACE_PARSE_WEIGHT} (Google Drive via gdown)")
        rc, tail = runner([str(venv_python(venv)), "-m", "gdown", FACE_PARSE_GDRIVE_ID, "-O",
                           str(repo / FACE_PARSE_WEIGHT)], cwd=repo)
        if rc != 0 or not (repo / FACE_PARSE_WEIGHT).is_file():
            return False, f"downloading {FACE_PARSE_WEIGHT} failed (exit {rc}): {tail[-200:]}"
    still = missing_weights(repo)
    if still:
        return False, "weights still missing after download: " + ", ".join(still[:4])
    return True, ""


def setup_musetalk(cfg, target_dir: str | Path | None = None, log=print, runner=None,
                   downloader=None) -> dict:
    """Install MuseTalk 1.5 into an isolated venv. Returns
    {"ok", "repo", "python", "backend": "musetalk-1.5", "reason", "steps": [{name, ok, reason}]}."""
    runner = runner or (lambda cmd, cwd=None: _run(cmd, cwd=cwd, log=log))
    downloader = downloader or (lambda url, dest: download(url, dest, log=log))
    root = Path(target_dir).expanduser() if target_dir else engines_root(cfg)
    repo = root if _looks_like_checkout(root) else root / MUSETALK_DIRNAME
    venv = repo / ".venv"
    res = {"ok": True, "repo": str(repo), "python": str(venv_python(venv)), "backend": "musetalk-1.5",
           "reason": "", "steps": []}
    try:
        free_gb = shutil.disk_usage(root if root.exists() else root.parent).free / (1 << 30)
        log(f"[lipsync-setup] engine dir: {root} ({free_gb:.0f} GB free; needs ~12 GB)")
        if free_gb < 12:
            log(f"[lipsync-setup] WARNING: only {free_gb:.0f} GB free - MuseTalk (venv + weights) needs ~12 GB. "
                "On Kaggle pass --dir /kaggle/temp/engines to keep it off the 20 GB working quota.")
    except OSError:
        pass
    vram, vendor = 0.0, "none"
    try:
        info = hardware.detect()
        gpu = info.get("gpu") or {}
        vram, vendor = float(gpu.get("vram_gb") or 0.0), str(gpu.get("vendor") or "none")
    except Exception:  # noqa: BLE001 - the installer works without a probe
        pass
    if not (vendor == "nvidia" and vram >= 4.5):
        log(f"[lipsync-setup] NOTE: detected GPU is {vendor} {vram:.1f} GB - MuseTalk needs a CUDA GPU "
            "with >= ~5 GB VRAM to actually run; installing anyway.")

    if _looks_like_checkout(repo):
        log(f"[lipsync-setup] MuseTalk checkout already there: {repo}")
        _step(res, "clone", True)
    else:
        log(f"[lipsync-setup] cloning {MUSETALK_GIT} -> {repo}")
        ok, why = _clone(repo, log, runner)
        if not _step(res, "clone", ok, why):
            return res

    ok, why = _setup_venv(repo, venv, log, runner)
    if not _step(res, "venv", ok, why):
        return res

    ok, why = _download_weights(repo, venv, log, runner, downloader)
    if not _step(res, "weights", ok, why):
        return res

    ok, why = _verify(venv, log, runner)
    if not _step(res, "verify", ok, why):
        return res
    try:
        (venv / VENV_MARKER).write_text("ok\n", encoding="utf-8")
    except OSError:
        pass
    log(f"[lipsync-setup] MuseTalk 1.5 is installed in {repo}")
    return res


def check_musetalk(cfg, target_dir: str | Path | None = None, log=print, runner=None) -> dict:
    """Verify an existing install without changing anything: weights, venv, imports."""
    runner = runner or (lambda cmd, cwd=None: _run(cmd, cwd=cwd, log=log))
    root = Path(target_dir).expanduser() if target_dir else engines_root(cfg)
    repo = root if _looks_like_checkout(root) else root / MUSETALK_DIRNAME
    venv = repo / ".venv"
    res = {"ok": True, "repo": str(repo), "python": str(venv_python(venv)), "reason": "", "missing": []}
    if not _looks_like_checkout(repo):
        res.update(ok=False, reason=f"no MuseTalk checkout at {repo}")
        return res
    missing = missing_weights(repo)
    if missing:
        res.update(ok=False, missing=missing, reason=f"{len(missing)} weight file(s) missing: " + ", ".join(missing[:3]))
        return res
    if not venv_python(venv).is_file():
        res.update(ok=False, reason=f"no engine venv at {venv}")
        return res
    ok, why = _verify(venv, log, runner)
    if not ok:
        res.update(ok=False, reason=why)
    return res


def _config_path() -> Path:
    from . import update

    for cand in (Path("config.yaml"), update.project_root() / "config.yaml"):
        if cand.exists():
            return cand
    return update.project_root() / "config.yaml"


def save_config(repo: str, python: str, path: str | Path | None = None) -> Path:
    """Write lipsync.repo_dir + lipsync.python into config.yaml (keeps every other key)."""
    import yaml

    p = Path(path) if path else _config_path()
    data: dict = {}
    if p.is_file():
        try:
            loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, dict) else {}
        except Exception:  # noqa: BLE001 - a broken file is replaced by a clean one
            data = {}
    lip = data.get("lipsync")
    if not isinstance(lip, dict):
        lip = {}
        data["lipsync"] = lip
    lip["repo_dir"] = str(repo)
    lip["python"] = str(python)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def _gpu_vram(info: dict | None) -> tuple[float, str]:
    gpu = (info or {}).get("gpu") or {}
    try:
        return float(gpu.get("vram_gb") or 0.0), str(gpu.get("vendor") or "none")
    except (TypeError, ValueError):
        return 0.0, "none"


def auto_setup(cfg, kind: str = "local", target_dir: str | Path | None = None, config_path=None,
               log=print, runner=None, downloader=None, info=None) -> dict:
    """One-line setup hook: install MuseTalk 1.5 when the GPU plan picks it and no engine is ready yet.

    Runs on every `ui` / `run` launch through the quickstart line (Kaggle, Colab and local CUDA machines).
    Skips when lipsync.auto_setup is false / DUBORCHESTRA_AUTO_LIPSYNC=0, when lipsync.backend is off or
    latentsync, when a custom lipsync.command is set, or when no CUDA GPU is detected. A failed install
    never stops the launch: the reason is logged and the job keeps the plain video.
    Returns {"ran", "ok", "reason", "repo", "python"}.
    """
    res = {"ran": False, "ok": True, "reason": "", "repo": "", "python": ""}
    if not auto_setup_enabled(cfg):
        res["reason"] = "lipsync.auto_setup is off"
        return res
    cmd = cfg.get("lipsync.command") or []
    if isinstance(cmd, str):
        cmd = [cmd]
    if [x for x in cmd if str(x).strip()]:
        res["reason"] = "a custom lipsync.command is set"
        return res
    backend = str(cfg.get("lipsync.backend", "auto") or "auto").strip().lower()
    if backend in ("off", "none", "disabled", "false", "no", "0"):
        res["reason"] = "lipsync.backend is off"
        return res
    if backend.startswith("latent"):
        res["reason"] = "lipsync.backend is latentsync (installed manually - see README)"
        return res
    target = Path(target_dir).expanduser() if target_dir else (
        Path(default_target(kind)) if default_target(kind) else None)
    if installed_ok(cfg, target):
        repo = _existing_repo(cfg, target)
        py = str(venv_python(repo / ".venv"))
        res.update(repo=str(repo), python=py, reason="already installed")
        if not (str(cfg.get("lipsync.repo_dir", "") or "").strip() == str(repo)
                and str(cfg.get("lipsync.python", "") or "").strip() == py):
            try:
                save_config(str(repo), py, path=config_path)
                log(f"[setup] lip-sync: engine found at {repo} (lipsync.repo_dir + lipsync.python saved to config.yaml)")
            except Exception as exc:  # noqa: BLE001 - the engine is still found under <home>/engines
                log(f"[setup] lip-sync: engine found at {repo}, but config.yaml could not be saved ({exc})")
        return res
    try:
        info = info if info is not None else hardware.detect()
    except Exception as exc:  # noqa: BLE001 - no probe -> no install
        res["reason"] = f"GPU detection failed ({exc})"
        return res
    vram, vendor = _gpu_vram(info)
    if not hardware.lipsync_engine(vram, vendor):
        res["reason"] = f"no CUDA GPU for lip-sync (detected {vendor} {vram:.1f} GB)"
        return res
    log(f"[setup] lip-sync: no engine installed yet - installing MuseTalk 1.5 now (~12 GB, one time; "
        f"target {target or engines_root(cfg)})")
    log("[setup] lip-sync: set DUBORCHESTRA_AUTO_LIPSYNC=0 (or lipsync.auto_setup: false) to skip this install")
    try:
        out = setup_musetalk(cfg, target_dir=target or None, log=log, runner=runner, downloader=downloader)
    except Exception as exc:  # noqa: BLE001 - an installer crash must never stop the launch
        log(f"[setup] lip-sync: install crashed ({type(exc).__name__}: {exc}) - continuing without it")
        res.update(ran=True, ok=False, reason=f"install crashed: {type(exc).__name__}: {exc}")
        return res
    res.update(ran=True, ok=bool(out["ok"]), repo=out.get("repo", ""), python=out.get("python", ""),
               reason=out.get("reason", ""))
    if not out["ok"]:
        step = out["steps"][-1]["name"] if out.get("steps") else "?"
        log(f"[setup] lip-sync: install failed at step '{step}': {out.get('reason', '')}")
        log("[setup] lip-sync: continuing without it - the dub still works, only the mouth is not re-rendered "
            "(retry later with `duborchestra lipsync-setup`)")
        return res
    try:
        path = save_config(out["repo"], out["python"], path=config_path)
        log(f"[setup] lip-sync: MuseTalk 1.5 ready at {out['repo']} (saved lipsync.repo_dir + lipsync.python -> {path})")
        log("[setup] lip-sync: tick 'Lip-sync (re-render the mouth)' in the UI (or pass --lipsync) to use it")
    except Exception as exc:  # noqa: BLE001
        res.update(ok=False, reason=f"installed but config.yaml could not be saved ({exc})")
        log(f"[setup] lip-sync: installed, but config.yaml could not be saved ({exc})")
    return res


def cli(args, cfg) -> int:
    """`duborchestra lipsync-setup [--dir PATH] [--check] [--no-save]`."""
    target = getattr(args, "dir", None)
    if getattr(args, "check", False):
        res = check_musetalk(cfg, target_dir=target)
        if res["ok"]:
            print(f"[lipsync-setup] ready: {res['repo']} (python: {res['python']})")
            return 0
        print(f"[lipsync-setup] not ready: {res['reason']}")
        return 1
    res = setup_musetalk(cfg, target_dir=target)
    if not res["ok"]:
        print(f"[lipsync-setup] FAILED at step '{res['steps'][-1]['name'] if res['steps'] else '?'}': {res['reason']}")
        return 1
    print(f"[lipsync-setup] MuseTalk 1.5 ready: {res['repo']}")
    if not getattr(args, "no_save", False):
        path = save_config(res["repo"], res["python"])
        print(f"[lipsync-setup] saved lipsync.repo_dir + lipsync.python -> {path}")
        print("[lipsync-setup] now start a dub with lip-sync on (UI checkbox 'Lip-sync (re-render the mouth)' "
              "or `duborchestra run -i video.mp4 --lipsync`).")
    print("[lipsync-setup] result: " + json.dumps({"repo": res["repo"], "python": res["python"]}))
    return 0
