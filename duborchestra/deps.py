"""Runtime dependency manager: pip-install whatever a job needs before it starts.

Rules (see README "Plug and play"):
  * only into the running interpreter (`sys.executable -m pip`) -> the project venv,
    never system Python, no admin rights;
  * pinned specs, vendor-specific PyTorch wheel index when the GPU needs one;
  * probe first (importlib), install only what is missing, verify after;
  * opt-out: `deps.auto_install: false` in config.yaml or DUBORCHESTRA_NO_INSTALL=1;
  * never runs while a job is running (the CLI calls this before the job starts);
  * system drivers are NEVER installed here - only Python packages.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

from . import hardware
from .utils import load_json, save_json

STATE_NAME = ".installed.json"

# module name -> pip spec, per pipeline stage
STAGE_SPECS: dict[str, list[tuple[str, str]]] = {
    "shots": [("scenedetect", "scenedetect>=0.6")],
    "asr": [("faster_whisper", "faster-whisper>=1.1")],
    "diarize": [("pyannote.audio", "pyannote.audio>=4.0")],
    "ui": [("gradio", "gradio>=5.0")],
    "fetch": [("yt_dlp", "yt-dlp")],          # YouTube link import (only YouTube is allowed)
}


def _env_disabled() -> bool:
    return bool(os.environ.get("DUBORCHESTRA_NO_INSTALL"))


def required(stages, cfg) -> list[tuple[str, str]]:
    """(module, pip spec) pairs needed by the selected stages under this config."""
    out: list[tuple[str, str]] = []
    for s in stages:
        out += STAGE_SPECS.get(s, [])
        if s == "translate":
            backend = str(cfg.get("translate.backend", "llama_cpp"))
            if backend == "llama_cpp":
                out.append(("llama_cpp", "llama-cpp-python>=0.3"))
            elif backend == "llama_server":
                out.append(("requests", "requests>=2.31"))
        if s == "tts":
            backend = str(cfg.get("tts.backend", "auto"))
            if backend == "voxcpm":
                out += [("voxcpm", "voxcpm"), ("soundfile", "soundfile")]
            else:
                out.append(("edge_tts", "edge-tts>=7.0"))
    seen: set[str] = set()
    uniq: list[tuple[str, str]] = []
    for mod, spec in out:
        if mod not in seen:
            seen.add(mod)
            uniq.append((mod, spec))
    return uniq


def is_installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except Exception:  # noqa: BLE001 - broken/partial installs count as missing
        return False


def missing(specs) -> list[tuple[str, str]]:
    return [(m, s) for m, s in specs if not is_installed(m)]


def _run_pip(spec: str, index_url: str | None = None, log=print, runner=None) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", spec]
    if index_url:
        cmd += ["--index-url", index_url]
    log(f"[deps] installing {spec}" + (f"  ({index_url})" if index_url else ""))
    try:
        r = (runner or subprocess.run)(cmd, capture_output=True, text=True, timeout=3600)
    except Exception as exc:  # noqa: BLE001
        log(f"[deps] pip failed for {spec}: {exc}")
        return False
    if getattr(r, "returncode", 1) != 0:
        tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
        log(f"[deps] pip failed for {spec}: {tail[-1][:200] if tail else 'unknown error'}")
        return False
    importlib.invalidate_caches()
    return True


def _save(cfg, out: dict) -> None:
    try:
        wd = Path(cfg.get("workdir", "work") if cfg is not None else "work")
        wd.mkdir(parents=True, exist_ok=True)
        p = wd / STATE_NAME
        hist = (load_json(p) or {}).get("history", []) if p.exists() else []
        hist.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "installed": out.get("installed", []),
                     "failed": out.get("failed", [])})
        save_json(p, {"history": hist[-50:]})
    except Exception:  # noqa: BLE001
        pass


def ensure(cfg, stages, log=print, runner=None, info: dict | None = None) -> dict:
    """Install whatever the selected stages need. Never raises; returns a summary dict."""
    out: dict = {"installed": [], "failed": [], "skipped": [], "gpu_torch": None}
    if _env_disabled() or not bool(cfg.get("deps.auto_install", True)):
        out["disabled"] = True
        return out
    info = info or hardware.detect()
    # plan on a copy first: resolve() writes the plan into cfg, and we must not make the
    # pre-install decision sticky if installing the GPU wheel changes the answer
    prof = hardware.resolve(copy.deepcopy(cfg), info)
    plan = hardware.wheel_plan(info, cfg)
    gpu_worth = (float(prof.get("vram_gb") or 0.0) >= float(cfg.get("hardware.min_vram_gpu_gb", 3.0))
                 and bool(prof.get("driver_ok")))
    if plan and gpu_worth and bool(cfg.get("deps.auto_gpu_torch", True)):
        ok = _run_pip(plan["package"], plan["index_url"], log, runner)
        out["gpu_torch"] = "installed" if ok else "failed"
        if ok:
            out["installed"].append(f"torch ({plan['wheel']})")
            hardware.detect.cache_clear()
            info = hardware.detect()
        else:
            out["failed"].append(f"torch ({plan['wheel']})")
    elif plan:
        out["skipped"].append("gpu-torch")
    hardware.resolve(cfg, info)                  # authoritative per-stage plan for this job

    for _mod, spec in missing(required(stages, cfg)):
        if _run_pip(spec, None, log, runner):
            out["installed"].append(spec)
        else:
            out["failed"].append(spec)

    if out["installed"] or out["failed"]:
        _save(cfg, out)
    return out


def ensure_gpu(cfg, log=print, runner=None, yes: bool = False) -> dict:
    """`duborchestra doctor --install-gpu`: pip-install the PyTorch wheel that matches this GPU."""
    info = hardware.detect()
    plan = hardware.wheel_plan(info, cfg)
    if not plan:
        msg = "nothing to install - GPU already usable, no supported GPU, or no official wheel for this platform"
        log(f"[deps] {msg}")
        return {"status": "noop", "message": msg}
    log(f"[deps] {plan['reason']}")
    log(f"[deps] would run: {sys.executable} -m pip install {plan['package']} --index-url {plan['index_url']}")
    if not yes:
        if not sys.stdin or not sys.stdin.isatty():
            return {"status": "needs_yes", "message": "re-run with --yes to confirm the download", "plan": plan}
        try:
            ans = input("[deps] download and install now? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            return {"status": "cancelled", "message": "cancelled", "plan": plan}
    ok = _run_pip(plan["package"], plan["index_url"], log, runner)
    if ok:
        hardware.detect.cache_clear()
        return {"status": "installed", "message": f"installed {plan['package']} ({plan['wheel']})", "plan": plan}
    return {"status": "failed", "message": f"pip install failed for {plan['package']} ({plan['wheel']})", "plan": plan}
