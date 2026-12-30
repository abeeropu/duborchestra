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
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import hardware
from .utils import load_json, save_json

STATE_NAME = ".installed.json"

# Prebuilt llama-cpp-python wheels (the PyPI page is mostly source builds that need a compiler + cmake):
#   cu124 -> NVIDIA GPU offload (Linux cp310-312 up to 0.3.19, Windows cp310-312 up to 0.3.4)
#   metal -> Apple Silicon GPU offload
#   cpu   -> prebuilt CPU wheels for Linux / Windows / Apple Silicon
LLAMA_INDEX = {
    "cuda": "https://abetlen.github.io/llama-cpp-python/whl/cu124",
    "metal": "https://abetlen.github.io/llama-cpp-python/whl/metal",
    "cpu": "https://abetlen.github.io/llama-cpp-python/whl/cpu",
}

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


def diarize_backend(cfg) -> str:
    """Which diarizer a job uses: 'nemotron' (best open diarizer for up to 8 speakers, token-free ONNX),
    'pyannote' (community-1, gated HF model, needs a free token; strongest above 8 speakers) or 'sherpa'
    (token-free ONNX fallback).

    `diarize.backend`: auto (default) -> nemotron; 'pyannote' / 'sherpa' force that backend; 'nemotron'
    forces Nemotron and installs only the token-free packages. The diarize stage still falls back
    (nemotron -> pyannote when a token is available -> sherpa), so a job never dies on the diarizer.
    """
    b = str(cfg.get("diarize.backend", "auto") or "auto").strip().lower()
    if b in ("sherpa", "sherpa_onnx", "sherpa-onnx"):
        return "sherpa"
    if b in ("pyannote", "community-1", "community1"):
        return "pyannote"
    return "nemotron"


def required(stages, cfg) -> list[tuple[str, str]]:
    """(module, pip spec) pairs needed by the selected stages under this config."""
    out: list[tuple[str, str]] = []
    for s in stages:
        if s == "diarize":
            backend = diarize_backend(cfg)
            raw = str(cfg.get("diarize.backend", "auto") or "auto").strip().lower()
            if backend == "sherpa":
                out.append(("sherpa_onnx", "sherpa-onnx>=1.12"))
            elif backend == "nemotron":
                out.append(("onnxruntime", "onnxruntime>=1.16"))    # Nemotron 3 Diarization (default, token-free)
                out.append(("sherpa_onnx", "sherpa-onnx>=1.12"))    # token-free fallback
                if raw in ("", "auto"):
                    # auto keeps the pyannote community-1 fallback installed (used when a HF token is saved)
                    out.append(("pyannote.audio", "pyannote.audio>=4.0"))
            else:
                out += STAGE_SPECS.get(s, [])                       # pyannote.audio (community-1)
                out.append(("sherpa_onnx", "sherpa-onnx>=1.12"))    # token-free fallback if pyannote cannot load
            continue
        if s == "render":
            # vocal separation for the background bed (Demucs); not needed for bed: original / none
            bed = str(cfg.get("render.bed", "separated") or "none").strip().lower()
            if bed in ("separated", "demucs"):
                out.append(("demucs", "demucs>=4.0"))
                if str(cfg.get("render.bed_separator", "demucs") or "demucs").strip().lower() in (
                        "roformer", "mel_band_roformer", "auto"):
                    out.append(("audio_separator", "audio-separator"))
            continue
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
                out += [("voxcpm", "voxcpm"), ("soundfile", "soundfile"),
                        ("edge_tts", "edge-tts>=7.0")]      # draft voice + fallback_to_edge need it
            elif backend == "chatterbox":
                out += [("chatterbox", "chatterbox-tts"), ("soundfile", "soundfile"),
                        ("edge_tts", "edge-tts>=7.0")]
            elif backend == "xtts":
                out += [("TTS", "coqui-tts"), ("soundfile", "soundfile"),
                        ("edge_tts", "edge-tts>=7.0")]
            elif backend == "mms":
                out += [("transformers", "transformers>=4.33"), ("soundfile", "soundfile"),
                        ("edge_tts", "edge-tts>=7.0")]
            elif backend == "maya":
                out += [("maya3", "maya3[server] @ git+https://github.com/MayaResearch/maya2-native"),
                        ("soundfile", "soundfile"), ("edge_tts", "edge-tts>=7.0")]
            else:
                out.append(("edge_tts", "edge-tts>=7.0"))
            if str(cfg.get("tts.denoise_refs", "auto") or "auto").strip().lower() in ("true", "1", "yes", "on"):
                out.append(("df", "deepfilternet"))       # DeepFilterNet3 reference-clip denoise (explicit opt-in)
    seen: set[str] = set()
    uniq: list[tuple[str, str]] = []
    for mod, spec in out:
        if mod not in seen:
            seen.add(mod)
            uniq.append((mod, spec))
    return uniq


def llama_wheel(info: dict | None = None, platform_name: str | None = None,
                py_ver: tuple[int, ...] | None = None, min_vram_gb: float = 0.0) -> dict:
    """Which prebuilt llama-cpp-python wheel to try first: {flavor, index_url, spec}."""
    info = info or hardware.detect()
    gpu = info.get("gpu") or {}
    plat = (platform_name or sys.platform).lower()
    ver = tuple(py_ver or sys.version_info[:2])
    if gpu.get("vendor") == "nvidia" and gpu.get("driver_ok") and float(gpu.get("vram_gb") or 0.0) >= float(min_vram_gb):
        if plat.startswith("win"):
            if ver >= (3, 13):
                # the cu124 Windows wheels stop at cp312 -> take the PyPI wheel (CPU only) instead of failing
                return {"flavor": "cpu", "index_url": LLAMA_INDEX["cpu"], "spec": "llama-cpp-python>=0.3"}
            # Windows cu124 wheels stop at 0.3.4: pin it so the CUDA build beats PyPI's newer CPU wheel
            return {"flavor": "cuda", "index_url": LLAMA_INDEX["cuda"], "spec": "llama-cpp-python==0.3.4"}
        return {"flavor": "cuda", "index_url": LLAMA_INDEX["cuda"], "spec": "llama-cpp-python>=0.3"}
    if plat == "darwin":
        return {"flavor": "metal", "index_url": LLAMA_INDEX["metal"], "spec": "llama-cpp-python>=0.3"}
    return {"flavor": "cpu", "index_url": LLAMA_INDEX["cpu"], "spec": "llama-cpp-python>=0.3"}


def llama_min_vram_gb(cfg) -> float:
    """VRAM below which GPU offload cannot hold even the minimum number of translator layers."""
    return (float(cfg.get("hardware.llm_reserve_gb", 1.5))
            + int(cfg.get("hardware.llm_min_layers", 4)) * float(cfg.get("hardware.llm_layer_gb", 0.185)))


# Wheels that can pip-install fine and still fail to load (e.g. a CUDA llama.cpp wheel without the CUDA
# runtime DLLs): for these a find_spec hit is not enough - verify with a real import in a subprocess.
_IMPORT_PROBE = {"llama_cpp"}


def is_installed(module: str) -> bool:
    try:
        if importlib.util.find_spec(module) is None:
            return False
    except Exception:  # noqa: BLE001 - broken/partial installs count as missing
        return False
    if module in _IMPORT_PROBE:
        return _probe_import(module)
    return True


def _parse_spec(spec: str) -> tuple[str, str | None, str | None]:
    """('name', 'op', 'version') from a simple pip spec like 'gradio>=5.0' (op/version are None without a pin)."""
    m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:(==|>=|<=|>|<)\s*([0-9][0-9A-Za-z.]*))?", spec or "")
    if not m:
        return spec, None, None
    return m.group(1), m.group(2), m.group(3)


def _version_tuple(v: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in re.split(r"[.+-]", str(v)):
        digits = re.match(r"\d+", part)
        out.append(int(digits.group(0)) if digits else 0)
    return tuple(out)


def _version_ok(installed: str, op: str | None, wanted: str | None) -> bool:
    if not op or not wanted:
        return True
    a, b = _version_tuple(installed), _version_tuple(wanted)
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return {"==": a == b, ">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}.get(op, True)


def _dist_for_module(module: str, spec_name: str | None = None) -> str | None:
    """The distribution that provides `module` (preferring the one whose name matches the spec)."""
    try:
        dists = list(importlib.metadata.packages_distributions().get(module.split(".")[0]) or [])
    except Exception:  # noqa: BLE001
        return None
    if not dists:
        return None
    if spec_name:
        want = re.sub(r"[-_.]+", "-", spec_name).lower()
        for d in dists:
            if re.sub(r"[-_.]+", "-", d).lower() == want:
                return d
    return dists[0]


def _installed_version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except Exception:  # noqa: BLE001
        return None


def spec_satisfied(module: str, spec: str) -> bool:
    """Is `module` importable AND does its distribution meet the minimum version in `spec`? (e.g. old preinstalled gradio)"""
    if not is_installed(module):
        return False
    name, op, wanted = _parse_spec(spec)
    if not op or not wanted:
        return True
    dist = _dist_for_module(module, name)
    ver = _installed_version(dist) if dist else None
    if not ver:
        return True                       # cannot tell which distribution/version -> do not force a reinstall
    return _version_ok(ver, op, wanted)


def missing(specs) -> list[tuple[str, str]]:
    return [(m, s) for m, s in specs if not spec_satisfied(m, s)]


def _run_pip(spec: str, index_url: str | None = None, log=print, runner=None,
             extra_index_url: str | None = None, prefer_binary: bool = False) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", spec]
    if index_url:
        cmd += ["--index-url", index_url]
    if extra_index_url:
        cmd += ["--extra-index-url", extra_index_url]
    if prefer_binary:
        cmd += ["--prefer-binary"]
    shown = index_url or extra_index_url
    log(f"[deps] installing {spec}" + (f"  ({shown})" if shown else ""))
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


def _pip_uninstall(pkg: str, log=print, runner=None) -> bool:
    cmd = [sys.executable, "-m", "pip", "uninstall", "-y", pkg]
    log(f"[deps] removing {pkg}")
    try:
        r = (runner or subprocess.run)(cmd, capture_output=True, text=True, timeout=600)
    except Exception as exc:  # noqa: BLE001
        log(f"[deps] pip uninstall failed for {pkg}: {exc}")
        return False
    importlib.invalidate_caches()
    return getattr(r, "returncode", 1) == 0


# CUDA runtime libs that are dlopen()ed by bare soname later in this process:
#   llama.cpp CUDA wheel -> libcudart.so.12, libcublasLt.so.12, libcublas.so.12
#   CTranslate2 / faster-whisper -> libcublas.so.12 (+ libcudnn.so.9 on the CUDA 12 build)
# Order matters: libcublas links libcublasLt, so libcublasLt is loaded first.
_CUDA_LIBS = ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn.so.8")


def _cuda_lib_dirs() -> list[Path]:
    """Folders where pip-installed CUDA runtime libraries live: torch/lib and the nvidia-* wheels
    (site-packages/nvidia/cuda_runtime/lib, .../cublas/lib, .../cudnn/lib, ...). Empty without torch."""
    dirs: list[Path] = []
    try:
        spec = importlib.util.find_spec("torch")
        if spec and spec.submodule_search_locations:
            base = Path(list(spec.submodule_search_locations)[0])
            site = base.parent
            dirs.append(base / "lib")
            nv = site / "nvidia"
            if nv.is_dir():
                # torch's pip wheels pull the CUDA runtime in as nvidia-* packages; runtime/cublas/cudnn first
                try:
                    names = sorted(p.name for p in nv.iterdir() if p.is_dir())
                except OSError:
                    names = []
                order = ["cuda_runtime", "cublas", "cudnn"]
                for n in order + [x for x in names if x not in order]:
                    dirs.append(nv / n / "lib")
    except Exception:  # noqa: BLE001
        pass
    out: list[Path] = []
    for d in dirs:
        try:
            if d.is_dir() and d not in out:
                out.append(d)
        except OSError:
            pass
    return out


def cuda_lib_path_env(env: dict | None = None) -> dict:
    """Copy of `env` with the pip-installed CUDA runtime folders prepended to LD_LIBRARY_PATH (Linux), so a
    dynamically linked llama.cpp CUDA wheel finds libcudart / libcublas without a system CUDA toolkit."""
    out = dict(os.environ if env is None else env)
    if not sys.platform.startswith("linux"):
        return out
    dirs = [str(d) for d in _cuda_lib_dirs()]
    if not dirs:
        return out
    old = [p for p in str(out.get("LD_LIBRARY_PATH", "") or "").split(os.pathsep) if p]
    out["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [p for p in old if p not in dirs])
    return out


def preload_cuda_libs() -> None:
    """Preload pip-installed CUDA runtime libraries (RTLD_GLOBAL) so a library that dlopen()s them by bare
    soname later in this process finds them even when LD_LIBRARY_PATH could not be changed before start:
    a CUDA llama.cpp wheel (libcudart / libcublas) and CTranslate2 / faster-whisper (libcublas.so.12,
    libcudnn.so.9) on a pip-torch machine such as Colab, where the nvidia-* wheels live in site-packages
    and are otherwise only loaded when torch itself is imported. Two passes: a library whose dependency
    was loaded in pass 1 loads in pass 2. Best effort - never raises."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        pending = [d / name for d in _cuda_lib_dirs() for name in _CUDA_LIBS]
        pending = [p for p in pending if p.exists()]
        for _ in range(2):
            failed: list[Path] = []
            for p in pending:
                try:
                    ctypes.CDLL(str(p), mode=getattr(ctypes, "RTLD_GLOBAL", 0))
                except OSError:
                    failed.append(p)
            if not failed or len(failed) == len(pending):
                break
            pending = failed
    except Exception:  # noqa: BLE001 - best effort only; the consumer reports its own load error if this fails
        pass


def _probe_code(module: str) -> str:
    """Code run in a fresh interpreter to verify `module` loads."""
    return f"import {module}\n"


def _probe_import(module: str, timeout: float = 180.0) -> bool:
    """Can `module` really be imported in this interpreter? A CUDA/Metal llama.cpp wheel can pip-install
    fine and still fail to load (missing CUDA runtime libs), so installation is verified, not assumed."""
    try:
        r = subprocess.run([sys.executable, "-c", _probe_code(module)], capture_output=True, text=True,
                           timeout=timeout, env=cuda_lib_path_env())
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _probe_error(module: str, timeout: float = 180.0) -> str:
    """Last error line from the import probe (for the log when a wheel installs but does not load)."""
    try:
        r = subprocess.run([sys.executable, "-c", _probe_code(module)], capture_output=True, text=True,
                           timeout=timeout, env=cuda_lib_path_env())
        lines = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
        return lines[-1][:240] if lines else f"exit code {r.returncode}"
    except Exception as exc:  # noqa: BLE001
        return str(exc)[:240]


def _install_one(mod: str, spec: str, info: dict | None, log, runner, min_vram_gb: float = 0.0) -> bool:
    """Install one missing module. llama-cpp-python tries a prebuilt wheel index first (no compiler needed)
    and verifies the wheel actually loads - a broken CUDA/Metal wheel is replaced by the CPU wheel."""
    if mod == "llama_cpp":
        w = llama_wheel(info, min_vram_gb=min_vram_gb)
        if _run_pip(w["spec"], None, log, runner, extra_index_url=w["index_url"], prefer_binary=True):
            if _probe_import("llama_cpp"):
                return True
            log(f"[deps] the {w['flavor']} llama.cpp build does not load on this machine "
                f"({_probe_error('llama_cpp') or 'CUDA/Metal runtime missing?'}) - reinstalling the CPU wheel")
            _pip_uninstall("llama-cpp-python", log, runner)
            cpu = {"flavor": "cpu", "index_url": LLAMA_INDEX["cpu"], "spec": "llama-cpp-python>=0.3"}
            if _run_pip(cpu["spec"], None, log, runner, extra_index_url=cpu["index_url"], prefer_binary=True) \
                    and _probe_import("llama_cpp"):
                return True
        else:
            log(f"[deps] prebuilt {w['flavor']} llama.cpp wheel not available - trying a plain pip install")
        return _run_pip(spec, None, log, runner)
    return _run_pip(spec, None, log, runner)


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

    llm_min = llama_min_vram_gb(cfg)
    for mod, spec in missing(required(stages, cfg)):
        if _install_one(mod, spec, info, log, runner, min_vram_gb=llm_min):
            out["installed"].append(spec)
        else:
            out["failed"].append(spec)

    if any(s.startswith(("llama-cpp-python", "torch")) for s in out["installed"]):
        # a freshly installed llama.cpp / torch changes the hardware plan - never keep the stale probe
        hardware.detect.cache_clear()
        info = hardware.detect()
        hardware.resolve(cfg, info)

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
