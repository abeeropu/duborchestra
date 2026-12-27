"""Hardware auto-detection + adaptive profile.

DubOrchestra should run on any machine without hand-editing config:
  * CUDA GPU with >= 7.5 GB VRAM   -> full clone stack on GPU (VoxCPM2 + Hy-MT3 offload)
  * CUDA GPU with 5.5-7.5 GB       -> GPU ASR + GPU LLM, draft TTS (edge) to stay inside VRAM
  * CUDA GPU with < 5.5 GB         -> GPU ASR (int8_float16), CPU LLM, draft TTS
  * no usable CUDA (CPU / Apple)   -> CPU int8 ASR, CPU LLM, draft TTS (edge)

Detection never imports torch (that alone can take 30 s+ on CPU-only installs): it
reads torch/version.py and asks nvidia-smi instead.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


# ------------------------------------------------------------------ detection
def _ram_gb() -> float:
    try:
        if sys.platform == "win32":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _Mem()
            st.dwLength = ctypes.sizeof(_Mem)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1e9, 1)
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout
            return round(int(out.strip()) / 1e9, 1)
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1e6, 1)
    except Exception:  # noqa: BLE001 - best effort only
        pass
    return 0.0


def _torch_info() -> dict:
    """torch version + CUDA build read from torch/version.py without importing torch."""
    out = {"installed": False, "version": None, "cuda": None}
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:  # noqa: BLE001
        spec = None
    if spec is None or not spec.submodule_search_locations:
        return out
    out["installed"] = True
    try:
        txt = (Path(list(spec.submodule_search_locations)[0]) / "version.py").read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", txt)
        if m:
            out["version"] = m.group(1)
        m = re.search(r"^cuda\s*=\s*(None|['\"]?[\d.]+)", txt, flags=re.M)
        if m:
            out["cuda"] = None if m.group(1) == "None" else m.group(1).strip("'\"")
    except Exception:  # noqa: BLE001
        pass
    return out


def _nvidia_smi() -> tuple[str, float] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=8)
        if r.returncode == 0 and r.stdout.strip():
            first = r.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            return parts[0], round(float(parts[1]) / 1024.0, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def _detect_gpu() -> dict:
    gpu = {"kind": "none", "name": "", "vram_gb": 0.0, "torch": None, "torch_cuda": None, "nvidia_smi": None}
    ti = _torch_info()
    gpu["torch"], gpu["torch_cuda"] = ti["version"], ti["cuda"]
    nv = _nvidia_smi()
    if nv:
        gpu["nvidia_smi"] = nv[0]
    if sys.platform == "darwin" and platform.machine() in ("arm64", "aarch64"):
        gpu.update(kind="mps", name="Apple Silicon GPU (MPS)")
        return gpu
    if nv and ti["installed"] and ti["cuda"]:
        gpu.update(kind="cuda", name=nv[0], vram_gb=nv[1])
    return gpu


@lru_cache(maxsize=1)
def detect() -> dict:
    """Machine summary: OS, CPU cores, RAM, GPU (cached per process)."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": _ram_gb(),
        "gpu": _detect_gpu(),
    }


# -------------------------------------------------------------------- profile
def resolve(cfg, info: dict | None = None) -> dict:
    """Resolve every `auto` hardware setting in cfg and return the chosen profile.

    Explicit values in cfg always win; only "auto" (or None) is decided here.
    """
    info = info or detect()
    gpu = info.get("gpu") or {}
    kind = str(gpu.get("kind", "none"))
    vram = float(gpu.get("vram_gb") or 0.0)
    clone_min = float(cfg.get("hardware.min_vram_clone_gb", 7.5))
    llm_min = float(cfg.get("hardware.min_vram_llm_gb", 5.5))

    want_dev = str(cfg.get("device", "auto") or "auto").strip().lower()
    fallback = False
    if want_dev == "auto":
        device = "cuda" if kind == "cuda" else "cpu"
    else:
        device = want_dev
        if device == "cuda" and kind != "cuda":
            device, fallback = "cpu", True
    has_cuda = device == "cuda" and kind == "cuda"

    asr_ct = str(cfg.get("asr.compute_type", "auto") or "auto").strip().lower()
    if asr_ct == "auto":
        if has_cuda:
            asr_ct = "float16" if vram >= 4.0 else "int8_float16"
        else:
            asr_ct = "int8"

    tts = str(cfg.get("tts.backend", "auto") or "auto").strip().lower()
    if tts == "auto":
        tts = "voxcpm" if (has_cuda and vram >= clone_min) else "edge"

    layers = cfg.get("translate.n_gpu_layers", "auto")
    if layers in ("auto", None):
        layers = -1 if (has_cuda and vram >= llm_min) else 0
    layers = int(layers)

    cfg.set("device", device)
    cfg.set("asr.compute_type", asr_ct)
    cfg.set("tts.backend", tts)
    cfg.set("translate.n_gpu_layers", layers)

    return {
        "device": device, "asr_compute_type": asr_ct, "tts_backend": tts, "llm_gpu_layers": layers,
        "gpu_kind": kind, "gpu_name": gpu.get("name", ""), "vram_gb": vram,
        "ram_gb": float(info.get("ram_gb") or 0.0), "cpu_count": int(info.get("cpu_count") or 1),
        "fallback": fallback, "info": info,
    }


def describe(p: dict) -> str:
    """One-line summary for logs, e.g. '[auto] device=cuda [RTX 3060 (12.0 GB VRAM)] | ...'."""
    if p["gpu_kind"] == "cuda":
        gpu = f"{p['gpu_name']} ({p['vram_gb']:.1f} GB VRAM)"
    elif p["gpu_kind"] == "mps":
        gpu = "Apple Silicon GPU (CPU-mode pipeline)"
    else:
        gpu = "no CUDA GPU"
    s = (f"device={p['device']} [{gpu}] | asr={p['asr_compute_type']} | tts={p['tts_backend']} | "
         f"llm_gpu_layers={p['llm_gpu_layers']}")
    if p.get("fallback"):
        s += " | cuda requested but unavailable -> cpu"
    return s
