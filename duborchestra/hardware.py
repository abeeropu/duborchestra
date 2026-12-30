"""Hardware auto-detection + per-stage backend plan (NVIDIA / AMD / Intel / Apple / CPU).

Tier-1 rule: every stage gets its own backend, and a stage only takes a GPU path
that the probe confirms is available -- anything unproven stays on CPU (never crashes).

    detect()      raw facts: GPU vendor / VRAM / compute-cap, torch build, llama.cpp backend
    resolve()     per-stage plan written into cfg (device, asr.*, diarize.*, tts.*, translate.*)
    describe()    one-line log summary
    wheel_plan()  which PyTorch wheel index (if any) would unlock the GPU on this box

Engines differ in what they can use:
    * CTranslate2 (faster-whisper ASR)  -> CUDA or CPU only
    * PyTorch (pyannote, VoxCPM2)       -> CUDA, ROCm (as "cuda"), XPU, MPS, CPU
    * llama.cpp (Hy-MT3 GGUF)           -> CUDA, Vulkan, HIP/ROCm, SYCL, Metal, CPU
    * ffmpeg (render)                   -> always CPU

Detection never imports torch (that alone can take 30 s+ on CPU-only installs): it
reads torch/version.py and asks nvidia-smi / sysfs / WMI / llama_cpp instead.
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

from .languages import clone_supported, maya_supported, mms_supported, xtts_supported
from .registry import allow_noncommercial

# PyTorch wheel indexes per vendor. Pascal/Volta (compute < 7.0) were dropped from
# cu128+ wheels, so those cards need the cu126 build; Turing and newer take cu128.
TORCH_INDEX = {
    "nvidia_pascal": "https://download.pytorch.org/whl/cu126",
    "nvidia": "https://download.pytorch.org/whl/cu128",
    "amd_linux": "https://download.pytorch.org/whl/rocm6.4",
    "intel": "https://download.pytorch.org/whl/xpu",
}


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
    """torch version + build tags (cuda / hip / xpu) read from torch/version.py without importing torch."""
    out = {"installed": False, "version": None, "cuda": None, "hip": None, "xpu": None}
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
        for key in ("cuda", "hip", "xpu"):
            # torch >= 2.6 writes annotated lines (`cuda: Optional[str] = '12.8'`); older builds `cuda = '12.4'`.
            # Matching only the plain form made a CUDA torch look like a CPU build -> the whole plan fell back
            # to CPU and torch was reinstalled on every start.
            m = re.search(rf"^{key}\s*(?::[^=\n]+)?=\s*(None|['\"]?[\w.+-]+)", txt, flags=re.M)
            if m:
                out[key] = None if m.group(1) == "None" else m.group(1).strip("'\"")
    except Exception:  # noqa: BLE001
        pass
    return out


def _nvidia_smi() -> tuple[str, float, str | None] | None:
    """(name, vram_gb, compute_cap) from nvidia-smi, or None when there is no working NVIDIA driver."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    for fields in ("name,memory.total,compute_cap", "name,memory.total"):
        try:
            r = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=8)
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                vram = round(float(parts[1]) / 1024.0, 1)
                cc = parts[2] if len(parts) > 2 and re.match(r"^\d+\.\d+$", parts[2]) else None
                return parts[0], vram, cc
        except Exception:  # noqa: BLE001
            continue
    return None


def _vendor_of(name: str) -> str:
    n = (name or "").lower()
    if "nvidia" in n or "geforce" in n or "quadro" in n or "tesla" in n:
        return "nvidia"
    if "amd" in n or "radeon" in n or "firepro" in n:
        return "amd"
    if "intel" in n:
        return "intel"
    return ""


def _windows_video_controllers() -> list[tuple[str, float]]:
    """(name, vram_gb) for every display adapter, via CIM (used when nvidia-smi is missing)."""
    try:
        ps = ("Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=10)
        out = []
        for line in (r.stdout or "").splitlines():
            if "|" in line:
                name, ram = line.rsplit("|", 1)
                try:
                    gb = round(float(ram) / 1e9, 1)
                except ValueError:
                    gb = 0.0
                if name.strip():
                    out.append((name.strip(), gb))
        return out
    except Exception:  # noqa: BLE001
        return []


def _linux_drm_gpus() -> list[dict]:
    """AMD / Intel GPUs from /sys/class/drm (used when nvidia-smi is missing)."""
    out = []
    try:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            dev = card / "device"
            try:
                vid = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            vendor = {"0x1002": "amd", "0x8086": "intel", "0x10de": "nvidia"}.get(vid)
            if not vendor:
                continue
            vram = 0.0
            try:
                vram = round(int((dev / "mem_info_vram_total").read_text().strip()) / 1e9, 1)
            except Exception:  # noqa: BLE001
                pass
            out.append({"vendor": vendor, "name": f"{vendor.upper()} GPU", "vram_gb": vram})
    except Exception:  # noqa: BLE001
        pass
    return out


def _detect_gpu() -> dict:
    gpu = {"vendor": "none", "name": "", "vram_gb": 0.0, "compute_cap": None, "driver_ok": False}
    nv = _nvidia_smi()
    if nv:
        gpu.update(vendor="nvidia", name=nv[0], vram_gb=nv[1], compute_cap=nv[2], driver_ok=True)
        return gpu
    if sys.platform == "darwin" and platform.machine() in ("arm64", "aarch64"):
        gpu.update(vendor="apple", name="Apple Silicon GPU", vram_gb=_ram_gb(), driver_ok=True)
        return gpu
    found: list[dict] = []
    if sys.platform == "win32":
        for name, gb in _windows_video_controllers():
            v = _vendor_of(name)
            if v:
                found.append({"vendor": v, "name": name, "vram_gb": gb})
    elif sys.platform.startswith("linux"):
        found = _linux_drm_gpus()
    if found:
        order = {"amd": 0, "nvidia": 1, "intel": 2}   # prefer a discrete card over an iGPU
        best = sorted(found, key=lambda g: order.get(g["vendor"], 9))[0]
        gpu.update(vendor=best["vendor"], name=best["name"], vram_gb=float(best.get("vram_gb") or 0.0), driver_ok=False)
    return gpu


def _llama_info(vendor: str) -> dict:
    """Is llama-cpp-python installed, and was it built with GPU offload?"""
    out = {"installed": False, "gpu_offload": False, "backend": "cpu"}
    try:
        if importlib.util.find_spec("llama_cpp") is None:
            return out
    except Exception:  # noqa: BLE001
        return out
    out["installed"] = True
    try:
        from . import deps

        deps.preload_cuda_libs()                  # a CUDA wheel links torch's bundled CUDA runtime libs
        import llama_cpp

        fn = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        ok = bool(fn()) if fn else False
    except Exception:  # noqa: BLE001
        ok = False
    out["gpu_offload"] = ok
    if ok:
        out["backend"] = {"nvidia": "cuda", "amd": "rocm" if sys.platform.startswith("linux") else "vulkan",
                          "intel": "vulkan", "apple": "metal"}.get(vendor, "vulkan")
    return out


def _torch_cuda_probe() -> tuple[bool, str]:
    """Ask torch itself whether CUDA really works (a CUDA build can still fail on an old driver or a broken
    runtime). Runs in a subprocess: detection never imports torch unless a CUDA build is installed."""
    code = "import torch\nprint('CUDA_OK' if torch.cuda.is_available() else 'CUDA_NO')\n"
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    except Exception as exc:  # noqa: BLE001
        return False, f"probe failed: {exc}"
    if "CUDA_OK" in (r.stdout or ""):
        return True, ""
    lines = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
    return False, (lines[-1][:200] if lines else "torch.cuda.is_available() is False")


@lru_cache(maxsize=1)
def detect() -> dict:
    """Machine summary: OS, CPU cores, RAM, GPU vendor, torch build, llama.cpp backend (cached per process)."""
    gpu = _detect_gpu()
    ti = _torch_info()
    apple = sys.platform == "darwin" and platform.machine() in ("arm64", "aarch64")
    vendor = gpu["vendor"]
    cuda_ok, cuda_err = True, ""
    if ti["cuda"] and vendor == "nvidia":
        cuda_ok, cuda_err = _torch_cuda_probe()      # cached with detect(): runs once per process
    if ti["cuda"] and vendor == "nvidia" and cuda_ok:
        build, tdev = "cuda", "cuda"
    elif ti["hip"] and vendor == "amd":
        build, tdev = "rocm", "cuda"          # ROCm builds expose the device as "cuda" in PyTorch
    elif ti["xpu"] and vendor == "intel":
        build, tdev = "xpu", "xpu"
    elif apple and ti["installed"]:
        build, tdev = "mps", "mps"
    else:
        build = "cuda" if ti["cuda"] else "rocm" if ti["hip"] else "xpu" if ti["xpu"] else "cpu"
        tdev = "cpu"
    ti = dict(ti, build=build, device=tdev, cuda_ok=cuda_ok, cuda_error=cuda_err)
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": _ram_gb(),
        "gpu": gpu,
        "torch": ti,
        "llama": _llama_info(vendor),
    }


# -------------------------------------------------------------------- profile
def _llm_layers_for(cfg, mem: float) -> int:
    """How many of the translator's layers fit on the GPU (-1 = all of them).

    Partial offload: llama.cpp keeps `n_gpu_layers` blocks in VRAM and runs the rest on CPU,
    so a 4 GB card still gets most of the speed-up.
    """
    total = int(cfg.get("hardware.llm_layers", 28))
    per = float(cfg.get("hardware.llm_layer_gb", 0.185))
    reserve = float(cfg.get("hardware.llm_reserve_gb", 1.5))
    kv = float(cfg.get("hardware.llm_kv_gb", 1.2))
    min_layers = int(cfg.get("hardware.llm_min_layers", 4))
    if total <= 0 or per <= 0:
        return 0
    if mem >= total * per + kv:
        return -1
    n = int((mem - reserve) / per)
    if n < min_layers:
        return 0
    return min(n, total - 1)


def tier_for(vram_gb: float, vendor: str = "none") -> str:
    """VRAM tier bucket: cpu | 6g | 8g | 12g | 16g | 24g (Apple unified memory counts as VRAM)."""
    v = float(vram_gb or 0.0)
    if vendor == "none" or v <= 0.0:
        return "cpu"
    if v >= 20.0:
        return "24g"
    if v >= 14.0:
        return "16g"
    if v >= 10.0:
        return "12g"
    if v >= 7.0:
        return "8g"
    if v >= 4.5:
        return "6g"
    return "cpu"


def lipsync_engine(vram_gb: float, vendor: str = "none") -> str:
    """Preferred lip-sync engine for a card: 'musetalk' on 6-16 GB GPUs (MuseTalk 1.5, MIT, ~4-7 GB),
    'latentsync' on 20 GB+ (LatentSync 1.6, 512 px, ~18 GB), '' on CPU / Apple Silicon (both are CUDA-only)."""
    if vendor in ("none", "apple", ""):
        return ""
    tier = tier_for(vram_gb, vendor)
    return {"6g": "musetalk", "8g": "musetalk", "12g": "musetalk", "16g": "musetalk", "24g": "latentsync"}.get(tier, "")


# What each VRAM tier runs (one model at a time; stages free VRAM in between). See docs/BLUEPRINT.md.
TIER_PLANS: dict[str, dict] = {
    "cpu": {"asr": "large-v3-turbo/int8", "translate": "Hy-MT3-1.8B Q4_K_M (or 7B partial offload)",
            "tts": "voxcpm on CPU when RAM >= 12 GB, else edge draft", "lipsync": "", "bed": "htdemucs (CPU)"},
    "6g": {"asr": "large-v3-turbo/int8", "translate": "Hy-MT3-1.8B Q4_K_M (or 7B partial offload)",
           "tts": "chatterbox (0.5B, ~2-4 GB) or voxcpm on CPU RAM",
           "lipsync": "musetalk-1.5 (fp16, batch <= 4)", "bed": "htdemucs"},
    "8g": {"asr": "large-v3-turbo/fp16", "translate": "Hy-MT3-7B Q4_K_M (~7 GB @ 8K)",
           "tts": "voxcpm (borderline) or chatterbox", "lipsync": "musetalk-1.5 (fp16) or latentsync-1.5 (deepcache)",
           "bed": "htdemucs_ft"},
    "12g": {"asr": "large-v3-turbo/fp16", "translate": "Hy-MT3-7B Q8_0 (~10.6 GB @ 8K)",
            "tts": "voxcpm (or maya2-native for hi/bn/indic)", "lipsync": "musetalk-1.5 (fp16) or latentsync-1.5 (deepcache)",
            "bed": "htdemucs_ft"},
    "16g": {"asr": "large-v3-turbo/fp16", "translate": "Hy-MT3-7B Q8_0",
            "tts": "voxcpm (or maya2-native for hi/bn/indic)",
            "lipsync": "musetalk-1.5 (fp16) - latentsync-1.6 needs 18 GB", "bed": "htdemucs_ft"},
    "24g": {"asr": "large-v3-turbo/fp16", "translate": "Hy-MT3-30B-A3B Q4_K_M (~21 GB)",
            "tts": "voxcpm (or maya2-native for hi/bn/indic)", "lipsync": "latentsync-1.6 (512 px) or musetalk-1.5",
            "bed": "htdemucs_ft"},
}


def stage_plan(vram_gb: float, vendor: str = "none", noncommercial: bool = False) -> dict:
    """Per-stage recommendation for this machine's VRAM tier (student mode adds the non-commercial options)."""
    tier = tier_for(vram_gb, vendor)
    plan = dict(TIER_PLANS[tier])
    if noncommercial:
        plan["tts"] = (plan["tts"]
                       + "; student mode: + XTTS-v2 clone (CPML) on >= 3 GB GPUs / CPU, MMS-TTS open draft (ur + Indic)")
        plan["bed"] = plan["bed"] + " or Mel-Band RoFormer"
    plan.update(tier=tier, vram_gb=round(float(vram_gb or 0.0), 1),
                license="any" if noncommercial else "permissive")
    return plan


def _compute_cap(gpu: dict) -> float | None:
    """NVIDIA compute capability as a float (6.1, 7.5, 8.6 ...), or None when unknown."""
    try:
        cc = gpu.get("compute_cap")
        return float(cc) if cc is not None else None
    except (TypeError, ValueError):
        return None


def resolve(cfg, info: dict | None = None) -> dict:
    """Resolve every `auto` hardware setting in cfg and return the per-stage plan.

    Explicit values in cfg always win; only "auto" (or None) is decided here.
    """
    info = info or detect()
    gpu = info.get("gpu") or {}
    vendor = str(gpu.get("vendor", "none"))
    vram = float(gpu.get("vram_gb") or 0.0)
    ti = info.get("torch") or {}
    llama = info.get("llama") or {}
    mem = vram                                    # Apple: vram_gb is unified memory
    avail_dev = str(ti.get("device", "cpu"))
    clone_min = float(cfg.get("hardware.min_vram_clone_gb", 7.5))
    asr_fp16_min = float(cfg.get("hardware.min_vram_asr_fp16_gb", 4.0))
    dia_min = float(cfg.get("hardware.min_vram_diarize_gb", 3.0))
    gpu_min = float(cfg.get("hardware.min_vram_gpu_gb", 3.0))

    want_dev = str(cfg.get("device", "auto") or "auto").strip().lower()
    fallback = False
    if want_dev == "auto":
        device = avail_dev
    else:
        device = want_dev
        if device != "cpu" and device != avail_dev:
            device, fallback = "cpu", True

    # ASR (CTranslate2): CUDA or CPU only, and only an NVIDIA CUDA build counts
    asr_dev = str(cfg.get("asr.device", "auto") or "auto").strip().lower()
    if asr_dev == "auto":
        asr_dev = "cuda" if (device == "cuda" and vendor == "nvidia") else "cpu"
    elif asr_dev not in ("cuda", "cpu"):
        asr_dev = "cpu"
    asr_ct = str(cfg.get("asr.compute_type", "auto") or "auto").strip().lower()
    if asr_ct == "auto":
        if asr_dev == "cuda":
            cc = _compute_cap(gpu)
            if cc is not None and cc < 7.0:
                asr_ct = "int8_float32"      # Pascal (6.1): CTranslate2 has no fp16 / int8_float16 kernels
            else:
                asr_ct = "float16" if vram >= asr_fp16_min else "int8_float16"
        else:
            asr_ct = "int8"

    # Diarize (PyTorch): follow the torch device when there is enough memory
    dia_dev = str(cfg.get("diarize.device", "auto") or "auto").strip().lower()
    if dia_dev == "auto":
        dia_dev = device if (device != "cpu" and mem >= dia_min) else "cpu"

    # TTS: zero-shot clone. Enough VRAM -> clone on the GPU. A real GPU that is too small for the clone
    # (VRAM < clone_min) but enough system RAM -> clone on the CPU, weights live in RAM (slow, but the
    # original voice is kept) instead of Edge draft. Non-VoxCPM2 language / too little RAM -> Edge draft.
    tts = str(cfg.get("tts.backend", "auto") or "auto").strip().lower()
    target = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
    ram = float(info.get("ram_gb") or 0.0)
    ram_min = float(cfg.get("hardware.min_ram_clone_gb", 12.0))
    cpu_clone = bool(cfg.get("tts.cpu_clone", True))
    tts_dev_cfg = str(cfg.get("tts.device", "auto") or "auto").strip().lower()
    nc = allow_noncommercial(cfg)                 # student mode: non-commercial open weights allowed
    tts_device = ""
    gpu_clone = device != "cpu" and mem >= clone_min and clone_supported(target)
    ram_clone = cpu_clone and clone_supported(target) and ram >= ram_min
    if tts == "auto":
        if gpu_clone and tts_dev_cfg != "cpu":
            tts, tts_device = "voxcpm", device
        elif tts_dev_cfg == "cpu" and ram_clone:
            tts, tts_device = "voxcpm", "cpu"                  # explicit opt-in (e.g. CPU-only PC with lots of RAM)
        elif device != "cpu" and mem >= 5.0 and clone_supported(target):
            tts, tts_device = "chatterbox", device             # 6 GB class: the 0.5B clone fits the GPU
        elif device != "cpu" and ram_clone:
            tts, tts_device = "voxcpm", "cpu"                  # GPU too small even for chatterbox -> system RAM
        elif device == "cuda" and vendor == "nvidia" and mem >= 10.0 and maya_supported(target):
            # voice fleet: Maya 2 Native (Apache-2.0) fills the languages the main vehicle lacks
            # (Bengali, Assamese, Gujarati, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu)
            tts, tts_device = "maya", "cuda"
        elif nc and xtts_supported(target) and ((device != "cpu" and mem >= 3.0) or (device == "cpu" and ram >= 6.0)):
            tts, tts_device = "xtts", (device if device != "cpu" else "cpu")   # student mode: small-GPU / CPU clone (CPML)
        elif nc and mms_supported(target):
            tts, tts_device = "mms", "cpu"                     # student mode: open draft voice (CC-BY-NC), fully local
        else:
            tts, tts_device = "edge", ""
    elif tts in ("voxcpm", "chatterbox", "xtts", "maya"):
        tts_device = "cpu" if tts_dev_cfg == "cpu" else device
    elif tts == "mms":
        tts_device = "cpu"
    else:
        tts_device = ""

    # Translator (llama.cpp): its own GPU probe; full or partial layer offload
    llm_ok = bool(llama.get("gpu_offload")) and vendor != "none" and mem > 0
    layers_cfg = cfg.get("translate.n_gpu_layers", "auto")
    if layers_cfg in ("auto", None):
        layers = _llm_layers_for(cfg, mem) if llm_ok else 0
    else:
        layers = int(layers_cfg)

    cfg.set("device", device)
    cfg.set("asr.device", asr_dev)
    cfg.set("asr.compute_type", asr_ct)
    cfg.set("diarize.device", dia_dev)
    cfg.set("tts.backend", tts)
    cfg.set("tts.device", tts_device)
    cfg.set("translate.n_gpu_layers", layers)

    cuda_build_unusable = bool(ti.get("cuda") and ti.get("cuda_ok") is False)
    needs_gpu_install = bool(
        vendor in ("nvidia", "amd", "intel") and device == "cpu" and gpu.get("driver_ok") and mem >= gpu_min
        and not cuda_build_unusable
    )
    tier = tier_for(vram if vendor != "none" else 0.0, vendor)
    return {
        "device": device, "torch_build": ti.get("build", "cpu"),
        "asr_device": asr_dev, "asr_compute_type": asr_ct, "diarize_device": dia_dev,
        "tts_backend": tts, "tts_device": tts_device, "llm_gpu_layers": layers,
        "llm_backend": (llama.get("backend", "cpu") if llm_ok else "cpu"), "llm_gpu_offload": llm_ok,
        "vendor": vendor, "gpu_kind": vendor, "gpu_name": gpu.get("name", ""), "vram_gb": vram,
        "compute_cap": gpu.get("compute_cap"), "driver_ok": bool(gpu.get("driver_ok")),
        "cuda_error": str(ti.get("cuda_error", "") or ""),
        "torch": ti, "llama": llama, "needs_gpu_install": needs_gpu_install,
        "ram_gb": float(info.get("ram_gb") or 0.0), "cpu_count": int(info.get("cpu_count") or 1),
        "fallback": fallback, "info": info, "license": "any" if nc else "permissive",
        "tier": tier, "lipsync_engine": lipsync_engine(vram if vendor != "none" else 0.0, vendor),
        "plan": stage_plan(vram if vendor != "none" else 0.0, vendor, noncommercial=nc),
    }


def describe(p: dict) -> str:
    """One-line summary for logs, e.g. '[auto] device=cuda [RTX 3060 (12.0 GB)] | asr=cuda/float16 | ...'."""
    vendor = p.get("vendor", p.get("gpu_kind", "none"))
    if vendor == "none":
        gpu = "no GPU"
    elif vendor == "apple":
        gpu = f"{p.get('gpu_name') or 'Apple Silicon'} ({p.get('ram_gb', 0):.0f} GB unified)"
    else:
        gpu = f"{p.get('gpu_name') or vendor} ({p.get('vram_gb', 0.0):.1f} GB)"
    tts_txt = str(p["tts_backend"])
    if p.get("tts_device") == "cpu" and p.get("device") != "cpu":
        tts_txt += "(cpu-ram)"
    s = (f"device={p['device']} [{gpu}] | tier={p.get('tier', tier_for(p.get('vram_gb', 0.0), vendor))} | "
         f"asr={p['asr_device']}/{p['asr_compute_type']} | "
         f"diarize={p['diarize_device']} | translate={p.get('llm_backend', 'cpu')} layers={p['llm_gpu_layers']} | "
         f"tts={tts_txt} | lipsync={p.get('lipsync_engine') or 'off'}")
    if p.get("fallback"):
        s += " | requested device unavailable -> cpu"
    if p.get("cuda_error"):
        s += f" | CUDA torch present but unusable ({p['cuda_error']})"
    if p.get("needs_gpu_install"):
        s += " | GPU idle: run `duborchestra doctor --install-gpu`"
    if p.get("license") == "any":
        s += " | licenses=any (student mode: non-commercial weights allowed)"
    return s


def wheel_plan(info: dict | None = None, cfg=None) -> dict | None:
    """Which PyTorch wheel (if any) would unlock the GPU on this machine. None = nothing to do."""
    info = info or detect()
    gpu = info.get("gpu") or {}
    vendor = str(gpu.get("vendor", "none"))
    ti = info.get("torch") or {}
    if vendor == "nvidia":
        if ti.get("device") == "cuda":
            return None
        if ti.get("cuda") and ti.get("cuda_ok", True) is False:
            # a CUDA build is already installed but torch cannot use the GPU (driver/runtime) - reinstalling
            # the same wheel every start would only loop
            return None
        cc_f = _compute_cap(gpu)
        if cc_f is not None and cc_f < 7.0:
            key, url = "cu126", TORCH_INDEX["nvidia_pascal"]
        else:
            key, url = "cu128", TORCH_INDEX["nvidia"]
        return {"package": "torch", "index_url": url, "wheel": key,
                "reason": f"{gpu.get('name') or 'NVIDIA GPU'} (compute {gpu.get('compute_cap') or '?'}) needs a CUDA torch build ({key})"}
    if vendor == "amd":
        if ti.get("device") == "cuda":
            return None
        if sys.platform.startswith("linux") and gpu.get("driver_ok"):
            return {"package": "torch", "index_url": TORCH_INDEX["amd_linux"], "wheel": "rocm",
                    "reason": f"{gpu.get('name') or 'AMD GPU'} needs a ROCm torch build (Linux)"}
        return None
    if vendor == "intel":
        if ti.get("device") == "xpu":
            return None
        return {"package": "torch", "index_url": TORCH_INDEX["intel"], "wheel": "xpu",
                "reason": f"{gpu.get('name') or 'Intel GPU'} needs an XPU torch build"}
    return None
