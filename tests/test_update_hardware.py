"""Tests for hardware auto-adaptation, dependency auto-install, the job lock, guarded auto-update and CLI defaults."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import cli, deps, hardware, update  # noqa: E402
from duborchestra.config import Config  # noqa: E402

GIT = shutil.which("git")


def git(cwd, *args):
    r = subprocess.run([GIT, "-C", str(cwd), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def _info(vendor="none", vram=0.0, cc=None, tdev="cpu", build="cpu", llama=False, driver_ok=True, ram=16.0):
    if vendor == "apple":
        tdev, build = "mps", "mps"
    backend = "cpu"
    if llama:
        backend = {"nvidia": "cuda", "amd": "vulkan", "intel": "vulkan", "apple": "metal"}.get(vendor, "cpu")
    return {
        "os": "Test", "machine": "x", "python": "3.11", "cpu_count": 8, "ram_gb": ram,
        "gpu": {"vendor": vendor, "name": "Test GPU" if vendor != "none" else "", "vram_gb": vram,
                "compute_cap": cc, "driver_ok": driver_ok},
        "torch": {"installed": True, "version": "2.10.0",
                  "cuda": "12.6" if build == "cuda" else None,
                  "hip": "6.4" if build == "rocm" else None,
                  "xpu": "2026.0" if build == "xpu" else None,
                  "build": build, "device": tdev},
        "llama": {"installed": llama, "gpu_offload": llama, "backend": backend},
    }


class _FakeDetect:
    """Stands in for the lru_cached hardware.detect() in tests."""

    def __init__(self, info):
        self.info = info
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.info

    def cache_clear(self):
        pass


class TestHardwareProfile(unittest.TestCase):
    def test_nvidia_12gb_full_stack(self):
        p = hardware.resolve(Config(), _info("nvidia", 12.0, cc="8.6", tdev="cuda", build="cuda", llama=True))
        self.assertEqual((p["device"], p["torch_build"], p["asr_device"], p["asr_compute_type"], p["diarize_device"],
                          p["tts_backend"], p["llm_gpu_layers"], p["llm_backend"]),
                         ("cuda", "cuda", "cuda", "float16", "cuda", "voxcpm", -1, "cuda"))

    def test_nvidia_6gb_partial_llm(self):
        p = hardware.resolve(Config(), _info("nvidia", 6.0, cc="7.5", tdev="cuda", build="cuda", llama=True))
        # 6 GB < 7.5 GB: VoxCPM2 does not fit on the card -> the 0.5B Chatterbox clone (~2-4 GB) runs
        # on the GPU instead of falling back to a slow CPU clone or the Edge draft
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("chatterbox", "cuda"))
        self.assertIn("tts=chatterbox", hardware.describe(p))
        self.assertEqual(p["tier"], "6g")
        self.assertEqual(p["asr_compute_type"], "float16")
        self.assertGreater(p["llm_gpu_layers"], 15)         # partial offload (~24 of 28 blocks)
        self.assertLess(p["llm_gpu_layers"], 28)
        self.assertFalse(p["needs_gpu_install"])

    def test_nvidia_4gb_partial_llm(self):
        p = hardware.resolve(Config(), _info("nvidia", 4.0, cc="7.5", tdev="cuda", build="cuda", llama=True))
        self.assertEqual(p["asr_compute_type"], "float16")
        self.assertGreater(p["llm_gpu_layers"], 8)          # ~13 of 28 blocks
        self.assertLess(p["llm_gpu_layers"], 20)
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("voxcpm", "cpu"))   # clone in RAM, not Edge draft

    def test_nvidia_2gb_pascal(self):
        p = hardware.resolve(Config(), _info("nvidia", 2.0, cc="6.1", tdev="cuda", build="cuda", llama=True))
        self.assertEqual(p["device"], "cuda")
        # Pascal (6.1) has no fp16 kernels: CTranslate2 on an MX250 rejects float16 AND int8_float16
        # ("Requested float16 compute type, but the target device ... do not support ...") -> int8_float32
        self.assertEqual(p["asr_compute_type"], "int8_float32")
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("voxcpm", "cpu"))   # clone in RAM, not Edge draft
        self.assertEqual(p["llm_gpu_layers"], 0)            # < llm_min_layers -> not worth offloading

    def test_clone_in_system_ram_when_gpu_is_too_small(self):
        # 4 GB card (< 5 GB for Chatterbox) + 16 GB RAM: the VoxCPM2 clone runs on the CPU in system RAM
        p = hardware.resolve(Config(), _info("nvidia", 4.0, cc="7.5", tdev="cuda", build="cuda", llama=True, ram=16.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("voxcpm", "cpu"))
        self.assertIn("tts=voxcpm(cpu-ram)", hardware.describe(p))
        # not enough system RAM for the CPU clone -> Edge draft
        p2 = hardware.resolve(Config(), _info("nvidia", 4.0, cc="7.5", tdev="cuda", build="cuda", llama=True, ram=8.0))
        self.assertEqual(p2["tts_backend"], "edge")
        # opted out of the slow CPU clone -> Edge draft (Chatterbox still needs >= 5 GB of VRAM)
        p3 = hardware.resolve(Config({"tts": {"cpu_clone": False}}),
                              _info("nvidia", 4.0, cc="7.5", tdev="cuda", build="cuda", llama=True, ram=32.0))
        self.assertEqual(p3["tts_backend"], "edge")
        # 6 GB card: Chatterbox fits the GPU, so neither the CPU clone nor Edge is needed
        p3b = hardware.resolve(Config(), _info("nvidia", 6.0, cc="7.5", tdev="cuda", build="cuda", llama=True, ram=8.0))
        self.assertEqual((p3b["tts_backend"], p3b["tts_device"]), ("chatterbox", "cuda"))
        # big GPU always clones on the card, never on the CPU
        p4 = hardware.resolve(Config(), _info("nvidia", 12.0, cc="8.6", tdev="cuda", build="cuda", llama=True, ram=32.0))
        self.assertEqual((p4["tts_backend"], p4["tts_device"]), ("voxcpm", "cuda"))
        # CPU-only PC: Edge draft by default; CPU clone only when explicitly asked (tts.device: cpu)
        self.assertEqual(hardware.resolve(Config(), _info(ram=32.0))["tts_backend"], "edge")
        p6 = hardware.resolve(Config({"tts": {"device": "cpu"}}), _info(ram=32.0))
        self.assertEqual((p6["tts_backend"], p6["tts_device"]), ("voxcpm", "cpu"))
        # Bengali has no VoxCPM2 voice -> never cloned, not even in RAM or with Chatterbox
        p7 = hardware.resolve(Config({"target_lang": "bn"}),
                              _info("nvidia", 6.0, cc="7.5", tdev="cuda", build="cuda", llama=True, ram=32.0))
        self.assertEqual(p7["tts_backend"], "edge")
        # explicit tts.device: cpu on a big GPU forces the RAM clone
        p8 = hardware.resolve(Config({"tts": {"device": "cpu"}}),
                              _info("nvidia", 12.0, cc="8.6", tdev="cuda", build="cuda", llama=True, ram=16.0))
        self.assertEqual((p8["tts_backend"], p8["tts_device"]), ("voxcpm", "cpu"))

    def test_nvidia_with_cpu_torch_needs_gpu_install(self):
        p = hardware.resolve(Config(), _info("nvidia", 6.0, cc="7.5", tdev="cpu", build="cpu", llama=False))
        self.assertEqual((p["device"], p["asr_device"], p["asr_compute_type"], p["diarize_device"], p["tts_backend"],
                          p["llm_gpu_layers"]), ("cpu", "cpu", "int8", "cpu", "edge", 0))
        self.assertTrue(p["needs_gpu_install"])
        self.assertIn("GPU idle", hardware.describe(p))

    def test_nvidia_2gb_cpu_torch_no_install_nag(self):
        p = hardware.resolve(Config(), _info("nvidia", 2.0, cc="6.1", tdev="cpu", build="cpu"))
        self.assertFalse(p["needs_gpu_install"])            # below min_vram_gpu_gb

    def test_amd_rocm_torch(self):
        p = hardware.resolve(Config(), _info("amd", 8.0, tdev="cuda", build="rocm", llama=True))
        self.assertEqual(p["device"], "cuda")
        self.assertEqual(p["torch_build"], "rocm")
        self.assertEqual(p["asr_device"], "cpu")            # CTranslate2 has no ROCm backend
        self.assertEqual(p["asr_compute_type"], "int8")
        self.assertEqual(p["diarize_device"], "cuda")
        self.assertEqual(p["tts_backend"], "voxcpm")
        self.assertEqual(p["llm_gpu_layers"], -1)

    def test_amd_vulkan_llama_cpu_torch(self):
        p = hardware.resolve(Config(), _info("amd", 8.0, tdev="cpu", build="cpu", llama=True))
        self.assertEqual((p["device"], p["diarize_device"], p["tts_backend"], p["llm_gpu_layers"], p["llm_backend"]),
                         ("cpu", "cpu", "edge", -1, "vulkan"))
        self.assertTrue(p["needs_gpu_install"])

    def test_intel_xpu(self):
        p = hardware.resolve(Config(), _info("intel", 16.0, tdev="xpu", build="xpu", llama=True))
        self.assertEqual((p["device"], p["asr_device"], p["diarize_device"], p["tts_backend"], p["llm_gpu_layers"]),
                         ("xpu", "cpu", "xpu", "voxcpm", -1))

    def test_apple_mps(self):
        p = hardware.resolve(Config(), _info("apple", 16.0, llama=True, ram=16.0))
        self.assertEqual((p["device"], p["torch_build"], p["asr_device"], p["diarize_device"], p["tts_backend"],
                          p["llm_backend"]), ("mps", "mps", "cpu", "mps", "voxcpm", "metal"))

    def test_apple_mps_small_memory(self):
        p = hardware.resolve(Config(), _info("apple", 6.0, llama=True, ram=6.0))
        # 6 GB unified memory: VoxCPM2 (8 GB) does not fit, the 0.5B Chatterbox clone does
        self.assertEqual((p["device"], p["diarize_device"], p["tts_backend"]), ("mps", "mps", "chatterbox"))

    def test_auto_cpu_only(self):
        p = hardware.resolve(Config(), _info())
        self.assertEqual((p["device"], p["asr_device"], p["asr_compute_type"], p["diarize_device"], p["tts_backend"],
                          p["llm_gpu_layers"], p["llm_backend"]), ("cpu", "cpu", "int8", "cpu", "edge", 0, "cpu"))

    def test_explicit_values_win(self):
        cfg = Config({"device": "cpu", "tts": {"backend": "voxcpm"}, "asr": {"compute_type": "float32"},
                      "diarize": {"device": "cpu"}, "translate": {"n_gpu_layers": 5}})
        p = hardware.resolve(cfg, _info("nvidia", 12.0, cc="8.6", tdev="cuda", build="cuda", llama=True))
        self.assertEqual((p["device"], p["asr_compute_type"], p["diarize_device"], p["tts_backend"], p["llm_gpu_layers"]),
                         ("cpu", "float32", "cpu", "voxcpm", 5))
        self.assertFalse(p["fallback"])

    def test_cuda_requested_without_gpu_falls_back(self):
        p = hardware.resolve(Config({"device": "cuda"}), _info())
        self.assertEqual(p["device"], "cpu")
        self.assertTrue(p["fallback"])
        self.assertIn("unavailable -> cpu", hardware.describe(p))

    def test_describe(self):
        p = hardware.resolve(Config(), _info("nvidia", 12.0, cc="8.6", tdev="cuda", build="cuda", llama=True))
        s = hardware.describe(p)
        self.assertIn("device=cuda", s)
        self.assertIn("tts=voxcpm", s)
        self.assertIn("translate=cuda layers=-1", s)

    def test_detect_runs(self):
        hardware.detect.cache_clear()
        info = hardware.detect()
        self.assertGreater(info["cpu_count"], 0)
        self.assertIn(info["gpu"]["vendor"], ("nvidia", "amd", "intel", "apple", "none"))
        self.assertIn(info["torch"]["device"], ("cuda", "xpu", "mps", "cpu"))
        self.assertIn(info["llama"]["backend"], ("cuda", "vulkan", "rocm", "sycl", "metal", "cpu"))

    def test_torch_info_reads_annotated_and_plain_version_py(self):
        # torch >= 2.6 writes `cuda: Optional[str] = '12.8'`; older builds wrote `cuda = '12.4'`. Both must parse,
        # otherwise a CUDA torch looks like a CPU build and the whole plan falls back to CPU (Kaggle T4 bug).
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "torch"
            d.mkdir()
            fake = SimpleNamespace(submodule_search_locations=[str(d)])
            with mock.patch.object(hardware.importlib.util, "find_spec", lambda name: fake if name == "torch" else None):
                (d / "version.py").write_text(
                    "from typing import Optional\n__version__ = '2.8.0+cu128'\ndebug = False\n"
                    "cuda: Optional[str] = '12.8'\nhip: Optional[str] = None\nxpu: Optional[str] = None\n",
                    encoding="utf-8")
                ti = hardware._torch_info()
                self.assertEqual((ti["version"], ti["cuda"], ti["hip"], ti["xpu"]), ("2.8.0+cu128", "12.8", None, None))
                (d / "version.py").write_text("__version__ = '2.4.0+cu124'\ncuda = '12.4'\nhip = None\n", encoding="utf-8")
                ti = hardware._torch_info()
                self.assertEqual((ti["version"], ti["cuda"], ti["hip"]), ("2.4.0+cu124", "12.4", None))
                (d / "version.py").write_text("__version__ = '2.10.0+cpu'\ncuda: Optional[str] = None\n", encoding="utf-8")
                ti = hardware._torch_info()
                self.assertIsNone(ti["cuda"])

    def test_detect_probes_cuda_runtime_and_falls_back_cleanly(self):
        gpu = {"vendor": "nvidia", "name": "Tesla T4", "vram_gb": 15.0, "compute_cap": "7.5", "driver_ok": True}
        ti = {"installed": True, "version": "2.8.0+cu128", "cuda": "12.8", "hip": None, "xpu": None}
        llama = {"installed": False, "gpu_offload": False, "backend": "cpu"}
        with mock.patch.object(hardware, "_detect_gpu", lambda: gpu), \
                mock.patch.object(hardware, "_torch_info", lambda: dict(ti)), \
                mock.patch.object(hardware, "_llama_info", lambda vendor: dict(llama)):
            with mock.patch.object(hardware, "_torch_cuda_probe", lambda: (True, "")):
                hardware.detect.cache_clear()
                info = hardware.detect()
                self.assertEqual((info["torch"]["build"], info["torch"]["device"], info["torch"]["cuda_ok"]),
                                 ("cuda", "cuda", True))
            with mock.patch.object(hardware, "_torch_cuda_probe", lambda: (False, "RuntimeError: no driver")):
                hardware.detect.cache_clear()
                info = hardware.detect()
                self.assertEqual((info["torch"]["build"], info["torch"]["device"], info["torch"]["cuda_ok"]),
                                 ("cuda", "cpu", False))
                self.assertIn("no driver", info["torch"]["cuda_error"])
        hardware.detect.cache_clear()

    def test_kaggle_t4_with_annotated_cuda_torch_uses_the_gpu(self):
        # Regression: torch >= 2.6 writes `cuda: Optional[str] = '12.8'` in version.py. The old parser only
        # matched `cuda = ...`, so on Kaggle the T4 was ignored (device=cpu, translate=cpu) and torch cu128
        # was reinstalled on every start. This mirrors that exact machine.
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "torch"
            d.mkdir()
            (d / "version.py").write_text(
                "from typing import Optional\n__version__ = '2.8.0+cu128'\ncuda: Optional[str] = '12.8'\n"
                "hip: Optional[str] = None\nxpu: Optional[str] = None\n", encoding="utf-8")
            fake_spec = SimpleNamespace(submodule_search_locations=[str(d)])
            gpu = {"vendor": "nvidia", "name": "Tesla T4", "vram_gb": 15.0, "compute_cap": "7.5", "driver_ok": True}
            llama = {"installed": True, "gpu_offload": True, "backend": "cuda"}
            with mock.patch.object(hardware.importlib.util, "find_spec",
                                   lambda name: fake_spec if name == "torch" else None), \
                    mock.patch.object(hardware, "_detect_gpu", lambda: gpu), \
                    mock.patch.object(hardware, "_llama_info", lambda vendor: llama), \
                    mock.patch.object(hardware, "_torch_cuda_probe", lambda: (True, "")):
                hardware.detect.cache_clear()
                info = hardware.detect()
                p = hardware.resolve(Config(), info)
                self.assertIsNone(hardware.wheel_plan(info))        # no torch reinstall
            hardware.detect.cache_clear()
        self.assertEqual((p["device"], p["torch_build"], p["asr_device"], p["asr_compute_type"],
                          p["diarize_device"], p["tts_backend"], p["llm_backend"], p["llm_gpu_layers"]),
                         ("cuda", "cuda", "cuda", "float16", "cuda", "voxcpm", "cuda", -1))
        self.assertFalse(p["needs_gpu_install"])
        self.assertIn("device=cuda [Tesla T4 (15.0 GB)]", hardware.describe(p))

    def test_cuda_torch_that_cannot_init_falls_back_without_reinstall_loop(self):
        info = _info("nvidia", 15.0, cc="7.5", tdev="cpu", build="cuda")
        info["torch"]["cuda_ok"] = False
        info["torch"]["cuda_error"] = "RuntimeError: Found no NVIDIA driver"
        p = hardware.resolve(Config(), info)
        self.assertEqual((p["device"], p["asr_device"], p["tts_backend"], p["llm_gpu_layers"]),
                         ("cpu", "cpu", "edge", 0))
        self.assertFalse(p["needs_gpu_install"])
        s = hardware.describe(p)
        self.assertIn("CUDA torch present but unusable", s)
        self.assertIn("Found no NVIDIA driver", s)
        self.assertIsNone(hardware.wheel_plan(info))        # never reinstall the same CUDA wheel in a loop

    def test_wheel_plan_pascal_vs_turing(self):
        p_pascal = hardware.wheel_plan(_info("nvidia", 4.0, cc="6.1", tdev="cpu", build="cpu"))
        self.assertEqual(p_pascal["wheel"], "cu126")
        self.assertIn("cu126", p_pascal["index_url"])
        p_turing = hardware.wheel_plan(_info("nvidia", 6.0, cc="7.5", tdev="cpu", build="cpu"))
        self.assertEqual(p_turing["wheel"], "cu128")
        self.assertIsNone(hardware.wheel_plan(_info("nvidia", 12.0, cc="8.6", tdev="cuda", build="cuda")))

    def test_wheel_plan_other_vendors(self):
        amd_linux = hardware.wheel_plan(_info("amd", 8.0, tdev="cpu", build="cpu"))
        if sys.platform.startswith("linux"):
            self.assertEqual(amd_linux["wheel"], "rocm")
        else:
            self.assertIsNone(amd_linux)                      # no official ROCm torch wheel on Windows
        self.assertEqual(hardware.wheel_plan(_info("intel", 16.0, tdev="cpu", build="cpu"))["wheel"], "xpu")
        self.assertIsNone(hardware.wheel_plan(_info("apple", 16.0)))
        self.assertIsNone(hardware.wheel_plan(_info()))


class TestDeps(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = Path(self.tmp.name)
        self.calls: list[list[str]] = []

        def runner(cmd, **kw):
            self.calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        self.runner = runner

    def tearDown(self):
        self.tmp.cleanup()

    def test_required_specs_follow_backends(self):
        edge = deps.required(["tts"], Config({"tts": {"backend": "edge"}}))
        self.assertIn(("edge_tts", "edge-tts>=7.0"), edge)
        vox = deps.required(["tts"], Config({"tts": {"backend": "voxcpm"}}))
        self.assertIn(("voxcpm", "voxcpm"), vox)
        self.assertIn(("soundfile", "soundfile"), vox)
        tr = deps.required(["translate"], Config({"translate": {"backend": "llama_cpp"}}))
        self.assertIn(("llama_cpp", "llama-cpp-python>=0.3"), tr)
        self.assertEqual(deps.required(["extract", "align"], Config()), [])
        # default bed is vocal-separated (Demucs); "none" / "original" need no extra package
        self.assertIn(("demucs", "demucs>=4.0"), deps.required(["render"], Config()))
        self.assertEqual(deps.required(["render"], Config({"render": {"bed": "none"}})), [])
        self.assertEqual(deps.required(["render"], Config({"render": {"bed": "original"}})), [])

    def test_missing_detects_only_absent_modules(self):
        miss = deps.missing([("json", "json"), ("dub_mod_that_does_not_exist_xyz", "nope")])
        self.assertEqual([m for m, _ in miss], ["dub_mod_that_does_not_exist_xyz"])

    def test_llama_probe_preloads_torch_cuda_libs(self):
        code = deps._probe_code("llama_cpp")
        self.assertIn("import llama_cpp", code)
        if sys.platform == "win32":
            # Python 3.8+ on Windows does not search PATH for LoadLibrary("cublas64_12.dll"): the probe
            # child preloads the CUDA DLLs itself before importing the module.
            self.assertIn("preload_cuda_libs", code)
            self.assertTrue(deps._probe_code("json").endswith("import json\n"))
        else:
            self.assertEqual(deps._probe_code("json"), "import json\n")
        with tempfile.TemporaryDirectory() as td:
            site = Path(td)
            lib = site / "nvidia" / "cuda_runtime" / "lib"
            lib.mkdir(parents=True)
            (site / "torch" / "lib").mkdir(parents=True)
            fake = SimpleNamespace(submodule_search_locations=[str(site / "torch")])
            with mock.patch.object(deps.importlib.util, "find_spec", lambda name: fake if name == "torch" else None):
                dirs = deps._cuda_lib_dirs()
                self.assertEqual(dirs, [site / "torch" / "lib", lib])
                with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/opt/x"}):
                    env = deps.cuda_lib_path_env()
                if sys.platform.startswith("linux"):
                    self.assertEqual(env["LD_LIBRARY_PATH"], f"{site / 'torch' / 'lib'}{os.pathsep}{lib}{os.pathsep}/opt/x")
                else:
                    self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/x")
        with mock.patch.object(deps, "_cuda_lib_dirs", lambda: []):
            self.assertEqual(deps.cuda_lib_path_env({"A": "1"}), {"A": "1"})
        deps.preload_cuda_libs()                 # must never raise (no CUDA libs / non-Linux)

    def test_ensure_installs_missing_with_venv_pip(self):
        cfg = Config({"workdir": str(self.cwd), "deps": {"auto_install": True, "auto_gpu_torch": False},
                      "tts": {"backend": "edge"}})
        with mock.patch.dict(deps.STAGE_SPECS, {"fake": [("dub_fake_mod_xyz", "dub-fake-pkg>=1.0")]}, clear=False):
            logs: list[str] = []
            out = deps.ensure(cfg, ["fake"], log=logs.append, runner=self.runner, info=_info())
        self.assertEqual(out["installed"], ["dub-fake-pkg>=1.0"])
        self.assertEqual(out["failed"], [])
        self.assertEqual(self.calls[0][:4], [sys.executable, "-m", "pip", "install"])
        self.assertEqual(self.calls[0][4], "dub-fake-pkg>=1.0")
        self.assertTrue(any("installing dub-fake-pkg>=1.0" in ln for ln in logs))
        self.assertTrue((self.cwd / deps.STATE_NAME).exists())

    def test_ensure_reports_failed_pip(self):
        cfg = Config({"workdir": str(self.cwd), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        bad = lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="ERROR: no matching distribution")
        with mock.patch.dict(deps.STAGE_SPECS, {"fake": [("dub_fake_mod_xyz", "dub-fake-pkg")]}, clear=False):
            out = deps.ensure(cfg, ["fake"], log=lambda *_: None, runner=bad, info=_info())
        self.assertEqual(out["failed"], ["dub-fake-pkg"])
        self.assertEqual(out["installed"], [])

    def test_ensure_disabled_by_config_and_env(self):
        cfg = Config({"workdir": str(self.cwd), "deps": {"auto_install": False}})
        out = deps.ensure(cfg, ["ui"], log=lambda *_: None, runner=self.runner, info=_info())
        self.assertTrue(out.get("disabled"))
        self.assertEqual(self.calls, [])
        cfg2 = Config({"workdir": str(self.cwd), "deps": {"auto_install": True}})
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_NO_INSTALL": "1"}):
            out2 = deps.ensure(cfg2, ["ui"], log=lambda *_: None, runner=self.runner, info=_info())
        self.assertTrue(out2.get("disabled"))
        self.assertEqual(self.calls, [])

    def test_ensure_auto_installs_gpu_torch_wheel(self):
        info = _info("nvidia", 8.0, cc="7.5", tdev="cpu", build="cpu")
        cfg = Config({"workdir": str(self.cwd), "deps": {"auto_install": True, "auto_gpu_torch": True}})
        fake_detect = _FakeDetect(info)
        with mock.patch.object(hardware, "detect", fake_detect):
            out = deps.ensure(cfg, [], log=lambda *_: None, runner=self.runner, info=info)
        self.assertEqual(out["gpu_torch"], "installed")
        self.assertIn("torch (cu128)", out["installed"])
        self.assertEqual(self.calls[0][:5], [sys.executable, "-m", "pip", "install", "torch"])
        self.assertIn("--index-url", self.calls[0])
        self.assertIn("cu128", " ".join(self.calls[0]))

    def test_ensure_skips_gpu_torch_for_small_card(self):
        info = _info("nvidia", 2.0, cc="6.1", tdev="cpu", build="cpu")
        cfg = Config({"workdir": str(self.cwd), "deps": {"auto_install": True, "auto_gpu_torch": True}})
        out = deps.ensure(cfg, [], log=lambda *_: None, runner=self.runner, info=info)
        self.assertEqual(out["gpu_torch"], None)
        self.assertIn("gpu-torch", out["skipped"])
        self.assertEqual(self.calls, [])

    def test_ensure_gpu_noop_on_cpu(self):
        with mock.patch.object(hardware, "detect", _FakeDetect(_info())):
            res = deps.ensure_gpu(Config(), log=lambda *_: None, runner=self.runner, yes=True)
        self.assertEqual(res["status"], "noop")
        self.assertEqual(self.calls, [])

    def test_ensure_gpu_installs_with_yes(self):
        info = _info("nvidia", 4.0, cc="6.1", tdev="cpu", build="cpu")
        with mock.patch.object(hardware, "detect", _FakeDetect(info)):
            res = deps.ensure_gpu(Config(), log=lambda *_: None, runner=self.runner, yes=True)
        self.assertEqual(res["status"], "installed")
        self.assertIn("cu126", " ".join(self.calls[0]))

    def test_ensure_gpu_needs_yes_without_tty(self):
        info = _info("nvidia", 4.0, cc="6.1", tdev="cpu", build="cpu")
        fake_stdin = SimpleNamespace(isatty=lambda: False)
        with mock.patch.object(hardware, "detect", _FakeDetect(info)), mock.patch.object(sys, "stdin", fake_stdin):
            res = deps.ensure_gpu(Config(), log=lambda *_: None, runner=self.runner, yes=False)
        self.assertEqual(res["status"], "needs_yes")
        self.assertEqual(self.calls, [])


@unittest.skipUnless(GIT, "git not installed")
class TestGuardedUpdate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.origin = self.base / "origin.git"
        subprocess.run([GIT, "init", "--bare", "-b", "main", str(self.origin)], check=True, capture_output=True)
        self.work = self.base / "work"
        subprocess.run([GIT, "clone", str(self.origin), str(self.work)], check=True, capture_output=True)
        self._ident(self.work)
        (self.work / "README.md").write_text("v1\n", encoding="utf-8", newline="\n")
        (self.work / "pyproject.toml").write_text("[project]\nname='x'\nversion='0.1.0'\n", encoding="utf-8", newline="\n")
        (self.work / "requirements.txt").write_text("numpy\n", encoding="utf-8", newline="\n")
        git(self.work, "add", "-A")
        git(self.work, "commit", "-m", "init")
        git(self.work, "push", "-u", "origin", "main")
        self.state = self.base / "state"
        self.cfg = Config({"workdir": str(self.state), "update": {"mode": "auto", "channel": "main", "interval_hours": 0}})

    def tearDown(self):
        self.tmp.cleanup()

    def _ident(self, repo):
        git(repo, "config", "user.name", "Test")
        git(repo, "config", "user.email", "test@example.com")

    def _push(self, files: dict, msg="change"):
        if not hasattr(self, "_pusher"):          # one reusable second clone keeps the test fast
            self._pusher = self.base / "pusher"
            subprocess.run([GIT, "clone", str(self.origin), str(self._pusher)], check=True, capture_output=True)
            self._ident(self._pusher)
        for name, content in files.items():
            p = self._pusher / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8", newline="\n")
        git(self._pusher, "add", "-A")
        git(self._pusher, "commit", "-m", msg)
        git(self._pusher, "push", "origin", "main")

    def test_up_to_date(self):
        res = update.check(self.work, self.cfg)
        self.assertEqual(res["status"], "up_to_date")

    def test_auto_update_code_only(self):
        self._push({"README.md": "v2\n"})
        res = update.auto_update(self.cfg, root=self.work)
        self.assertTrue(res.get("applied"), res)
        self.assertEqual(res["status"], "updated")
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v2\n")
        self.assertEqual(update.check(self.work, self.cfg)["status"], "up_to_date")

    def test_deps_change_needs_manual(self):
        self._push({"pyproject.toml": "[project]\nname='x'\nversion='0.2.0'\n"})
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "needs_manual")
        self.assertFalse(res.get("applied"))
        self.assertIn("version='0.1.0'", (self.work / "pyproject.toml").read_text(encoding="utf-8"))   # not pulled

    def test_dirty_tree_skipped(self):
        self._push({"README.md": "v2\n"})
        (self.work / "README.md").write_text("local edit\n", encoding="utf-8")
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "dirty")
        self.assertFalse(res.get("applied"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "local edit\n")

    def test_local_commits_ahead_not_touched(self):
        self._push({"README.md": "v2\n"})
        (self.work / "README.md").write_text("my own work\n", encoding="utf-8")
        git(self.work, "commit", "-am", "local")
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "diverged")
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "my own work\n")

    def test_notify_mode_never_pulls(self):
        cfg = Config({"workdir": str(self.state), "update": {"mode": "notify", "channel": "main"}})
        self._push({"README.md": "v2\n"})
        res = update.auto_update(cfg, root=self.work)
        self.assertEqual(res["status"], "update_available")
        self.assertEqual(res["behind"], 1)
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v1\n")

    def test_off_mode(self):
        cfg = Config({"workdir": str(self.state), "update": {"mode": "off"}})
        res = update.auto_update(cfg, root=self.work)
        self.assertEqual(res["status"], "disabled")

    def test_throttle_caches_then_force(self):
        cfg = Config({"workdir": str(self.state), "update": {"mode": "auto", "channel": "main", "interval_hours": 24}})
        self._push({"README.md": "v2\n"})
        res1 = update.auto_update(cfg, root=self.work)
        self.assertTrue(res1.get("applied"))
        self._push({"README.md": "v3\n"})
        res2 = update.auto_update(cfg, root=self.work)          # within interval -> cached, no pull
        self.assertTrue(res2.get("cached"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v2\n")
        res3 = update.auto_update(cfg, root=self.work, force=True)
        self.assertTrue(res3.get("applied"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v3\n")

    def test_rollback_when_self_check_fails(self):
        self._push({"duborchestra/__init__.py": "", "duborchestra/pipeline.py": "raise ImportError('boom')\n"})
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "rolled_back")
        self.assertFalse(res.get("applied"))
        self.assertFalse((self.work / "duborchestra" / "pipeline.py").exists())   # rolled back to prev commit
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v1\n")

    def test_not_git(self):
        res = update.auto_update(self.cfg, root=self.base / "plain")
        self.assertEqual(res["status"], "not_git")

    def test_pick_latest_tag(self):
        text = ("aaa\trefs/tags/v0.1.0\nbbb\trefs/tags/v0.10.0\nccc\trefs/tags/v0.2.0\nddd\trefs/tags/not-a-version\n")
        self.assertEqual(update._pick_latest_tag(text), "v0.10.0")
        self.assertIsNone(update._pick_latest_tag(""))

    # ---- job lock: never update while a job is running ----
    def test_update_deferred_while_job_runs(self):
        self._push({"README.md": "v2\n"})
        with update.job_lock(root=self.work):
            self.assertTrue(update.is_job_running(self.work))
            res = update.auto_update(self.cfg, root=self.work)
            self.assertEqual(res["status"], "busy")
            self.assertFalse(res.get("applied"))
            self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v1\n")
            self.assertEqual(update.manual_update(self.cfg, root=self.work)["status"], "busy")
        self.assertFalse(update.is_job_running(self.work))
        self.assertFalse((self.work / ".job.lock").exists())
        res2 = update.auto_update(self.cfg, root=self.work)          # next job start: update goes through
        self.assertTrue(res2.get("applied"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v2\n")

    def test_stale_lock_is_ignored(self):
        self._push({"README.md": "v2\n"})
        (self.work / ".job.lock").write_text('{"pid": 99999999, "started": 0}', encoding="utf-8")
        self.assertFalse(update.is_job_running(self.work))
        res = update.auto_update(self.cfg, root=self.work)
        self.assertTrue(res.get("applied"))


class TestCliPlugAndPlay(unittest.TestCase):
    def test_no_args_defaults_to_ui(self):
        args = cli.build_parser().parse_args([])
        self.assertIsNone(args.cmd)

    def test_main_without_args_launches_ui(self):
        seen = {}
        with mock.patch.object(cli, "_before_job", lambda cfg, argv, stages, log=print: seen.setdefault("stages", stages)), \
             mock.patch("duborchestra.ui.app.launch", lambda cfg: seen.setdefault("launched", cfg)):
            rc = cli.main([])
        self.assertEqual(rc, 0)
        self.assertEqual(seen["stages"], ["ui"])
        self.assertIn("launched", seen)

    def test_selected_stages(self):
        p = cli.build_parser()
        self.assertEqual(cli._selected_stages(p.parse_args(["run", "-i", "x.mp4", "--only", "translate"])), ["translate"])
        self.assertEqual(cli._selected_stages(p.parse_args(["run", "-i", "x.mp4", "--from-stage", "tts"])),
                         ["tts", "align", "render"])

    def test_doctor_runs(self):
        self.assertEqual(cli.doctor(Config()), 0)

    def test_ui_tunnel_flag_sets_config(self):
        seen = {}
        with mock.patch.object(cli, "_before_job", lambda cfg, argv, stages, log=print: None), \
             mock.patch("duborchestra.ui.app.launch", lambda cfg: seen.setdefault("cfg", cfg)):
            rc = cli.main(["ui", "--tunnel", "off", "--port", "7999"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen["cfg"].get("ui.tunnel"), "off")
        self.assertEqual(seen["cfg"].get("ui.port"), 7999)
        self.assertEqual(cli.build_parser().parse_args(["ui", "--tunnel", "cloudflared"]).tunnel, "cloudflared")


class TestHostEnv(unittest.TestCase):
    def test_detect_env_kinds(self):
        from duborchestra.ui import hostenv
        self.assertEqual(hostenv.detect_env({"COLAB_RELEASE_TAG": "2026"}, "linux"), "colab")
        self.assertEqual(hostenv.detect_env({"COLAB_GPU": "1"}, "linux"), "colab")
        self.assertEqual(hostenv.detect_env({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "linux"), "kaggle")
        self.assertEqual(hostenv.detect_env({"KAGGLE_URL_BASE": "x"}, "linux"), "kaggle")
        self.assertEqual(hostenv.detect_env({}, "win32"), "local")
        self.assertEqual(hostenv.detect_env({}, "darwin"), "local")
        self.assertEqual(hostenv.detect_env({"DISPLAY": ":0"}, "linux"), "local")
        self.assertEqual(hostenv.detect_env({}, "linux"), "remote")
        # SSH into a desktop still counts as remote (no browser on the other end)
        self.assertEqual(hostenv.detect_env({"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0"}, "linux"), "remote")
        self.assertEqual(hostenv.detect_env({"SSH_CONNECTION": "1 2 3 4"}, "win32"), "remote")
        # Colab/Kaggle win over everything
        self.assertEqual(hostenv.detect_env({"KAGGLE_KERNEL_RUN_TYPE": "x", "SSH_TTY": "/dev/pts/0"}, "linux"), "kaggle")

    def test_expose_plan_auto(self):
        from duborchestra.ui import hostenv
        self.assertEqual(hostenv.expose_plan("local"), "browser")
        self.assertEqual(hostenv.expose_plan("colab"), "colab-window")
        self.assertEqual(hostenv.expose_plan("kaggle"), "tunnel")
        self.assertEqual(hostenv.expose_plan("remote"), "hint")
        self.assertEqual(hostenv.expose_plan("local", "auto"), "browser")

    def test_expose_plan_overrides(self):
        from duborchestra.ui import hostenv
        for mode in ("cloudflared", "tunnel", "on", "yes", "true", "1", "CLOUDFLARED"):
            for env in hostenv.ENVS:
                self.assertEqual(hostenv.expose_plan(env, mode), "tunnel", (env, mode))
        for env in hostenv.ENVS:
            self.assertEqual(hostenv.expose_plan(env, "share"), "share")
            self.assertEqual(hostenv.expose_plan(env, "off"), "hint" if env in ("kaggle", "remote") else
                             ("colab-window" if env == "colab" else "browser"))

    def test_runpod_url_and_hint(self):
        from duborchestra.ui import hostenv
        self.assertIsNone(hostenv.runpod_url(7860, {}))
        self.assertEqual(hostenv.runpod_url(7860, {"RUNPOD_POD_ID": "abc123"}), "https://abc123-7860.proxy.runpod.net")
        hint = hostenv.remote_hint(7860, {})
        self.assertIn("0.0.0.0:7860", hint)
        self.assertIn("ssh -L 7860:127.0.0.1:7860", hint)
        self.assertIn("--tunnel cloudflared", hint)
        self.assertIn("-p 7860:7860", hint)
        self.assertNotIn("RunPod", hint)
        self.assertIn("https://abc123-7860.proxy.runpod.net", hostenv.remote_hint(7860, {"RUNPOD_POD_ID": "abc123"}))

    def test_app_exposure_matrix(self):
        from duborchestra.ui import app
        clean = {k: v for k, v in os.environ.items()
                 if k not in ("COLAB_RELEASE_TAG", "COLAB_GPU", "KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE",
                              "DUBORCHESTRA_TUNNEL", "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")}
        with mock.patch.dict(os.environ, {**clean, "KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=True):
            self.assertEqual(app.exposure(Config()), ("kaggle", "tunnel", 7860))
            self.assertEqual(app.exposure(Config({"ui": {"tunnel": "off"}})), ("kaggle", "hint", 7860))
            self.assertEqual(app.exposure(Config({"ui": {"share": True}})), ("kaggle", "share", 7860))
            self.assertEqual(app.exposure(Config({"ui": {"tunnel": "share"}})), ("kaggle", "share", 7860))
        with mock.patch.dict(os.environ, {**clean, "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
                                          "DUBORCHESTRA_TUNNEL": "cloudflared"}, clear=True):
            self.assertEqual(app.exposure(Config({"ui": {"tunnel": "off"}}))[1], "tunnel")
        with mock.patch.dict(os.environ, {**clean, "COLAB_RELEASE_TAG": "2026"}, clear=True):
            self.assertEqual(app.exposure(Config({"ui": {"port": 7000}})), ("colab", "colab-window", 7000))
        with mock.patch.dict(os.environ, {**clean, "SSH_CONNECTION": "1 2 3 4"}, clear=True):
            self.assertEqual(app.exposure(Config()), ("remote", "hint", 7860))
            self.assertEqual(app.exposure(Config({"ui": {"tunnel": "cloudflared"}})), ("remote", "tunnel", 7860))


class TestTunnel(unittest.TestCase):
    def test_download_url(self):
        from duborchestra.ui import tunnel
        self.assertTrue(tunnel.download_url("win32", "AMD64").endswith("cloudflared-windows-amd64.exe"))
        self.assertTrue(tunnel.download_url("linux", "x86_64").endswith("cloudflared-linux-amd64"))
        self.assertTrue(tunnel.download_url("linux", "aarch64").endswith("cloudflared-linux-arm64"))
        self.assertTrue(tunnel.download_url("Linux", "arm64").endswith("cloudflared-linux-arm64"))
        self.assertIsNone(tunnel.download_url("darwin", "arm64"))
        self.assertIsNone(tunnel.download_url("linux", "riscv64"))

    def test_parse_quick_tunnel_url(self):
        from duborchestra.ui import tunnel
        log = ("2026-12-27T10:00:00Z INF +--------------------------------------------------------------+\n"
               "2026-12-27T10:00:00Z INF |  Your quick Tunnel has been created! Visit it at:              |\n"
               "2026-12-27T10:00:00Z INF |  https://brave-tiger-42xyz.trycloudflare.com                   |\n")
        self.assertEqual(tunnel.parse_quick_tunnel_url(log), "https://brave-tiger-42xyz.trycloudflare.com")
        self.assertIsNone(tunnel.parse_quick_tunnel_url("https://api.trycloudflare.com/tunnel"))
        self.assertIsNone(tunnel.parse_quick_tunnel_url("https://www.trycloudflare.com"))
        self.assertIsNone(tunnel.parse_quick_tunnel_url(""))
        noisy = ("INF Requesting new quick Tunnel on trycloudflare.com...\n"
                 "INF POST https://api.trycloudflare.com/tunnel -> 200\n"
                 "INF |  https://shiny-otter-77.trycloudflare.com  |\n")
        self.assertEqual(tunnel.parse_quick_tunnel_url(noisy), "https://shiny-otter-77.trycloudflare.com")

    def test_find_cloudflared_tools_dir(self):
        from duborchestra.ui import tunnel
        with tempfile.TemporaryDirectory() as td:
            tools = Path(td) / "tools"
            tools.mkdir()
            fake = tools / tunnel.binary_name()
            fake.write_bytes(b"MZ" + b"\0" * tunnel.MIN_BINARY_BYTES)
            with mock.patch.object(tunnel.shutil, "which", lambda name: None):
                self.assertEqual(tunnel.find_cloudflared(td), str(fake))
            # an undersized leftover (aborted download / HTML error page) is not trusted
            fake.write_bytes(b"<html>proxy error</html>")
            with mock.patch.object(tunnel.shutil, "which", lambda name: None):
                self.assertIsNone(tunnel.find_cloudflared(td))
            fake.write_bytes(b"MZ" + b"\0" * tunnel.MIN_BINARY_BYTES)
            with mock.patch.object(tunnel.shutil, "which", lambda name: "C:/bin/cloudflared.exe"):
                self.assertEqual(tunnel.find_cloudflared(td), "C:/bin/cloudflared.exe")
            with mock.patch.object(tunnel.shutil, "which", lambda name: None):
                self.assertIsNone(tunnel.find_cloudflared(None))

    def test_ensure_cloudflared_no_build_for_platform(self):
        from duborchestra.ui import tunnel
        logs = []
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(tunnel.shutil, "which", lambda name: None), \
             mock.patch.object(tunnel, "download_url", lambda *a, **k: None):
            self.assertIsNone(tunnel.ensure_cloudflared(td, log=logs.append))
        self.assertTrue(any("no cloudflared build" in m for m in logs))

    def test_ensure_cloudflared_downloads_once(self):
        from duborchestra.ui import tunnel
        payload = b"MZ" + b"\0" * tunnel.MIN_BINARY_BYTES

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                nonlocal payload
                chunk, payload = payload, b""
                return chunk

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(tunnel.shutil, "which", lambda name: None), \
             mock.patch.object(tunnel, "download_url", lambda *a, **k: "https://example.invalid/cloudflared"), \
             mock.patch.object(tunnel.urllib.request, "urlopen", lambda url, timeout=0: _Resp()):
            exe = tunnel.ensure_cloudflared(td, log=lambda m: None)
            self.assertEqual(exe, str(Path(td) / "tools" / tunnel.binary_name()))
            self.assertTrue(Path(exe).read_bytes().startswith(b"MZ"))
            # second call finds the binary, no download
            with mock.patch.object(tunnel.urllib.request, "urlopen", side_effect=AssertionError("re-downloaded")):
                self.assertEqual(tunnel.ensure_cloudflared(td, log=lambda m: None), exe)

    def test_ensure_cloudflared_rejects_html_or_short_download(self):
        from duborchestra.ui import tunnel
        for payload in (b"<html>blocked by proxy</html>", b"MZ" + b"\0" * 100):
            data = [payload]

            class _Resp:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def read(self, n=-1):
                    chunk, data[0] = data[0], b""
                    return chunk

            logs = []
            with tempfile.TemporaryDirectory() as td, \
                 mock.patch.object(tunnel.shutil, "which", lambda name: None), \
                 mock.patch.object(tunnel, "download_url", lambda *a, **k: "https://example.invalid/cloudflared"), \
                 mock.patch.object(tunnel.urllib.request, "urlopen", lambda url, timeout=0: _Resp()):
                self.assertIsNone(tunnel.ensure_cloudflared(td, log=logs.append))
                tools = Path(td) / "tools"
                self.assertFalse((tools / tunnel.binary_name()).exists())       # nothing broken left behind
                self.assertFalse((tools / (tunnel.binary_name() + ".part")).exists())
            self.assertTrue(any("cloudflared download failed" in m for m in logs))

    def _fake_cloudflared(self, td: str, body: str) -> str:
        from duborchestra.ui import tunnel
        tools = Path(td) / "tools"
        tools.mkdir(exist_ok=True)
        if sys.platform == "win32":
            p = tools / "fake_cloudflared.cmd"
            p.write_text("@echo off\r\n" + body.replace("\n", "\r\n"), encoding="utf-8")
        else:
            p = tools / "fake_cloudflared.sh"
            p.write_text("#!/bin/sh\n" + body, encoding="utf-8")
            os.chmod(p, 0o755)
        return str(p)

    def test_start_quick_tunnel_reads_url(self):
        from duborchestra.ui import tunnel
        seen = []
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://fake-tunnel-test.trycloudflare.com\n"
                + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=lambda m: None, timeout=15,
                    probe=lambda u: (seen.append(u) or (True, "HTTP 200")))
            try:
                self.assertEqual(url, "https://fake-tunnel-test.trycloudflare.com")
                self.assertIsNotNone(proc)
                self.assertEqual(seen, ["https://fake-tunnel-test.trycloudflare.com"])  # probed before returning
            finally:
                if proc is not None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:  # noqa: BLE001
                        proc.kill()

    def test_start_quick_tunnel_rejects_url_that_stays_on_error_1033(self):
        from duborchestra.ui import tunnel
        logs = []
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://dead-tunnel-test.trycloudflare.com\n"
                "echo 2026-01-01T00:00:00Z ERR failed to run quick tunnel\n"
                + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=logs.append, timeout=15, verify_timeout=1.5,
                    probe=lambda u: (False, "HTTP 530"))
            self.assertIsNone(url)
            self.assertIsNone(proc)
        self.assertTrue(any("does not open the UI (HTTP 530)" in m for m in logs), logs)
        self.assertTrue(any("cloudflared: " in m and "failed to run quick tunnel" in m for m in logs), logs)

    def test_start_quick_tunnel_rejects_url_when_cloudflared_exits(self):
        from duborchestra.ui import tunnel
        logs = []
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://gone-tunnel.trycloudflare.com\n"
                + ("ping -n 3 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 2\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=logs.append, timeout=15, verify_timeout=20,
                    probe=lambda u: (False, "Connection refused"))
            self.assertIsNone(url)
            self.assertIsNone(proc)
        self.assertTrue(any("does not open the UI" in m for m in logs), logs)

    def test_probe_tunnel_accepts_http_and_rejects_cloudflare_error_page(self):
        from duborchestra.ui import tunnel

        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return b"<html>DubOrchestra</html>"

        with mock.patch.object(tunnel.urllib.request, "urlopen", lambda req, timeout=0: _Resp()):
            ok, why = tunnel.probe_tunnel("https://ok.trycloudflare.com")
        self.assertTrue(ok)
        self.assertEqual(why, "HTTP 200")

        def _err(code):
            raise tunnel.urllib.error.HTTPError("https://x.trycloudflare.com/", code, "err", {}, None)

        with mock.patch.object(tunnel.urllib.request, "urlopen", lambda req, timeout=0: _err(530)):
            ok, why = tunnel.probe_tunnel("https://dead.trycloudflare.com")
        self.assertFalse(ok)
        self.assertEqual(why, "HTTP 530")
        with mock.patch.object(tunnel.urllib.request, "urlopen",
                               side_effect=tunnel.urllib.error.URLError("Name or service not known")):
            ok, why = tunnel.probe_tunnel("https://nx.trycloudflare.com")
        self.assertFalse(ok)
        self.assertIn("URLError", why)

    def test_start_quick_tunnel_forces_http2_and_accepts_registered_connection(self):
        from duborchestra.ui import tunnel

        class FakeProc:
            def __init__(self, lines):
                self.stdout = iter(lines)
                self.returncode = None

            def poll(self):
                return None

            def terminate(self):
                pass

        lines = ["INF |  https://http2-tunnel.trycloudflare.com  |\n",
                 "INF Registered tunnel connection connIndex=0 ip=198.41.192.227 location=sin05 protocol=http2\n"]
        with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: "cloudflared"), \
                mock.patch.object(tunnel.subprocess, "Popen", return_value=FakeProc(lines)) as popen, \
                mock.patch.object(tunnel.atexit, "register"):
            url, proc = tunnel.start_quick_tunnel(
                7860, "work", log=lambda m: None, timeout=5,
                probe=lambda u: (True, "HTTP 200"))
        self.assertEqual(url, "https://http2-tunnel.trycloudflare.com")
        self.assertIsNotNone(proc)
        cmd = popen.call_args[0][0]
        self.assertEqual(cmd[1:4], ["tunnel", "--no-autoupdate", "--protocol"])
        self.assertEqual(cmd[4], "http2")
        self.assertEqual(cmd[-2:], ["--url", "http://127.0.0.1:7860"])

    def test_resolve_public_reads_doh_answer_and_handles_nxdomain(self):
        from duborchestra.ui import tunnel

        class _Resp:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

        seen = []

        def fake_urlopen(req, timeout=0):
            seen.append(req.full_url)
            return _Resp({"Status": 0, "Answer": [{"type": 5, "data": "x.cfargotunnel.com."},
                                                  {"type": 1, "data": "104.16.9.9"}]})

        with mock.patch.object(tunnel.urllib.request, "urlopen", fake_urlopen):
            self.assertEqual(tunnel.resolve_public("abc.trycloudflare.com"), "104.16.9.9")
        self.assertTrue(seen[0].startswith("https://1.1.1.1/dns-query?name=abc.trycloudflare.com"))
        with mock.patch.object(tunnel.urllib.request, "urlopen",
                               lambda req, timeout=0: _Resp({"Status": 3, "Authority": []})):
            self.assertIsNone(tunnel.resolve_public("missing.trycloudflare.com"))

    def test_start_quick_tunnel_accepts_dns_blocked_host_via_doh_and_ip_probe(self):
        from duborchestra.ui import tunnel
        logs = []
        dns_err = "URLError: <urlopen error [Errno -2] Name or service not known>"
        seen = {}

        def ip_probe(host, ip, timeout=8.0):
            seen["ip"] = (host, ip)
            return (True, "HTTP 200")

        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://dns-blocked.trycloudflare.com\n"
                "echo 2026-01-01T00:00:00Z INF Registered tunnel connection connIndex=0 protocol=http2\n"
                + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=logs.append, timeout=15, verify_timeout=8,
                    probe=lambda u: (False, dns_err),
                    resolver=lambda host: "104.16.9.9", ip_probe=ip_probe)
            try:
                self.assertEqual(url, "https://dns-blocked.trycloudflare.com")
                self.assertIsNotNone(proc)
                self.assertEqual(seen["ip"], ("dns-blocked.trycloudflare.com", "104.16.9.9"))
            finally:
                if proc is not None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:  # noqa: BLE001
                        proc.kill()
        self.assertTrue(any("via DoH 104.16.9.9" in m for m in logs), logs)

    def test_start_quick_tunnel_rejects_hostname_missing_from_public_dns_even_if_registered(self):
        # cloudflared logs "Registered tunnel connection" but the name never appears in public DNS
        # -> the browser would show DNS_PROBE_FINISHED_NXDOMAIN, so the tunnel must be rejected.
        from duborchestra.ui import tunnel
        logs = []
        dns_err = "URLError: <urlopen error [Errno -2] Name or service not known>"
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://nxdomain-tunnel.trycloudflare.com\n"
                "echo 2026-01-01T00:00:00Z INF Registered tunnel connection connIndex=0 protocol=http2\n"
                + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=logs.append, timeout=15, verify_timeout=1.5,
                    probe=lambda u: (False, dns_err), resolver=lambda host: None,
                    ip_probe=lambda host, ip, timeout=8.0: (True, "HTTP 200"))
        self.assertIsNone(url)
        self.assertIsNone(proc)
        joined = "\n".join(logs)
        self.assertIn("does not open the UI", joined)
        self.assertIn("DoH NXDOMAIN", joined)
        self.assertIn("not published in public DNS", joined)

    def test_start_quick_tunnel_rejects_when_doh_resolves_but_cloudflare_says_1033(self):
        from duborchestra.ui import tunnel
        logs = []
        dns_err = "URLError: <urlopen error [Errno -2] Name or service not known>"
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://edge-530.trycloudflare.com\n"
                + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=logs.append, timeout=15, verify_timeout=1.5,
                    probe=lambda u: (False, dns_err), resolver=lambda host: "104.16.9.9",
                    ip_probe=lambda host, ip, timeout=8.0: (False, "HTTP 530"))
        self.assertIsNone(url)
        self.assertIsNone(proc)
        self.assertTrue(any("does not open the UI (HTTP 530)" in m for m in logs), logs)

    def test_start_quick_tunnel_rejects_dns_failure_without_registration(self):
        from duborchestra.ui import tunnel
        logs = []
        dns_err = "URLError: <urlopen error [Errno -2] Name or service not known>"
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo 2026-01-01T00:00:00Z INF https://never-registered.trycloudflare.com\n"
                + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(
                    7860, td, log=logs.append, timeout=15, verify_timeout=1.5,
                    probe=lambda u: (False, dns_err), resolver=lambda host: None)
        self.assertIsNone(url)
        self.assertIsNone(proc)
        self.assertTrue(any("does not open the UI" in m for m in logs), logs)

    def test_start_quick_tunnel_timeout_returns_none(self):
        from duborchestra.ui import tunnel
        logs = []
        with tempfile.TemporaryDirectory() as td:
            exe = self._fake_cloudflared(
                td,
                "echo no url here\n" + ("ping -n 30 127.0.0.1 >nul\n" if sys.platform == "win32" else "sleep 30\n"),
            )
            with mock.patch.object(tunnel, "ensure_cloudflared", lambda workdir, log=print: exe):
                url, proc = tunnel.start_quick_tunnel(7860, td, log=logs.append, timeout=1.0)
            self.assertIsNone(url)
            self.assertIsNone(proc)
            self.assertTrue(any("did not return a public URL" in m for m in logs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
