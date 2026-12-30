"""Colab (CUDA 13 torch) fixes: CUDA 12 runtime wheels for CTranslate2 / llama.cpp, the CPU->CUDA
llama.cpp swap, VoxCPM2's low-RAM load, and trailing-comma tolerant JSON parsing.

Colab run 2026-12-30 (T4, Python 3.13, torch cu13):
  * `Library libcublas.so.12 is not found or cannot be loaded` -> faster-whisper ran on the CPU (142 s);
  * the llama.cpp CUDA wheel probe failed for the same reason -> CPU wheel -> translate on CPU (2970 s);
  * `[error] job exited with code -9` right after VoxCPM2 "Running on device: cuda, dtype: bfloat16":
    VoxCPM2 builds ~9 GB of fp32 weights on the CPU, casts to bf16 and loads a 4.6 GB checkpoint next to
    it -> ~14 GB host RAM -> OOM-killed on the 12.7 GB Colab VM.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import deps, hardware  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.stages import translate, tts  # noqa: E402


def _colab_info(llama_offload=False, llama_installed=True):
    return {
        "os": "Linux", "machine": "x86_64", "python": "3.13", "cpu_count": 4, "ram_gb": 12.7,
        "gpu": {"vendor": "nvidia", "name": "Tesla T4", "vram_gb": 15.0, "compute_cap": "7.5", "driver_ok": True},
        "torch": {"installed": True, "version": "2.10.0", "cuda": "13.0", "hip": None, "xpu": None,
                  "build": "cuda", "device": "cuda"},
        "llama": {"installed": llama_installed, "gpu_offload": llama_offload,
                  "backend": "cuda" if llama_offload else "cpu"},
    }


class TestCuda12Runtime(unittest.TestCase):
    def _layout(self, td, names):
        site = Path(td)
        for pkg in ("cublas", "cuda_runtime", "cudnn"):
            (site / "nvidia" / pkg / "lib").mkdir(parents=True, exist_ok=True)
        for rel in names:
            (site / rel).write_text("x", encoding="utf-8")
        return site

    def test_cuda13_layout_reports_libcublas_and_libcudart_missing(self):
        with tempfile.TemporaryDirectory() as td:
            site = self._layout(td, ["nvidia/cublas/lib/libcublas.so.13", "nvidia/cuda_runtime/lib/libcudart.so.13"])
            fake = types.SimpleNamespace(submodule_search_locations=[str(site / "torch")])
            with mock.patch.object(sys, "platform", "linux"), \
                    mock.patch.object(deps.importlib.util, "find_spec", lambda name: fake if name == "torch" else None), \
                    mock.patch.object(deps, "_extra_cuda_dirs", lambda: []):
                self.assertEqual(deps.cuda12_missing(), ["libcublas.so.12", "libcudart.so.12"])
                self.assertFalse(deps.has_cuda_lib("libcublas.so.12"))

    def test_cuda12_files_next_to_cuda13_satisfy_the_check(self):
        with tempfile.TemporaryDirectory() as td:
            site = self._layout(td, ["nvidia/cublas/lib/libcublas.so.13", "nvidia/cublas/lib/libcublas.so.12",
                                     "nvidia/cuda_runtime/lib/libcudart.so.13", "nvidia/cuda_runtime/lib/libcudart.so.12"])
            fake = types.SimpleNamespace(submodule_search_locations=[str(site / "torch")])
            with mock.patch.object(sys, "platform", "linux"), \
                    mock.patch.object(deps.importlib.util, "find_spec", lambda name: fake if name == "torch" else None), \
                    mock.patch.object(deps, "_extra_cuda_dirs", lambda: []):
                self.assertEqual(deps.cuda12_missing(), [])
                self.assertTrue(deps.has_cuda_lib("libcublas.so.12"))

    def test_windows_wheel_layout_uses_the_bin_folder_and_dll_names(self):
        """Windows (MX250 + CUDA 13.5 toolkit): the cu12 wheels put cublas64_12.dll / cudart64_12.dll in
        site-packages/nvidia/<pkg>/bin; ctranslate2 dlopen()s cublas64_12.dll by bare name."""
        with tempfile.TemporaryDirectory() as td:
            site = Path(td)
            for pkg in ("cublas", "cuda_runtime"):
                (site / "nvidia" / pkg / "bin").mkdir(parents=True, exist_ok=True)
            (site / "nvidia" / "cublas" / "bin" / "cublas64_13.dll").write_text("x", encoding="utf-8")
            fake = types.SimpleNamespace(submodule_search_locations=[str(site / "torch")])
            with mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(deps.importlib.util, "find_spec", lambda name: fake if name == "torch" else None), \
                    mock.patch.object(deps, "_extra_cuda_dirs", lambda: []):
                self.assertEqual(deps.cuda12_missing(), ["cublas64_12.dll", "cudart64_12.dll"])
                (site / "nvidia" / "cublas" / "bin" / "cublas64_12.dll").write_text("x", encoding="utf-8")
                (site / "nvidia" / "cuda_runtime" / "bin" / "cudart64_12.dll").write_text("x", encoding="utf-8")
                self.assertEqual(deps.cuda12_missing(), [])
                self.assertTrue(deps.has_cuda_lib("cublas64_12.dll"))

    def test_windows_preload_registers_the_dll_dirs_and_uses_dll_names(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td)
            for name in ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"):
                (bin_dir / name).write_text("x", encoding="utf-8")
            seen, added = [], []
            with mock.patch.object(deps, "_cuda_lib_dirs", lambda: [bin_dir]), \
                    mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(deps.os, "add_dll_directory", lambda p: added.append(p) or object(), create=True), \
                    mock.patch("ctypes.CDLL", lambda path, mode=0: seen.append(Path(path).name)):
                deps.preload_cuda_libs()
                env = deps.cuda_lib_path_env({"PATH": r"C:\Windows"})
            self.assertEqual(seen, ["cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"])
            self.assertEqual(added, [str(bin_dir)])
            self.assertTrue(env["PATH"].startswith(str(bin_dir)))

    def test_install_pip_installs_cublas_and_runtime_wheels(self):
        calls = []

        def runner(cmd, **kw):
            calls.append(list(cmd))
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        state = {"missing": ["libcublas.so.12", "libcudart.so.12"]}

        def fake_install(spec, index_url=None, log=print, runner=None, **kw):
            state["missing"] = []
            return True

        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(deps, "cuda12_missing", lambda: list(state["missing"])), \
                mock.patch.object(deps, "_run_pip", side_effect=fake_install) as pip_m, \
                mock.patch.object(deps.importlib, "invalidate_caches"):
            ok = deps.install_cuda12_libs(log=lambda *_: None, runner=runner)
        self.assertTrue(ok)
        self.assertEqual([c.args[0] for c in pip_m.call_args_list], ["nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"])

    def test_install_is_a_noop_when_libs_exist_or_on_an_unsupported_platform(self):
        with mock.patch.object(deps, "cuda12_missing", lambda: []), \
                mock.patch.object(deps, "_run_pip", mock.Mock()) as pip_m:
            self.assertTrue(deps.install_cuda12_libs(log=lambda *_: None))
        pip_m.assert_not_called()
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch.object(deps, "cuda12_missing", lambda: ["libcublas.so.12"]), \
                mock.patch.object(deps, "_run_pip", mock.Mock()) as pip_m2:
            self.assertTrue(deps.install_cuda12_libs(log=lambda *_: None))
        pip_m2.assert_not_called()

    def test_windows_also_installs_the_cu12_wheels(self):
        """A Windows box with a CUDA 13 toolkit (MX250: cublas64_13.dll only) needs the same cu12 wheels."""
        state = {"missing": ["cublas64_12.dll", "cudart64_12.dll"]}

        def fake_install(spec, index_url=None, log=print, runner=None, **kw):
            state["missing"] = []
            return True

        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(deps, "cuda12_missing", lambda: list(state["missing"])), \
                mock.patch.object(deps, "_run_pip", side_effect=fake_install) as pip_m, \
                mock.patch.object(deps.importlib, "invalidate_caches"):
            ok = deps.install_cuda12_libs(log=lambda *_: None)
        self.assertTrue(ok)
        self.assertEqual([c.args[0] for c in pip_m.call_args_list], ["nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"])

    def test_install_reports_failure_when_libs_still_missing(self):
        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(deps, "cuda12_missing", lambda: ["libcublas.so.12"]), \
                mock.patch.object(deps, "_run_pip", lambda *a, **k: False), \
                mock.patch.object(deps.importlib, "invalidate_caches"):
            self.assertFalse(deps.install_cuda12_libs(log=lambda *_: None))


class TestEnsureOnColab(unittest.TestCase):
    """ensure(): install the cu12 wheels first, then swap a CPU llama.cpp wheel for the CUDA one."""

    def test_ensure_adds_cu12_wheels_then_reinstalls_cuda_llama_cpp(self):
        with tempfile.TemporaryDirectory() as td:
            state = {"libs": [], "cuda_llama": False, "calls": []}

            class FakeDetect:
                def __call__(self):
                    return _colab_info(llama_offload=state["cuda_llama"], llama_installed=True)

                def cache_clear(self):
                    pass

            def runner(cmd, **kw):
                state["calls"].append(list(cmd))
                return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

            def fake_install_cuda12(log=print, runner=None):
                state["libs"] = ["libcublas.so.12", "libcudart.so.12"]
                return True

            def fake_probe(module, timeout=180.0):
                return state["cuda_llama"] if module == "llama_cpp" else True

            def fake_install_one(mod, spec, info, log, runner, min_vram_gb=0.0):
                if mod == "llama_cpp":
                    state["cuda_llama"] = True
                    return True
                return True

            cfg = Config({"workdir": td, "deps": {"auto_install": True, "auto_gpu_torch": False}})
            with mock.patch.object(sys, "platform", "linux"), \
                    mock.patch.object(hardware, "detect", FakeDetect()), \
                    mock.patch.object(deps, "cuda12_missing", lambda: [n for n in deps.CUDA12_LIBS if n not in state["libs"]]), \
                    mock.patch.object(deps, "install_cuda12_libs", side_effect=fake_install_cuda12) as cu12, \
                    mock.patch.object(deps, "required", lambda stages, cfg: [("llama_cpp", "llama-cpp-python>=0.3")]), \
                    mock.patch.object(deps, "missing", lambda req: []), \
                    mock.patch.object(deps, "_probe_import", fake_probe), \
                    mock.patch.object(deps, "_install_one", side_effect=fake_install_one) as one, \
                    mock.patch.object(deps, "_pip_uninstall", lambda pkg, log, runner: state["calls"].append(["uninstall", pkg]) or True):
                out = deps.ensure(cfg, ["asr", "translate"], log=lambda *_: None, runner=runner)
            cu12.assert_called_once()
            one.assert_called_once()
            self.assertIn("cuda12-runtime (nvidia-cublas-cu12, nvidia-cuda-runtime-cu12)", out["installed"])
            self.assertIn("llama-cpp-python (cuda)", out["installed"])
            self.assertEqual(state["calls"][0], ["uninstall", "llama-cpp-python"])
            self.assertTrue(state["cuda_llama"])

    def test_ensure_skips_cu12_wheels_when_asr_and_translate_are_not_selected(self):
        cfg = Config({"workdir": tempfile.gettempdir(), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        with mock.patch.object(hardware, "detect", lambda: _colab_info()), \
                mock.patch.object(deps, "cuda12_missing", lambda: ["libcublas.so.12"]), \
                mock.patch.object(deps, "install_cuda12_libs", mock.Mock()) as cu12, \
                mock.patch.object(deps, "required", lambda stages, cfg: []):
            out = deps.ensure(cfg, ["extract"], log=lambda *_: None, runner=lambda *a, **k: types.SimpleNamespace(returncode=0))
        cu12.assert_not_called()
        self.assertEqual(out["installed"], [])


class _FakeTorch(types.ModuleType):
    bfloat16 = "bfloat16"
    float32 = "float32"

    def __init__(self):
        super().__init__("torch")
        self.state = {"dtype": "float32", "device": "cpu"}
        self.calls = []

    def get_default_dtype(self):
        return self.state["dtype"]

    def set_default_dtype(self, d):
        self.calls.append(("dtype", d))
        self.state["dtype"] = d

    def set_default_device(self, d):
        self.calls.append(("device", d))
        self.state["device"] = d


class TestVoxCPMLowRamLoad(unittest.TestCase):
    def _load(self, dev, load_dev, seen, fail_first_optimize=False):
        torch_mod = _FakeTorch()

        class FakeVoxCPM:
            calls = 0

            @classmethod
            def from_pretrained(cls, model_id, **kw):
                cls.calls += 1
                seen.append({"model": model_id, "kw": dict(kw), "dtype": torch_mod.state["dtype"],
                             "device": torch_mod.state["device"]})
                if fail_first_optimize and cls.calls == 1 and "optimize" in kw:
                    raise TypeError("from_pretrained() got an unexpected keyword argument 'optimize'")
                return types.SimpleNamespace(id="model")

        with mock.patch.dict(sys.modules, {"torch": torch_mod}):
            model = tts._load_voxcpm(FakeVoxCPM, "openbmb/VoxCPM2", load_dev, dev)
        return model, torch_mod

    def test_cuda_builds_weights_on_the_gpu_in_bf16_and_skips_torch_compile(self):
        seen = []
        model, torch_mod = self._load("cuda", "cuda", seen)
        self.assertEqual(model.id, "model")
        self.assertEqual(seen[0]["kw"], {"load_denoiser": False, "device": "cuda", "optimize": False})
        self.assertEqual((seen[0]["dtype"], seen[0]["device"]), ("bfloat16", "cuda"))
        self.assertEqual(torch_mod.state, {"dtype": "float32", "device": "cpu"})     # restored

    def test_cuda_build_without_optimize_kwarg_is_retried_and_state_restored(self):
        seen = []
        _, torch_mod = self._load("cuda", "cuda", seen, fail_first_optimize=True)
        self.assertEqual(len(seen), 2)
        self.assertIn("optimize", seen[0]["kw"])
        self.assertNotIn("optimize", seen[1]["kw"])
        self.assertEqual((seen[1]["dtype"], seen[1]["device"]), ("bfloat16", "cuda"))
        self.assertEqual(torch_mod.state, {"dtype": "float32", "device": "cpu"})

    def test_cpu_load_keeps_default_device_and_dtype(self):
        seen = []
        _, torch_mod = self._load("cpu", "cpu", seen)
        self.assertEqual(seen[0]["kw"], {"load_denoiser": False, "device": "cpu", "optimize": False})
        self.assertEqual((seen[0]["dtype"], seen[0]["device"]), ("float32", "cpu"))
        self.assertEqual([c for c in torch_mod.calls if c[0] == "device"], [])


class TestTrailingCommaJson(unittest.TestCase):
    def test_trailing_commas_in_model_json_are_repaired(self):
        arr = translate.parse_json_array('[{"id": 0, "text": "merhaba",}, {"id": 1, "text": "nasilsin"},]')
        self.assertEqual([a["text"] for a in arr], ["merhaba", "nasilsin"])

    def test_broken_json_still_raises(self):
        with self.assertRaises(ValueError):
            translate.parse_json_array("no array here")


if __name__ == "__main__":
    unittest.main()
