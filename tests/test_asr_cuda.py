"""ASR on CUDA: CTranslate2 needs pip-installed CUDA libs preloaded, and must fall back to CPU, not die.

Colab failure (2026-12-30): `RuntimeError: Library libcublas.so.12 is not found or cannot be loaded`
in faster-whisper's transcribe() - torch's CUDA libs live in site-packages/nvidia/*/lib and are only
loaded when torch is imported, which a job process never does.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import deps  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.stages import asr  # noqa: E402

CUBLAS_ERR = "Library libcublas.so.12 is not found or cannot be loaded"


class _Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text
        self.words = [types.SimpleNamespace(start=start, end=end, word=text)]


def _fake_whisper(calls, fail_init_cuda=False, fail_transcribe_cuda=False, reject_fp16=False):
    """Fake faster_whisper module; records every (name, device, compute_type) it was asked for."""
    class WhisperModel:
        def __init__(self, name, device="cpu", compute_type="int8"):
            calls.append((name, device, compute_type))
            if device == "cuda" and fail_init_cuda:
                raise RuntimeError("CUDA driver version is insufficient")
            if device == "cuda" and reject_fp16 and compute_type in ("float16", "int8_float16"):
                # real CTranslate2 on Pascal (compute 6.1, e.g. MX250): no fp16 kernels
                raise ValueError(f"Requested {compute_type} compute type, but the target device or backend "
                                 "do not support efficient computation.")
            self.device = device

        def transcribe(self, audio, **kw):
            if self.device == "cuda" and fail_transcribe_cuda:
                raise RuntimeError(CUBLAS_ERR)
            info = types.SimpleNamespace(language="tr", language_probability=0.97, duration=1.2)
            return iter([_Seg(0.0, 1.2, " merhaba")]), info

    return types.SimpleNamespace(WhisperModel=WhisperModel)


class TestAsrCuda(unittest.TestCase):
    def _run(self, cfg, calls, **fake_kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "03_asr.json"
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(calls, **fake_kw)}), \
                mock.patch.object(asr, "decode_audio", lambda p, sr=16000: __import__("numpy").zeros(1600, "float32")), \
                mock.patch.object(deps, "cuda12_missing", lambda: []), \
                mock.patch.object(deps, "install_cuda12_libs", lambda **kw: True), \
                mock.patch.object(deps, "preload_cuda_libs") as pre:
            data = asr.run_asr(Path(tmp.name) / "source_16k.wav", cfg, out)
        return data, out, pre

    def test_cuda_preloads_pip_cuda_libs_before_loading_the_model(self):
        calls = []
        data, out, pre = self._run(Config({"asr": {"device": "cuda", "compute_type": "float16"}}), calls)
        pre.assert_called_once_with()
        self.assertEqual(calls, [("large-v3-turbo", "cuda", "float16")])
        self.assertEqual(data["segments"][0]["text"], "merhaba")
        self.assertTrue(out.exists())

    @unittest.skipUnless(sys.platform.startswith("linux") or sys.platform == "win32",
                         "CUDA 12 wheel install is Linux/Windows-only")
    def test_cuda13_host_installs_the_cuda12_wheels_then_preloads_and_uses_cuda(self):
        """Colab's torch is CUDA 13 (libcublas.so.13 only): install nvidia-cublas-cu12 first, then preload."""
        calls = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        state = {"ok": False}

        def inst(**kw):
            state["ok"] = True
            return True

        inst_m = mock.Mock(side_effect=inst)
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(calls)}), \
                mock.patch.object(asr, "decode_audio", lambda p, sr=16000: __import__("numpy").zeros(1600, "float32")), \
                mock.patch.object(deps, "cuda12_missing", lambda: [] if state["ok"] else ["libcublas.so.12"]), \
                mock.patch.object(deps, "install_cuda12_libs", inst_m), \
                mock.patch.object(deps, "preload_cuda_libs"):
            asr.run_asr(Path(tmp.name) / "s.wav",
                        Config({"asr": {"device": "cuda", "compute_type": "float16"}}),
                        Path(tmp.name) / "03_asr.json")
        inst_m.assert_called_once()
        self.assertEqual(calls, [("large-v3-turbo", "cuda", "float16")])

    def test_without_libcublas_12_it_stays_on_cpu_and_never_loads_a_cuda_model(self):
        calls = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        inst = mock.Mock(return_value=False)
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(calls)}), \
                mock.patch.object(asr, "decode_audio", lambda p, sr=16000: __import__("numpy").zeros(1600, "float32")), \
                mock.patch.object(deps, "cuda12_missing", lambda: ["libcublas.so.12"]), \
                mock.patch.object(deps, "install_cuda12_libs", inst), \
                mock.patch.object(deps, "preload_cuda_libs") as pre:
            data = asr.run_asr(Path(tmp.name) / "s.wav",
                               Config({"asr": {"device": "cuda", "compute_type": "float16"}}),
                               Path(tmp.name) / "03_asr.json")
        self.assertEqual(calls, [("large-v3-turbo", "cpu", "int8")])
        self.assertEqual(data["segments"][0]["text"], "merhaba")
        pre.assert_called_once_with()
        if sys.platform.startswith("linux") or sys.platform == "win32":
            inst.assert_called_once()

    def test_cpu_does_not_preload(self):
        calls = []
        _, _, pre = self._run(Config({"asr": {"device": "cpu"}}), calls)
        pre.assert_not_called()
        self.assertEqual(calls, [("large-v3-turbo", "cpu", "int8")])

    def test_cuda_runtime_failure_retries_on_cpu_and_keeps_the_transcript(self):
        calls = []
        data, out, _ = self._run(Config({"asr": {"device": "cuda", "compute_type": "float16"}}), calls,
                                 fail_transcribe_cuda=True)
        self.assertEqual(calls, [("large-v3-turbo", "cuda", "float16"), ("large-v3-turbo", "cpu", "int8")])
        self.assertEqual(data["segments"][0]["text"], "merhaba")
        self.assertEqual(data["language"], "tr")
        self.assertTrue(out.exists())

    def test_cuda_model_creation_failure_falls_back_to_cpu(self):
        calls = []
        data, _, _ = self._run(Config({"asr": {"device": "cuda", "compute_type": "float16"}}), calls,
                               fail_init_cuda=True)
        self.assertEqual(calls, [("large-v3-turbo", "cuda", "float16"), ("large-v3-turbo", "cpu", "int8")])
        self.assertEqual(data["segments"][0]["text"], "merhaba")

    def test_pascal_gpu_rejecting_float16_runs_on_cuda_int8_float32(self):
        """MX250 (compute 6.1): CTranslate2 raises ValueError for float16 / int8_float16 -> cuda/int8_float32."""
        calls = []
        data, _, _ = self._run(Config({"asr": {"device": "cuda", "compute_type": "float16"}}), calls,
                               reject_fp16=True)
        self.assertEqual(calls, [("large-v3-turbo", "cuda", "float16"), ("large-v3-turbo", "cuda", "int8_float32")])
        self.assertEqual(data["segments"][0]["text"], "merhaba")
        # int8_float16 is rejected the same way on Pascal
        calls2 = []
        self._run(Config({"asr": {"device": "cuda", "compute_type": "int8_float16"}}), calls2, reject_fp16=True)
        self.assertEqual(calls2, [("large-v3-turbo", "cuda", "int8_float16"),
                                  ("large-v3-turbo", "cuda", "int8_float32")])

    def test_pascal_falls_back_to_cpu_when_even_int8_float32_is_rejected(self):
        calls = []
        base = _fake_whisper(calls)

        class _RejectAll(base.WhisperModel):
            def __init__(self, name, device="cpu", compute_type="int8"):
                calls.append((name, device, compute_type))
                if device == "cuda":
                    raise ValueError("Requested compute type is not supported")
                self.device = device

        fake = types.SimpleNamespace(WhisperModel=_RejectAll)
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(sys.modules, {"faster_whisper": fake}), \
                mock.patch.object(asr, "decode_audio", lambda p, sr=16000: __import__("numpy").zeros(1600, "float32")), \
                mock.patch.object(deps, "cuda12_missing", lambda: []), \
                mock.patch.object(deps, "preload_cuda_libs"):
            data = asr.run_asr(Path(td) / "s.wav", Config({"asr": {"device": "cuda", "compute_type": "float16"}}),
                               Path(td) / "a.json")
        self.assertEqual(calls, [("large-v3-turbo", "cuda", "float16"), ("large-v3-turbo", "cuda", "int8_float32"),
                                 ("large-v3-turbo", "cpu", "int8")])
        self.assertEqual(data["segments"][0]["text"], "merhaba")

    def test_cpu_failure_is_not_swallowed(self):
        calls = []

        def boom(self, audio, **kw):
            raise RuntimeError(CUBLAS_ERR)

        fake = _fake_whisper(calls)
        fake.WhisperModel.transcribe = boom
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(sys.modules, {"faster_whisper": fake}), \
                mock.patch.object(asr, "decode_audio", lambda p, sr=16000: __import__("numpy").zeros(1600, "float32")):
            with self.assertRaises(RuntimeError):
                asr.run_asr(Path(td) / "source_16k.wav", Config({"asr": {"device": "cpu"}}), Path(td) / "a.json")


class TestCudaLibPreload(unittest.TestCase):
    def test_discovers_every_nvidia_wheel_lib_dir(self):
        with tempfile.TemporaryDirectory() as td:
            site = Path(td)
            for n in ("torch", "nvidia/cuda_runtime", "nvidia/cublas", "nvidia/cudnn", "nvidia/nvrtc"):
                (site / n / "lib").mkdir(parents=True)
            fake = types.SimpleNamespace(submodule_search_locations=[str(site / "torch")])
            with mock.patch.object(deps.importlib.util, "find_spec", lambda name: fake if name == "torch" else None):
                dirs = deps._cuda_lib_dirs()
            self.assertEqual(dirs, [site / "torch" / "lib", site / "nvidia" / "cuda_runtime" / "lib",
                                    site / "nvidia" / "cublas" / "lib", site / "nvidia" / "cudnn" / "lib",
                                    site / "nvidia" / "nvrtc" / "lib"])

    def test_preload_loads_cublas_after_cublaslt_and_cudnn(self):
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td)
            for name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"):
                (lib / name).write_text("x", encoding="utf-8")
            seen = []

            def fake_cdll(path, mode=0):
                seen.append((Path(path).name, mode))

            with mock.patch.object(deps, "_cuda_lib_dirs", lambda: [lib]), \
                    mock.patch.object(sys, "platform", "linux"), \
                    mock.patch("ctypes.CDLL", fake_cdll):
                deps.preload_cuda_libs()
            self.assertEqual([n for n, _ in seen],
                             ["libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"])
            self.assertTrue(all(m == getattr(__import__("ctypes"), "RTLD_LOCAL", 0) for _, m in seen))

    def test_preload_retries_a_lib_whose_dependency_loaded_later(self):
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td)
            for name in ("libcublasLt.so.12", "libcublas.so.12"):
                (lib / name).write_text("x", encoding="utf-8")
            attempts = []

            def fake_cdll(path, mode=0):
                attempts.append(Path(path).name)
                if Path(path).name == "libcublas.so.12" and attempts.count("libcublas.so.12") == 1:
                    raise OSError("libcublasLt.so.12: cannot open shared object file")

            with mock.patch.object(deps, "_cuda_lib_dirs", lambda: [lib]), \
                    mock.patch.object(sys, "platform", "linux"), \
                    mock.patch("ctypes.CDLL", fake_cdll):
                deps.preload_cuda_libs()
            self.assertEqual(attempts, ["libcublasLt.so.12", "libcublas.so.12", "libcublas.so.12"])

    def test_preload_never_raises(self):
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td)
            (lib / "libcublas.so.12").write_text("x", encoding="utf-8")
            with mock.patch.object(deps, "_cuda_lib_dirs", lambda: [lib]), \
                    mock.patch.object(sys, "platform", "linux"), \
                    mock.patch("ctypes.CDLL", mock.Mock(side_effect=OSError("nope"))):
                deps.preload_cuda_libs()          # must not raise


if __name__ == "__main__":
    unittest.main()
