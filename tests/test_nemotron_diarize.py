"""Tests for the Nemotron 3 Diarization backend (ONNX Runtime, token-free, no PyTorch needed).

No onnxruntime install and no 398 MB model download are required: the mel front-end is checked against
golden values produced by an independent implementation of the transformers reference, the ONNX step is
faked, and model downloads use file:// URLs with small fake files. A real-model test runs only when
DUBORCHESTRA_NEMOTRON_MODEL_DIR and DUBORCHESTRA_NEMOTRON_TEST_WAV point at a downloaded model and a wav.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from duborchestra import nemotron_diarize as nd
from duborchestra.config import Config
from duborchestra.stages import diarize


def _golden_input() -> np.ndarray:
    """Same deterministic signal as the independent reference run (1 s, 440 Hz tone + noise, pre-emphasised)."""
    rng = np.random.default_rng(7)
    x = (0.4 * np.sin(2 * np.pi * 440.0 * np.arange(16000) / 16000) + 0.1 * rng.standard_normal(16000)).astype(np.float32)
    return x


class TestMelFrontend(unittest.TestCase):
    def test_filterbank_matches_transformers_reference(self):
        mfb = nd.mel_filters()
        self.assertEqual(mfb.shape, (257, 128))
        self.assertEqual(mfb.dtype, np.float32)
        self.assertTrue(np.all(mfb >= 0))
        self.assertTrue(np.all(mfb.max(axis=0) > 0))          # every filter has weight
        # golden values from the reference implementation (Slaney scale, Slaney norm, float32 before norm)
        self.assertAlmostEqual(float(mfb.sum()), 4.090487957000732, places=5)
        self.assertAlmostEqual(float(mfb.max()), 0.04236607626080513, places=7)
        for (i, j), want in {(1, 0): 0.02837754227221012, (51, 61): 0.023625081405043602,
                             (126, 98): 0.004278816748410463, (201, 117): 0.00020742436754517257,
                             (255, 127): 0.0008705313666723669}.items():
            self.assertAlmostEqual(float(mfb[i, j]), want, places=9, msg=f"mfb[{i},{j}]")

    def test_mel_scale_roundtrip(self):
        hz = np.array([0.0, 200.0, 999.0, 1000.0, 2000.0, 8000.0])
        back = nd._mel_to_hz(nd._hz_to_mel(hz))
        np.testing.assert_allclose(back, hz, rtol=1e-9, atol=1e-6)

    def test_logmel_matches_reference(self):
        x = _golden_input()
        feats = nd.logmel(x)
        self.assertEqual(feats.shape, (1 + 16000 // 160, 128))
        self.assertEqual(feats.dtype, np.float32)
        for (t, m), want in {(0, 0): -9.6763277053833, (10, 5): -9.327159881591797,
                             (10, 20): -2.4061644077301025, (50, 100): -1.4543559551239014,
                             (99, 127): -1.5763568878173828, (100, 64): -3.733159065246582}.items():
            self.assertAlmostEqual(float(feats[t, m]), want, places=3, msg=f"feats[{t},{m}]")
        self.assertAlmostEqual(float(feats.astype(np.float64).sum()), -55756.67269894536, delta=0.5)

    def test_silence_is_log_guard_value(self):
        feats = nd.logmel(np.zeros(1600, np.float32))
        self.assertEqual(feats.shape, (11, 128))
        np.testing.assert_allclose(feats, np.log(2.0 ** -24), atol=1e-6)

    def test_empty_audio_gives_one_silent_frame(self):
        feats = nd.logmel(np.zeros(0, np.float32))
        self.assertEqual(feats.shape, (1, 128))
        np.testing.assert_allclose(feats, np.log(2.0 ** -24), atol=1e-6)

    def test_double_amplitude_adds_log4(self):
        x = _golden_input()
        a = nd.logmel(x)[20:90]
        b = nd.logmel(x * 2.0)[20:90]
        diff = b - a
        # exact log(4) wherever the mel energy is well above the log guard; bands in digital silence stay at the guard
        self.assertAlmostEqual(float(np.median(diff)), float(np.log(4.0)), places=3)
        strong = a > -8.0
        self.assertGreater(int(strong.sum()), 500)
        np.testing.assert_allclose(diff[strong], np.log(4.0), atol=0.01)

    def test_block_boundary_is_seamless(self):
        # 8192-frame block size: frames across the boundary must match a direct single-frame computation
        n = 160 * 8194
        x = (0.3 * np.random.default_rng(1).standard_normal(n)).astype(np.float32)
        feats = nd.logmel(x)
        self.assertEqual(feats.shape, (1 + n // 160, 128))
        y = x.copy()
        y[1:] = y[1:] - nd.PREEMPH * y[:-1]
        yp = np.pad(y, (nd.N_FFT // 2, nd.N_FFT // 2))
        win = np.zeros(nd.N_FFT, np.float32)
        win[56:456] = np.hanning(400).astype(np.float32)
        for t in (8191, 8192, 8193):
            frame = yp[t * 160: t * 160 + 512] * win
            spec = np.fft.rfft(frame)
            power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2).astype(np.float32)
            want = np.log(power @ nd.mel_filters() + nd.LOG_GUARD)
            np.testing.assert_allclose(feats[t], want, atol=1e-5, err_msg=f"frame {t}")


class TestDecode(unittest.TestCase):
    def test_segments_speakers_numbered_by_first_arrival(self):
        logits = np.full((100, 8), -10.0, np.float32)
        logits[0:10, 3] = 5.0      # channel 3 speaks first -> S0
        logits[20:30, 1] = 5.0     # channel 1 second     -> S1
        logits[30:40, 3] = 5.0     # channel 3 again      -> S0
        turns = nd.decode(logits)
        self.assertEqual(turns, [
            {"start": 0.0, "end": 0.1, "speaker": "S0"},
            {"start": 0.2, "end": 0.3, "speaker": "S1"},
            {"start": 0.3, "end": 0.4, "speaker": "S0"},
        ])

    def test_threshold_is_strictly_greater(self):
        logits = np.full((10, 8), -10.0, np.float32)
        logits[0:5, 0] = 0.0       # sigmoid = 0.5 -> not active
        self.assertEqual(nd.decode(logits), [])
        logits[0:5, 0] = 0.2
        self.assertEqual(nd.decode(logits), [{"start": 0.0, "end": 0.05, "speaker": "S0"}])
        logits[0:5, 0] = 0.2
        self.assertEqual(nd.decode(logits, threshold=0.6), [])

    def test_overlap_gives_two_turns(self):
        logits = np.full((20, 8), -10.0, np.float32)
        logits[0:10, 0] = 5.0
        logits[0:10, 1] = 5.0
        turns = nd.decode(logits)
        self.assertEqual(len(turns), 2)
        self.assertEqual({t["speaker"] for t in turns}, {"S0", "S1"})
        self.assertTrue(all(t["start"] == 0.0 and t["end"] == 0.1 for t in turns))

    def test_no_activity_is_empty(self):
        self.assertEqual(nd.decode(np.full((50, 8), -10.0, np.float32)), [])


class TestSpeakerCache(unittest.TestCase):
    def test_empty_cache(self):
        c = nd._SpeakerCache()
        self.assertEqual(c.get_embeds().shape, (0, 512))

    def test_first_update_moves_frames_to_cache_and_fifo(self):
        c = nd._SpeakerCache()
        chunk = np.arange(340, dtype=np.float32)[:, None] * np.ones((1, 512), np.float32)
        logits = np.zeros((340 * 8, 8), np.float32)          # p = 0.5 -> no speech -> cache compresses to silence slots
        silence = np.full(512, 7.0, np.float32)
        c.update(chunk, logits, silence, 340)
        self.assertEqual((c.n_cache, c.n_fifo), (264, 40))
        emb = c.get_embeds()
        self.assertEqual(emb.shape, (304, 512))
        np.testing.assert_allclose(emb[:264], 7.0)           # all silence rows
        np.testing.assert_allclose(emb[264:, 0], np.arange(300, 340, dtype=np.float32))

    def test_speech_frames_survive_compression(self):
        c = nd._SpeakerCache()
        chunk = np.arange(340, dtype=np.float32)[:, None] * np.ones((1, 512), np.float32)
        logits = np.full((340 * 8, 8), -10.0, np.float32)
        logits[10 * 8: 61 * 8, 0] = 5.0                      # frames 10..60 are speaker 0
        silence = np.full(512, -1.0, np.float32)
        c.update(chunk, logits, silence, 340)
        self.assertEqual((c.n_cache, c.n_fifo), (264, 40))
        cache_rows = {float(v) for v in c.embeds[: c.n_cache, 0]}
        for frame in range(10, 61):
            self.assertIn(float(frame), cache_rows)
        self.assertNotIn(0.0, cache_rows)                    # non-speech frame dropped
        self.assertEqual(int(np.sum(c.embeds[: c.n_cache, 0] == -1.0)), 264 - 51)   # rest are silence slots
        np.testing.assert_allclose(c.fifo[: c.n_fifo, 0], np.arange(300, 340, dtype=np.float32))

    def test_boost_is_per_speaker_over_frames(self):
        scores = np.array([[1, 2], [3, 4], [5, 6], [-np.inf, 0]], dtype=np.float32)
        out = nd._SpeakerCache._boost(scores, 2, 10.0)
        np.testing.assert_allclose(out[:, 0], [1, 13, 15, -np.inf])
        np.testing.assert_allclose(out[:, 1], [2, 14, 16, 0.0])
        self.assertTrue(np.isneginf(out[3, 0]))

    def test_pool_probs_averages_groups_of_eight(self):
        logits = np.zeros((16, 8), np.float32)
        logits[0:8, 0] = 50.0
        p = nd._SpeakerCache._pool_probs(logits)
        self.assertEqual(p.shape, (2, 8))
        self.assertAlmostEqual(float(p[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(p[1, 0]), 0.5, places=6)


class _FakeSession:
    """ONNX step stub: logits column 0 counts frames 0..n-1 per call, chunk_embeds = mean of features."""

    def __init__(self):
        self.feeds = []
        self.returned = 0

    def run(self, _outputs, feed):
        self.feeds.append({k: np.array(v) for k, v in feed.items()})
        cached = feed["cached_embeds"].shape[1]
        sub = feed["input_features"].shape[1]
        enc_new = -(-sub // nd.SUBSAMPLING)
        n_logit = (cached + enc_new) * nd.SUBSAMPLING
        logits = np.zeros((1, n_logit, 8), np.float32)
        logits[0, :, 0] = np.arange(n_logit, dtype=np.float32)
        emb = np.repeat(feed["input_features"][0].mean(axis=1)[:enc_new, None], 512, axis=1)[None]
        silence = np.full(512, 3.0, np.float32)
        self.returned += 1
        return logits, emb.astype(np.float32), silence


class TestChunkedInference(unittest.TestCase):
    def test_single_short_audio_is_one_step(self):
        sess = _FakeSession()
        feats = np.ones((5, 128), np.float32)
        out = nd._infer(sess, feats)
        self.assertEqual(out.shape, (5, 8))
        self.assertEqual(len(sess.feeds), 1)
        f = sess.feeds[0]
        self.assertEqual(f["cached_embeds"].shape, (1, 0, 512))
        self.assertEqual(f["attention_mask"].shape, (1, 1))      # ceil(5/8) = 1 encoder frame
        self.assertEqual(f["attention_mask"].dtype, np.int64)
        np.testing.assert_array_equal(f["input_features"].shape, (1, 5, 128))
        np.testing.assert_array_equal(out[:, 0], np.arange(5, dtype=np.float32))

    def test_chunks_and_cache_contract(self):
        sess = _FakeSession()
        T = 340 * 8 * 3 + 5                  # three full chunks (2720 mel frames each) + 5 trailing mel frames
        feats = np.random.default_rng(0).standard_normal((T, 128)).astype(np.float32)
        out = nd._infer(sess, feats)
        self.assertEqual(out.shape, (T, 8))
        self.assertEqual(len(sess.feeds), 4)
        # step 0: nothing cached; 340 chunk frames + 40 right context = 380 encoder frames
        self.assertEqual(sess.feeds[0]["cached_embeds"].shape, (1, 0, 512))
        self.assertEqual(sess.feeds[0]["input_features"].shape, (1, 380 * 8, 128))
        self.assertEqual(sess.feeds[0]["attention_mask"].shape, (1, 380))
        # step 1: cache 264 + fifo 40 = 304 cached frames, again 380 new encoder frames
        self.assertEqual(sess.feeds[1]["cached_embeds"].shape, (1, 304, 512))
        self.assertEqual(sess.feeds[1]["input_features"].shape, (1, 380 * 8, 128))
        self.assertEqual(sess.feeds[1]["attention_mask"].shape, (1, 304 + 380))
        # step 2: right context is cut by the end of the audio: 2720 + 5 mel frames -> 341 encoder frames
        self.assertEqual(sess.feeds[2]["cached_embeds"].shape, (1, 304, 512))
        self.assertEqual(sess.feeds[2]["input_features"].shape, (1, 2725, 128))
        self.assertEqual(sess.feeds[2]["attention_mask"].shape, (1, 304 + 341))
        # step 3: the 5 trailing mel frames -> 1 encoder frame
        self.assertEqual(sess.feeds[3]["cached_embeds"].shape, (1, 304, 512))
        self.assertEqual(sess.feeds[3]["input_features"].shape, (1, 5, 128))
        self.assertEqual(sess.feeds[3]["attention_mask"].shape, (1, 304 + 1))
        for f in sess.feeds:
            self.assertTrue(np.all(f["attention_mask"] == 1))
            self.assertEqual(f["cached_embeds"].dtype, np.float32)
            self.assertEqual(f["input_features"].dtype, np.float32)
        # the fake logits count frames from 0 over (cached + new); the returned chunk logits must start at the
        # cached prefix length (0, then 304 = cache 264 + fifo 40), i.e. the cached-frame prefix is sliced off
        full = 340 * 8
        for k, cached in enumerate((0, 304, 304)):
            want = np.arange(cached * 8, cached * 8 + full, dtype=np.float32)
            np.testing.assert_array_equal(out[k * full:(k + 1) * full, 0], want)
        np.testing.assert_array_equal(out[3 * full:, 0], 304 * 8 + np.arange(8, dtype=np.float32)[:5])

    def test_output_is_truncated_to_mel_frames(self):
        sess = _FakeSession()
        feats = np.ones((340 * 8 + 5, 128), np.float32)   # 2725 mel frames -> 341 encoder frames
        out = nd._infer(sess, feats)
        self.assertEqual(out.shape, (340 * 8 + 5, 8))
        self.assertEqual(len(sess.feeds), 2)
        self.assertEqual(sess.feeds[1]["input_features"].shape, (1, 5, 128))
        self.assertEqual(sess.feeds[1]["attention_mask"].shape, (1, 304 + 1))


class TestEnsureModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.src = self.base / "src"
        self.src.mkdir()
        self.graph_bytes = b"G" * 3000
        self.data_bytes = b"D" * 5000
        (self.src / "model.onnx").write_bytes(self.graph_bytes)
        (self.src / "model.onnx_data").write_bytes(self.data_bytes)
        self.models = self.base / "models"
        self.cfg = Config({"diarize": {"nemotron_model_dir": str(self.models)}})
        self.real = {k: getattr(nd, k) for k in
                     ("MODEL_REPO", "_MODEL_BASE", "GRAPH_MIN_BYTES", "DATA_MIN_BYTES", "GRAPH_SHA256", "DATA_SHA256")}
        self.patches = [
            mock.patch.object(nd, "_MODEL_BASE", self.src.as_uri()),
            mock.patch.object(nd, "GRAPH_MIN_BYTES", 1000),
            mock.patch.object(nd, "DATA_MIN_BYTES", 2000),
            mock.patch.object(nd, "GRAPH_SHA256", hashlib.sha256(self.graph_bytes).hexdigest()),
            mock.patch.object(nd, "DATA_SHA256", hashlib.sha256(self.data_bytes).hexdigest()),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_downloads_once_then_reuses(self):
        g = nd.ensure_models(self.cfg, log=lambda *_: None)
        self.assertEqual(g, self.models / "model.onnx")
        self.assertEqual(g.read_bytes(), self.graph_bytes)
        self.assertEqual((self.models / "model.onnx_data").read_bytes(), self.data_bytes)
        self.assertEqual(sorted(p.name for p in self.models.iterdir()), ["model.onnx", "model.onnx_data"])
        with mock.patch.object(nd, "_download", side_effect=AssertionError("must not download again")):
            nd.ensure_models(self.cfg, log=lambda *_: None)

    def test_sha_mismatch_is_rejected_and_leaves_no_partial_file(self):
        with mock.patch.object(nd, "GRAPH_SHA256", "0" * 64):
            with self.assertRaises(RuntimeError) as ctx:
                nd.ensure_models(self.cfg, log=lambda *_: None)
        self.assertIn("sha256 mismatch", str(ctx.exception))
        self.assertFalse((self.models / "model.onnx").exists())
        self.assertFalse((self.models / "model.onnx.part").exists())

    def test_too_small_download_is_rejected(self):
        with mock.patch.object(nd, "GRAPH_MIN_BYTES", 10 ** 9):
            with self.assertRaises(RuntimeError):
                nd.ensure_models(self.cfg, log=lambda *_: None)

    def test_models_dir_default_uses_duborchestra_home(self):
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(self.base / "home")}, clear=False):
            self.assertEqual(nd.models_dir(Config()), self.base / "home" / "models" / "nemotron3")
        self.assertEqual(nd.models_dir(self.cfg), self.models)

    def test_pinned_constants(self):
        # the real constants (not the patched ones) must describe the verified upstream export
        r = self.real
        self.assertEqual(r["MODEL_REPO"], "onnx-community/Nemotron-3-Diarization-ONNX")
        self.assertEqual(r["_MODEL_BASE"], "https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX/resolve/main/onnx")
        self.assertEqual(r["GRAPH_SHA256"], "12a7c98fc1ee6ec98ea728c7ffd9fcf6b245f3c9c1ea9f7c2a7cc47c023e3f9d")
        self.assertEqual(r["DATA_SHA256"], "c293d9b5930eb9f6172f095ced052c0d1bbdbeb2594a115497583ca209b1dbd6")
        self.assertLessEqual(r["GRAPH_MIN_BYTES"], 303_466)
        self.assertLessEqual(r["DATA_MIN_BYTES"], 398_184_448)
        self.assertGreaterEqual(r["DATA_MIN_BYTES"], 350_000_000)
        self.assertEqual((nd.GRAPH_FILE, nd.DATA_FILE), ("model.onnx", "model.onnx_data"))


class TestDiarizeFunction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cfg = Config({"diarize": {"nemotron_model_dir": str(self.base)}})

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, logits, cfg=None, samples=None):
        cfg = cfg or self.cfg
        logs: list[str] = []
        sess = object()
        with mock.patch.object(nd, "ensure_models", return_value=self.base / "model.onnx"), \
                mock.patch.object(nd, "decode_audio", lambda p, sr=16000: np.zeros(16000 * 2, np.float32) if samples is None else samples), \
                mock.patch.object(nd, "_session", return_value=sess) as sess_mock, \
                mock.patch.object(nd, "logmel", return_value=np.zeros((201, 128), np.float32)), \
                mock.patch.object(nd, "_infer", return_value=logits):
            turns = nd.diarize("a.wav", cfg, log=logs.append)
        return turns, logs, sess_mock

    def test_turns_and_log_line(self):
        logits = np.full((200, 8), -10.0, np.float32)
        logits[0:50, 0] = 5.0
        logits[100:160, 2] = 5.0
        turns, logs, _ = self._run(logits)
        self.assertEqual(turns, [{"start": 0.0, "end": 0.5, "speaker": "S0"},
                                 {"start": 1.0, "end": 1.6, "speaker": "S1"}])
        self.assertTrue(any("Nemotron 3 Diarization" in ln and "2 speaker(s), 2 turn(s)" in ln for ln in logs))

    def test_num_speakers_keeps_longest_and_relabels(self):
        logits = np.full((400, 8), -10.0, np.float32)
        logits[0:30, 0] = 5.0       # 0.3 s
        logits[50:200, 3] = 5.0     # 1.5 s  (channel 3 -> S1 by arrival)
        logits[250:290, 5] = 5.0    # 0.4 s  (channel 5 -> S2 by arrival)
        cfg = Config({"diarize": {"nemotron_model_dir": str(self.base), "num_speakers": 2}})
        turns, _, _ = self._run(logits, cfg=cfg)
        self.assertEqual([(t["start"], t["speaker"]) for t in turns], [(0.5, "S0"), (2.5, "S1")])

    def test_cfg_threshold_and_threads_and_cuda_reach_the_runtime(self):
        cfg = Config({"diarize": {"nemotron_model_dir": str(self.base), "nemotron_threshold": 0.8,
                                  "nemotron_threads": 2, "device": "cuda"}})
        logits = np.full((100, 8), -10.0, np.float32)
        logits[0:10, 0] = 5.0
        with mock.patch.object(nd, "ensure_models", return_value=self.base / "model.onnx"), \
                mock.patch.object(nd, "decode_audio", lambda p, sr=16000: np.zeros(16000, np.float32)), \
                mock.patch.object(nd, "_session", return_value=object()) as sess_mock, \
                mock.patch.object(nd, "logmel", return_value=np.zeros((101, 128), np.float32)), \
                mock.patch.object(nd, "_infer", return_value=logits), \
                mock.patch.object(nd, "decode", wraps=nd.decode) as dec:
            turns = nd.diarize("a.wav", cfg, log=lambda *_: None)
        sess_mock.assert_called_once()
        self.assertEqual(sess_mock.call_args.args[1:], (2, True))
        self.assertEqual(dec.call_args.args[1], 0.8)
        self.assertEqual(turns, [{"start": 0.0, "end": 0.1, "speaker": "S0"}])

    def test_empty_audio_raises(self):
        with mock.patch.object(nd, "ensure_models", return_value=self.base / "model.onnx"), \
                mock.patch.object(nd, "decode_audio", lambda p, sr=16000: np.zeros(0, np.float32)):
            with self.assertRaises(ValueError) as ctx:
                nd.diarize("a.wav", self.cfg, log=lambda *_: None)
        self.assertIn("no audio to diarize", str(ctx.exception))

    def test_stage_runs_nemotron_by_default(self):
        turns = [{"start": 0.0, "end": 1.0, "speaker": "S0"}]
        out = self.base / "04_diarize.json"
        with mock.patch.object(diarize.nemotron_diarize, "diarize", mock.MagicMock(return_value=turns)) as nm:
            data = diarize.run_diarize("a.wav", Config(), out, log=lambda *_: None)
        self.assertEqual(data, {"turns": turns, "backend": "nemotron"})
        self.assertEqual(nm.call_count, 1)
        self.assertTrue(out.exists())


class TestSession(unittest.TestCase):
    def test_session_uses_cuda_provider_only_when_asked_and_available(self):
        calls = {}

        class FakeORT:
            @staticmethod
            def get_available_providers():
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]

            @staticmethod
            def SessionOptions():
                return types.SimpleNamespace(log_severity_level=0, intra_op_num_threads=0)

            @staticmethod
            def InferenceSession(path, so, providers):
                calls["path"], calls["providers"], calls["threads"] = path, providers, so.intra_op_num_threads
                return "sess"

        fake = types.SimpleNamespace(**{k: getattr(FakeORT, k) for k in
                                        ("get_available_providers", "SessionOptions", "InferenceSession")})
        with mock.patch.dict(sys.modules, {"onnxruntime": fake}), \
                mock.patch.object(nd, "_SESSION", None), mock.patch.object(nd, "_SESSION_KEY", None):
            nd._session(Path("m.onnx"), 3, True)
            self.assertEqual(calls, {"path": "m.onnx", "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"], "threads": 3})
            nd._session(Path("m.onnx"), 3, True)                 # cached: no new InferenceSession call
            nd._session(Path("m.onnx"), 4, False)
            self.assertEqual(calls["providers"], ["CPUExecutionProvider"])
            self.assertEqual(calls["threads"], 4)
        nd._SESSION = None
        nd._SESSION_KEY = None

    def test_cuda_not_requested_on_cpu_machine(self):
        calls = {}

        class FakeORT:
            @staticmethod
            def get_available_providers():
                return ["CPUExecutionProvider"]

            @staticmethod
            def SessionOptions():
                return types.SimpleNamespace(log_severity_level=0, intra_op_num_threads=0)

            @staticmethod
            def InferenceSession(path, so, providers):
                calls["providers"] = providers
                return "sess"

        fake = types.SimpleNamespace(**{k: getattr(FakeORT, k) for k in
                                        ("get_available_providers", "SessionOptions", "InferenceSession")})
        with mock.patch.dict(sys.modules, {"onnxruntime": fake}), \
                mock.patch.object(nd, "_SESSION", None), mock.patch.object(nd, "_SESSION_KEY", None):
            nd._session(Path("m.onnx"), 2, True)
        self.assertEqual(calls["providers"], ["CPUExecutionProvider"])
        nd._SESSION = None
        nd._SESSION_KEY = None


@unittest.skipUnless(os.environ.get("DUBORCHESTRA_NEMOTRON_MODEL_DIR") and os.environ.get("DUBORCHESTRA_NEMOTRON_TEST_WAV"),
                     "real Nemotron model test: set DUBORCHESTRA_NEMOTRON_MODEL_DIR and DUBORCHESTRA_NEMOTRON_TEST_WAV")
class TestRealModel(unittest.TestCase):
    def test_real_model_produces_ordered_turns(self):
        cfg = Config({"diarize": {"nemotron_model_dir": os.environ["DUBORCHESTRA_NEMOTRON_MODEL_DIR"]}})
        turns = nd.diarize(os.environ["DUBORCHESTRA_NEMOTRON_TEST_WAV"], cfg, log=lambda *_: None)
        self.assertTrue(turns)
        self.assertTrue(all(t["end"] > t["start"] for t in turns))
        self.assertEqual([t["start"] for t in turns], sorted(t["start"] for t in turns))
        self.assertEqual(sorted({t["speaker"] for t in turns}), [f"S{i}" for i in range(len({t["speaker"] for t in turns}))])


if __name__ == "__main__":
    unittest.main()
