"""Tests for the token-free sherpa-onnx diarization backend and the pyannote -> sherpa fallback.

No sherpa_onnx install is needed: the module API is faked through sys.modules, model downloads use
file:// URLs or patched helpers, and the embedding fallback in SpeakerBank is checked directly.
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from duborchestra import deps, sherpa_diarize, speakers
from duborchestra.config import Config
from duborchestra.stages import diarize


class TestDiarizeBackend(unittest.TestCase):
    def test_auto_is_nemotron_best_token_free(self):
        # the best open diarizer for <= 8 speakers needs no account and no token
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(deps.diarize_backend(Config()), "nemotron")

    def test_auto_with_env_token_is_still_nemotron(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True):
            self.assertEqual(deps.diarize_backend(Config()), "nemotron")

    def test_cfg_token_keeps_nemotron(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"hf_token": "hf_x"}})), "nemotron")

    def test_explicit_backend_wins(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True):
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"backend": "sherpa"}})), "sherpa")
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"backend": "sherpa_onnx"}})), "sherpa")
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"backend": "nemotron"}})), "nemotron")
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"backend": "nemotron3"}})), "nemotron")
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"backend": "pyannote"}})), "pyannote")
            self.assertEqual(deps.diarize_backend(Config({"diarize": {"backend": "community-1"}})), "pyannote")


class TestDiarizeRequirements(unittest.TestCase):
    def test_diarize_installs_nemotron_plus_token_free_and_pyannote_fallbacks(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(deps.required(["diarize"], Config()),
                             [("onnxruntime", "onnxruntime>=1.16"), ("sherpa_onnx", "sherpa-onnx>=1.12"),
                              ("pyannote.audio", "pyannote.audio>=4.0")])

    def test_diarize_auto_with_token_installs_same_set(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True):
            self.assertEqual(deps.required(["diarize"], Config()),
                             [("onnxruntime", "onnxruntime>=1.16"), ("sherpa_onnx", "sherpa-onnx>=1.12"),
                              ("pyannote.audio", "pyannote.audio>=4.0")])

    def test_explicit_nemotron_is_token_free_only(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True):
            self.assertEqual(deps.required(["diarize"], Config({"diarize": {"backend": "nemotron"}})),
                             [("onnxruntime", "onnxruntime>=1.16"), ("sherpa_onnx", "sherpa-onnx>=1.12")])

    def test_explicit_pyannote_keeps_pyannote_plus_sherpa(self):
        self.assertEqual(deps.required(["diarize"], Config({"diarize": {"backend": "pyannote"}})),
                         [("pyannote.audio", "pyannote.audio>=4.0"), ("sherpa_onnx", "sherpa-onnx>=1.12")])

    def test_explicit_sherpa_ignores_token(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True):
            self.assertEqual(deps.required(["diarize"], Config({"diarize": {"backend": "sherpa"}})),
                             [("sherpa_onnx", "sherpa-onnx>=1.12")])

    def test_config_defaults(self):
        c = Config()
        self.assertEqual(c.get("diarize.backend"), "auto")
        self.assertEqual(c.get("diarize.nemotron_model_dir"), None)
        self.assertEqual(c.get("diarize.nemotron_threshold"), 0.5)
        self.assertEqual(c.get("diarize.nemotron_threads"), 4)
        self.assertEqual(c.get("diarize.sherpa_embedding"), "nemo_en_titanet_small")
        self.assertEqual(c.get("diarize.sherpa_threshold"), 0.5)
        self.assertEqual(c.get("diarize.sherpa_min_duration_off"), 1.0)
        self.assertEqual(c.get("diarize.sherpa_min_duration_on"), 0.3)
        self.assertEqual(c.get("diarize.sherpa_threads"), 4)


def _fake_seg_archive(dst: Path, with_model: bool = True) -> None:
    """tar.bz2 like sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 (2 MB fake model.onnx + tiny int8)."""
    with tarfile.open(dst, "w:bz2") as t:
        for name, size in (("sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx", 1024),
                           ("sherpa-onnx-pyannote-segmentation-3-0/model.onnx", 2 << 20)):
            if name.endswith("/model.onnx") and not with_model:
                continue
            data = b"\x01" * size
            info = tarfile.TarInfo(name)
            info.size = size
            t.addfile(info, io.BytesIO(data))


class TestSherpaModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.models = self.base / "models"
        self.cfg = Config({"diarize": {"sherpa_model_dir": str(self.models)}})

    def tearDown(self):
        self.tmp.cleanup()

    def test_models_dir_cfg_or_home(self):
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(self.base / "home")}, clear=True):
            self.assertEqual(sherpa_diarize.models_dir(Config()), self.base / "home" / "models" / "sherpa")
        self.assertEqual(sherpa_diarize.models_dir(self.cfg), self.models)

    def test_ensure_models_downloads_extracts_and_caches(self):
        seg_tar = self.base / "seg.tar.bz2"
        _fake_seg_archive(seg_tar)
        emb_bytes = b"\x02" * (10 << 20 | 16)
        calls = []

        def fake_download(url, dst, log=print, min_bytes=1 << 20):
            calls.append(url)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if "segmentation" in url:
                dst.write_bytes(seg_tar.read_bytes())
            else:
                dst.write_bytes(emb_bytes)

        logs: list[str] = []
        with mock.patch.object(sherpa_diarize, "_download", fake_download):
            got = sherpa_diarize.ensure_models(self.cfg, log=logs.append)
            self.assertEqual(calls, [sherpa_diarize.SEG_URL, sherpa_diarize.EMBEDDINGS["nemo_en_titanet_small"][1]])
            self.assertEqual(got["segmentation"], self.models / sherpa_diarize.SEG_FILE)
            self.assertEqual(got["embedding"], self.models / "nemo_en_titanet_small.onnx")
            self.assertEqual(got["segmentation"].stat().st_size, 2 << 20)       # the real model, not int8
            self.assertEqual(got["embedding"].stat().st_size, len(emb_bytes))
            self.assertFalse((self.models / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2").exists())
            self.assertTrue(any("first run only" in ln for ln in logs))
            # second call: everything cached -> no downloads
            got2 = sherpa_diarize.ensure_models(self.cfg, log=logs.append)
            self.assertEqual(calls, [sherpa_diarize.SEG_URL, sherpa_diarize.EMBEDDINGS["nemo_en_titanet_small"][1]])
            self.assertEqual(got2, got)

    def test_other_embedding_choice(self):
        seg_tar = self.base / "seg.tar.bz2"
        _fake_seg_archive(seg_tar)
        cfg = Config({"diarize": {"sherpa_model_dir": str(self.models), "sherpa_embedding": "3dspeaker_eres2net_zh_en"}})
        calls = []

        def fake_download(url, dst, log=print, min_bytes=1 << 20):
            calls.append(url)
            if "segmentation" in url:
                dst.write_bytes(seg_tar.read_bytes())
            else:
                dst.write_bytes(b"\x03" * (10 << 20 | 16))

        with mock.patch.object(sherpa_diarize, "_download", fake_download):
            got = sherpa_diarize.ensure_models(cfg, log=lambda *_: None)
        self.assertEqual(got["embedding"].name, "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
        self.assertEqual(calls[-1], sherpa_diarize.EMBEDDINGS["3dspeaker_eres2net_zh_en"][1])

    def test_local_overrides_skip_downloads(self):
        seg, emb = self.base / "my_seg.onnx", self.base / "my_emb.onnx"
        seg.write_bytes(b"s")
        emb.write_bytes(b"e")
        cfg = Config({"diarize": {"sherpa_model_dir": str(self.models), "sherpa_seg_model": str(seg),
                                  "sherpa_embed_model": str(emb)}})
        with mock.patch.object(sherpa_diarize, "_download", side_effect=AssertionError("must not download")):
            got = sherpa_diarize.ensure_models(cfg, log=lambda *_: None)
        self.assertEqual(got, {"segmentation": seg, "embedding": emb})

    def test_archive_without_model_raises(self):
        seg_tar = self.base / "seg.tar.bz2"
        _fake_seg_archive(seg_tar, with_model=False)

        def fake_download(url, dst, log=print, min_bytes=1 << 20):
            dst.write_bytes(seg_tar.read_bytes())

        with mock.patch.object(sherpa_diarize, "_download", fake_download):
            with self.assertRaises(RuntimeError) as ctx:
                sherpa_diarize.ensure_models(self.cfg, log=lambda *_: None)
        self.assertIn("no model.onnx", str(ctx.exception))

    def test_download_from_file_url_and_size_check(self):
        src = self.base / "src.bin"
        src.write_bytes(b"z" * 256)
        dst = self.base / "out" / "dst.bin"
        sherpa_diarize._download(src.as_uri(), dst, log=lambda *_: None, min_bytes=100)
        self.assertEqual(dst.read_bytes(), b"z" * 256)
        with self.assertRaises(RuntimeError):
            sherpa_diarize._download(src.as_uri(), self.base / "out" / "small.bin", log=lambda *_: None, min_bytes=1000)
        self.assertFalse((self.base / "out" / "small.bin").exists())
        self.assertFalse((self.base / "out" / "small.bin.part").exists())


class _FakeConf:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def validate(self):
        return True


def _fake_sherpa_module(state: dict) -> types.ModuleType:
    m = types.ModuleType("sherpa_onnx")
    m.OfflineSpeakerDiarizationConfig = _FakeConf
    m.OfflineSpeakerSegmentationModelConfig = _FakeConf
    m.OfflineSpeakerSegmentationPyannoteModelConfig = _FakeConf
    m.SpeakerEmbeddingExtractorConfig = _FakeConf
    m.FastClusteringConfig = _FakeConf

    class _Seg:
        def __init__(self, start, end, speaker):
            self.start, self.end, self.speaker = start, end, speaker

    class _Res(list):
        def sort_by_start_time(self):
            return _Res(sorted(self, key=lambda s: s.start))

    class _SD:
        def __init__(self, conf):
            state["conf"] = conf

        def process(self, samples):
            state["samples"] = samples
            return _Res([_Seg(1.0, 3.0, 1), _Seg(0.0, 2.0, 0), _Seg(4.0, 5.0, 0), _Seg(6.0, 6.0, 1)])

    class _Stream:
        def accept_waveform(self, sr, samples):
            state["stream_sr"] = sr
            state["stream_len"] = len(samples)

    class _Ext:
        def __init__(self, conf):
            state["ext_conf"] = conf

        def create_stream(self):
            return _Stream()

        def is_ready(self, stream):
            return state.get("ready", True)

        def compute(self, stream):
            return [3.0, 4.0]

    m.OfflineSpeakerDiarization = _SD
    m.SpeakerEmbeddingExtractor = _Ext
    return m


class TestSherpaRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cfg = Config({"diarize": {"sherpa_model_dir": str(self.base / "models")}})
        self.paths = {"segmentation": self.base / "seg.onnx", "embedding": self.base / "emb.onnx"}
        self.audio = np.ones(16000 * 8, dtype=np.float32)

    def tearDown(self):
        self.tmp.cleanup()

    def test_diarize_returns_sorted_s_turns_with_defaults(self):
        state: dict = {}
        fake = _fake_sherpa_module(state)
        logs: list[str] = []
        with mock.patch.dict(sys.modules, {"sherpa_onnx": fake}), \
                mock.patch.object(sherpa_diarize, "ensure_models", lambda cfg, log=print: self.paths), \
                mock.patch.object(sherpa_diarize, "decode_audio", lambda p, sr=16000: self.audio):
            turns = sherpa_diarize.diarize("a.wav", self.cfg, log=logs.append)
        self.assertEqual([(t["start"], t["end"], t["speaker"]) for t in turns],
                         [(0.0, 2.0, "S0"), (1.0, 3.0, "S1"), (4.0, 5.0, "S0")])   # zero-length dropped, sorted
        conf = state["conf"]
        self.assertEqual(conf.clustering.num_clusters, -1)
        self.assertEqual(conf.clustering.threshold, 0.5)
        self.assertEqual(conf.min_duration_on, 0.3)
        self.assertEqual(conf.min_duration_off, 1.0)
        self.assertEqual(conf.segmentation.num_threads, 4)
        self.assertEqual(conf.segmentation.pyannote.model, str(self.paths["segmentation"]))
        self.assertEqual(conf.embedding.model, str(self.paths["embedding"]))
        self.assertEqual(len(state["samples"]), len(self.audio))
        self.assertTrue(any("token-free" in ln for ln in logs))

    def test_diarize_honours_config(self):
        state: dict = {}
        fake = _fake_sherpa_module(state)
        cfg = Config({"diarize": {"sherpa_model_dir": str(self.base / "m"), "num_speakers": 2,
                                  "sherpa_threshold": 0.7, "sherpa_min_duration_off": 1.5,
                                  "sherpa_min_duration_on": 0.2, "sherpa_threads": 2}})
        with mock.patch.dict(sys.modules, {"sherpa_onnx": fake}), \
                mock.patch.object(sherpa_diarize, "ensure_models", lambda cfg, log=print: self.paths), \
                mock.patch.object(sherpa_diarize, "decode_audio", lambda p, sr=16000: self.audio):
            sherpa_diarize.diarize("a.wav", cfg, log=lambda *_: None)
        conf = state["conf"]
        self.assertEqual(conf.clustering.num_clusters, 2)
        self.assertEqual(conf.clustering.threshold, 0.7)
        self.assertEqual(conf.min_duration_off, 1.5)
        self.assertEqual(conf.min_duration_on, 0.2)
        self.assertEqual(conf.segmentation.num_threads, 2)

    def test_embed_clip_returns_normalised_vector(self):
        state: dict = {}
        fake = _fake_sherpa_module(state)
        sherpa_diarize._EXTRACTOR = None
        sherpa_diarize._EXTRACTOR_KEY = None
        with mock.patch.dict(sys.modules, {"sherpa_onnx": fake}), \
                mock.patch.object(sherpa_diarize, "ensure_models", lambda cfg, log=print: self.paths), \
                mock.patch.object(sherpa_diarize, "decode_audio", lambda p, sr=16000: self.audio):
            v = sherpa_diarize.embed_clip("clip.wav", self.cfg, log=lambda *_: None)
        self.assertEqual(len(v), 2)
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=6)
        self.assertEqual(state["stream_sr"], 16000)
        self.assertEqual(state["stream_len"], len(self.audio))
        self.assertEqual(state["ext_conf"].model, str(self.paths["embedding"]))

    def test_embed_clip_rejects_short_clip(self):
        fake = _fake_sherpa_module({})
        sherpa_diarize._EXTRACTOR = None
        sherpa_diarize._EXTRACTOR_KEY = None
        with mock.patch.dict(sys.modules, {"sherpa_onnx": fake}), \
                mock.patch.object(sherpa_diarize, "ensure_models", lambda cfg, log=print: self.paths), \
                mock.patch.object(sherpa_diarize, "decode_audio", lambda p, sr=16000: np.zeros(100, dtype=np.float32)):
            with self.assertRaises(ValueError):
                sherpa_diarize.embed_clip("clip.wav", self.cfg, log=lambda *_: None)


class TestRunDiarizeBackends(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.out = self.base / "04_diarize.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_sherpa_backend_skips_pyannote(self):
        cfg = Config({"diarize": {"backend": "sherpa"}})
        turns = [{"start": 0.0, "end": 1.5, "speaker": "S0"}]
        with mock.patch.object(diarize, "_run_pyannote", side_effect=AssertionError("must not call pyannote")), \
                mock.patch.object(diarize.nemotron_diarize, "diarize", side_effect=AssertionError("must not call nemotron")), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", mock.MagicMock(return_value=turns)) as sd:
            data = diarize.run_diarize("a.wav", cfg, self.out, log=lambda *_: None)
        self.assertEqual(data, {"turns": turns, "backend": "sherpa"})
        self.assertTrue(self.out.exists())
        self.assertEqual(sd.call_count, 1)

    def test_auto_uses_nemotron_first(self):
        turns = [{"start": 0.0, "end": 1.5, "speaker": "S0"}]
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(diarize.nemotron_diarize, "diarize", mock.MagicMock(return_value=turns)) as nd, \
                mock.patch.object(diarize, "_run_pyannote", side_effect=AssertionError("must not call pyannote")), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", side_effect=AssertionError("must not call sherpa")):
            data = diarize.run_diarize("a.wav", Config(), self.out, log=lambda *_: None)
        self.assertEqual(data, {"turns": turns, "backend": "nemotron"})
        self.assertEqual(nd.call_count, 1)

    def test_auto_without_token_skips_gated_pyannote_and_falls_back_to_sherpa(self):
        turns = [{"start": 0.0, "end": 1.5, "speaker": "S0"}]
        logs: list[str] = []

        def nemotron_boom(w, c, log=print):
            raise RuntimeError("onnxruntime is not installed")

        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(diarize.nemotron_diarize, "diarize", nemotron_boom), \
                mock.patch.object(diarize, "_run_pyannote", side_effect=AssertionError("no token: must not call pyannote")), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", lambda w, c, log=print: turns):
            data = diarize.run_diarize("a.wav", Config(), self.out, log=logs.append)
        self.assertEqual(data["backend"], "sherpa")
        self.assertEqual(data["turns"], turns)
        self.assertTrue(any("nemotron backend unavailable" in ln and "token-free sherpa-onnx" in ln for ln in logs))
        self.assertTrue(any("onnxruntime is not installed" in ln for ln in logs))

    def test_auto_with_token_tries_pyannote_after_nemotron(self):
        turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
        logs: list[str] = []

        def nemotron_boom(w, c, log=print):
            raise RuntimeError("Nemotron model download failed")

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True), \
                mock.patch.object(diarize.nemotron_diarize, "diarize", nemotron_boom), \
                mock.patch.object(diarize, "_run_pyannote", lambda w, c: turns), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", side_effect=AssertionError("must not call sherpa")):
            data = diarize.run_diarize("a.wav", Config(), self.out, log=logs.append)
        self.assertEqual(data, {"turns": turns, "backend": "pyannote"})
        self.assertTrue(any("nemotron backend unavailable" in ln and "trying the pyannote backend" in ln for ln in logs))

    def test_auto_with_token_chain_ends_in_sherpa(self):
        turns = [{"start": 0.0, "end": 2.0, "speaker": "S0"}]
        logs: list[str] = []

        def nemotron_boom(w, c, log=print):
            raise RuntimeError("nemotron down")

        def pyannote_boom(w, c):
            raise RuntimeError("401 Client Error: gated repo, token required\nsecond line")

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True), \
                mock.patch.object(diarize.nemotron_diarize, "diarize", nemotron_boom), \
                mock.patch.object(diarize, "_run_pyannote", pyannote_boom), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", lambda w, c, log=print: turns):
            data = diarize.run_diarize("a.wav", Config(), self.out, log=logs.append)
        self.assertEqual(data["backend"], "sherpa")
        self.assertEqual(data["turns"], turns)
        self.assertTrue(any("nemotron backend unavailable" in ln and "trying the pyannote backend" in ln for ln in logs))
        self.assertTrue(any("pyannote backend unavailable" in ln and "token-free sherpa-onnx" in ln for ln in logs))

    def test_all_backends_failing_raises(self):
        cfg = Config({"diarize": {"backend": "sherpa"}})

        def sherpa_boom(w, c, log=print):
            raise RuntimeError("sherpa exploded")

        with mock.patch.object(diarize.sherpa_diarize, "diarize", sherpa_boom):
            with self.assertRaises(RuntimeError) as ctx:
                diarize.run_diarize("a.wav", cfg, self.out, log=lambda *_: None)
        self.assertIn("all diarizer backends failed", str(ctx.exception))
        self.assertIn("sherpa exploded", str(ctx.exception))
        self.assertFalse(self.out.exists())

    def test_pyannote_success(self):
        cfg = Config({"diarize": {"backend": "pyannote"}})
        turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
        with mock.patch.object(diarize, "_run_pyannote", lambda w, c: turns), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", side_effect=AssertionError("must not call sherpa")):
            data = diarize.run_diarize("a.wav", cfg, self.out, log=lambda *_: None)
        self.assertEqual(data, {"turns": turns, "backend": "pyannote"})

    def test_pyannote_failure_falls_back_to_sherpa(self):
        cfg = Config({"diarize": {"backend": "pyannote"}})
        turns = [{"start": 0.0, "end": 2.0, "speaker": "S0"}]
        logs: list[str] = []

        def boom(w, c):
            raise RuntimeError("401 Client Error: gated repo, token required\nsecond line")

        with mock.patch.object(diarize, "_run_pyannote", boom), \
                mock.patch.object(diarize.sherpa_diarize, "diarize", lambda w, c, log=print: turns):
            data = diarize.run_diarize("a.wav", cfg, self.out, log=logs.append)
        self.assertEqual(data["backend"], "sherpa")
        self.assertEqual(data["turns"], turns)
        self.assertTrue(any("pyannote backend unavailable" in ln and "token-free sherpa-onnx" in ln for ln in logs))
        self.assertTrue(any("401 Client Error" in ln for ln in logs))


class TestSpeakerBankEmbeddingFallback(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sherpa_backend_uses_token_free_embedding(self):
        cfg = Config({"diarize": {"backend": "sherpa"}})
        with mock.patch.object(speakers, "_default_embed", side_effect=AssertionError("pyannote must not load")), \
                mock.patch.object(sherpa_diarize, "embed_clip", lambda p, c, log=print: [0.6, 0.8]):
            self.assertEqual(speakers._pick_embed("clip.wav", cfg), [0.6, 0.8])

    def test_nemotron_backend_uses_token_free_embedding(self):
        # auto -> nemotron: the speaker bank must not pull pyannote/embedding (gated, needs a token)
        for cfg in (Config(), Config({"diarize": {"backend": "nemotron"}})):
            with mock.patch.object(speakers, "_default_embed", side_effect=AssertionError("pyannote must not load")), \
                    mock.patch.object(sherpa_diarize, "embed_clip", lambda p, c, log=print: [0.8, 0.6]):
                self.assertEqual(speakers._pick_embed("clip.wav", cfg), [0.8, 0.6])

    def test_pyannote_backend_uses_pyannote_embedding(self):
        cfg = Config({"diarize": {"backend": "pyannote"}})
        with mock.patch.object(speakers, "_default_embed", lambda p: [1.0, 0.0]), \
                mock.patch.object(sherpa_diarize, "embed_clip", side_effect=AssertionError("sherpa not needed")):
            self.assertEqual(speakers._pick_embed("clip.wav", cfg), [1.0, 0.0])

    def test_pyannote_embedding_failure_falls_back_to_sherpa(self):
        cfg = Config({"diarize": {"backend": "pyannote"}})

        def boom(p):
            raise RuntimeError("gated repo")

        with mock.patch.object(speakers, "_default_embed", boom), \
                mock.patch.object(sherpa_diarize, "embed_clip", lambda p, c, log=print: [0.0, 1.0]):
            self.assertEqual(speakers._pick_embed("clip.wav", cfg), [0.0, 1.0])

    def test_bank_embed_uses_the_picked_embedding(self):
        bank = speakers.SpeakerBank(self.base / "bank", Config())
        with mock.patch.object(speakers, "_pick_embed", lambda p, c: [0.5, 0.5]):
            self.assertEqual(bank.embed("clip.wav"), [0.5, 0.5])
        self.assertEqual(bank.data, {"input": None, "speakers": []})   # nothing persisted for an embed call


if __name__ == "__main__":
    unittest.main()
