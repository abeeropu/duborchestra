"""Token-free, state-of-the-art speaker diarization: NVIDIA Nemotron 3 Diarization on ONNX Runtime.

NVIDIA Nemotron 3 Diarization (Sep 2026, ~100M parameters, OpenMDW-1.1 licence) is a Sortformer-style
speaker-tagging transformer: 8 output channels ordered by each speaker's first arrival, up to 8
speakers, no clustering step, no speaker-count hint needed. Published benchmarks put it ahead of
pyannote community-1 on <= 8-speaker recordings (Voice Arena Diarization Bench 14.7% vs 30.6% DER,
Whisper Notes 122 recordings 9.9% vs 16.0% DER with the right speaker count 80% vs 52% of the time).

This module runs the community ONNX export (onnx-community/Nemotron-3-Diarization-ONNX) with plain
`onnxruntime` + numpy - no PyTorch, no transformers, no Hugging Face account, no token:
  * front-end   the checkpoint's own log-mel (16 kHz, n_fft 512, hop 160, win 400, pre-emphasis 0.97,
                Slaney mel bank 128, log(mel + 2**-24)), ported 1:1 from transformers' feature extractor
  * encoder     one ONNX step: new mel frames + cached speaker embeds -> logits, chunk embeds, silence
  * chunking    the reference offline loop (27.2 s chunks, 40-frame right context, 40-frame FIFO and
                the 264-frame arrival-order speaker cache) ported to numpy, so any duration works and
                memory stays bounded (attention is quadratic: long audio is faster chunked than one shot)
  * decoding    sigmoid > 0.5 per frame (10 ms), same as transformers' `extract_speaker_dict`

Model files (pinned by size + SHA-256, downloaded once into <home>/models/nemotron3):
  onnx/model.onnx        303,466 B        graph
  onnx/model.onnx_data   398,184,448 B    fp32 weights (external data)
Upstream also ships fp16 / q4 / quantized exports; they are not wired here because only the fp32
export was verified against the reference output.

Quality note (measured on this repo's synthetic 2-speaker test clip, 10 alternating turns): every
turn attributed to the right speaker, 0 false alarm, 0 confusion; the only gaps are inside pauses
(<-88 dB silence). Real-world DER is the published figures above.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from .utils import decode_audio

SAMPLE_RATE = 16000

# ---------------------------------------------------------------- model files (pinned)
MODEL_REPO = "onnx-community/Nemotron-3-Diarization-ONNX"
_MODEL_BASE = f"https://huggingface.co/{MODEL_REPO}/resolve/main/onnx"
GRAPH_FILE = "model.onnx"
DATA_FILE = "model.onnx_data"
GRAPH_MIN_BYTES = 200_000
DATA_MIN_BYTES = 350_000_000
GRAPH_SHA256 = "12a7c98fc1ee6ec98ea728c7ffd9fcf6b245f3c9c1ea9f7c2a7cc47c023e3f9d"
DATA_SHA256 = "c293d9b5930eb9f6172f095ced052c0d1bbdbeb2594a115497583ca209b1dbd6"

# ---------------------------------------------------------------- front-end (preprocessor_config.json)
N_FFT = 512
HOP = 160
WIN = 400
N_MELS = 128
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
SUBSAMPLING = 8          # encoder frame = 8 mel frames = 80 ms

# ---------------------------------------------------------------- offline chunking (config.json)
CHUNK_LEN = 340          # encoder frames per step (27.2 s)
RIGHT_CONTEXT = 40       # encoder frames of look-ahead fed with each chunk
CACHE_LEN = 264          # arrival-order speaker cache size (encoder frames)
FIFO_LEN = 40            # FIFO of recent encoder frames (offline size)
UPDATE_PERIOD = 300      # frames moved from FIFO to cache per update (offline size)
NUM_SILENCE = 1          # reserved silence slots per speaker in a compressed cache
NUM_SPEAKERS = 8
SCORE_THRESHOLD = 0.25
LATEST_BOOST = 0.05
MIN_POS_RATE = 0.5
STRONG_RATE = 0.75
WEAK_RATE = 1.5
FRAME_DURATION = HOP / SAMPLE_RATE   # 10 ms per output frame

_FILTERS: np.ndarray | None = None
_SESSION = None
_SESSION_KEY: tuple | None = None


def _num(cfg, key: str, default: float) -> float:
    v = cfg.get(key)
    return float(default if v is None else v)


def models_dir(cfg) -> Path:
    d = cfg.get("diarize.nemotron_model_dir")
    if d:
        return Path(d)
    home = os.environ.get("DUBORCHESTRA_HOME") or str(Path.home() / ".duborchestra")
    return Path(home) / "models" / "nemotron3"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dst: Path, log=print, min_bytes: int = 1 << 20, sha256: str | None = None) -> None:
    """Fetch `url` into `dst` (atomic, one retry, size + optional SHA-256 check). Works with http(s) and file://."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    last: Exception | None = None
    for _attempt in (1, 2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "duborchestra"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            size = tmp.stat().st_size
            if size < min_bytes:
                raise IOError(f"download too small ({size} bytes)")
            if sha256 and _sha256(tmp) != sha256:
                raise IOError("sha256 mismatch (corrupt or changed upstream file)")
            os.replace(tmp, dst)
            return
        except Exception as exc:  # noqa: BLE001 - retry once, then report
            last = exc
            try:
                tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(f"could not download {url}: {last}")


def ensure_models(cfg, log=print) -> Path:
    """Download (first run only) and return the ONNX graph path. Weights live next to it as external data."""
    d = models_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    graph = d / GRAPH_FILE
    data = d / DATA_FILE
    if not graph.exists() or graph.stat().st_size < GRAPH_MIN_BYTES:
        log(f"[diarize] downloading Nemotron 3 Diarization graph ({GRAPH_FILE}, first run only) ...")
        _download(f"{_MODEL_BASE}/{GRAPH_FILE}", graph, log=log, min_bytes=GRAPH_MIN_BYTES, sha256=GRAPH_SHA256)
    if not data.exists() or data.stat().st_size < DATA_MIN_BYTES:
        log(f"[diarize] downloading Nemotron 3 Diarization weights ({DATA_FILE}, ~380 MB, first run only) ...")
        _download(f"{_MODEL_BASE}/{DATA_FILE}", data, log=log, min_bytes=DATA_MIN_BYTES, sha256=DATA_SHA256)
    return graph


# ---------------------------------------------------------------- log-mel front-end
def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    """Slaney mel scale (linear below 1 kHz, logarithmic above)."""
    f = np.asarray(f, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * f / 200.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) * logstep, mels)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), 200.0 * m / 3.0)


def mel_filters() -> np.ndarray:
    """Slaney-normalised triangular mel filter bank, shape (n_fft // 2 + 1, N_MELS), float32."""
    global _FILTERS
    if _FILTERS is not None:
        return _FILTERS
    mels = np.linspace(_hz_to_mel(np.array(0.0)), _hz_to_mel(np.array(SAMPLE_RATE / 2)), N_MELS + 2)
    hz = _mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, SAMPLE_RATE // 2, N_FFT // 2 + 1)
    fdiff = np.diff(hz)
    ramps = hz[:, None] - fft_freqs[None, :]
    w = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float64)
    for i in range(N_MELS):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        w[i] = np.maximum(0.0, np.minimum(lower, upper))
    w = w.astype(np.float32)                       # reference casts before the Slaney normalisation
    enorm = (2.0 / (hz[2: N_MELS + 2] - hz[:N_MELS])).astype(np.float32)
    _FILTERS = np.ascontiguousarray((w * enorm[:, None]).T)   # (257, 128)
    return _FILTERS


def logmel(x: np.ndarray) -> np.ndarray:
    """16 kHz mono waveform -> log-mel features (T, 128), one frame per 10 ms (centered frames)."""
    y = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    if y.size:
        y[1:] = y[1:] - PREEMPH * y[:-1]           # pre-emphasis (first sample kept)
    n_frames = 1 + y.size // HOP                   # torch.stft(center=True) frame count
    yp = np.pad(y, (N_FFT // 2, N_FFT // 2), mode="constant")
    window = np.zeros(N_FFT, dtype=np.float32)
    off = (N_FFT - WIN) // 2
    window[off: off + WIN] = np.hanning(WIN).astype(np.float32)   # torch.hann_window(WIN, periodic=False)
    filters = mel_filters()
    out = np.empty((n_frames, N_MELS), dtype=np.float32)
    block = 8192
    for start in range(0, n_frames, block):
        stop = min(start + block, n_frames)
        idx = np.arange(start, stop)[:, None] * HOP + np.arange(N_FFT)[None, :]
        frames = yp[idx] * window[None, :]
        spec = np.fft.rfft(frames, axis=1)
        power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2).astype(np.float32)
        out[start:stop] = np.log(power @ filters + LOG_GUARD)
    return out


# ---------------------------------------------------------------- arrival-order speaker cache (reference offline loop)
class _SpeakerCache:
    """Numpy port of transformers' Nemotron3DiarizationSpeakerCache with the offline sizes."""

    def __init__(self) -> None:
        self.embeds = np.zeros((CACHE_LEN, 512), dtype=np.float32)
        self.probs = np.zeros((CACHE_LEN, NUM_SPEAKERS), dtype=np.float32)
        self.fifo = np.zeros((FIFO_LEN, 512), dtype=np.float32)
        self.n_cache = 0
        self.n_fifo = 0
        budget = CACHE_LEN // NUM_SPEAKERS - NUM_SILENCE
        self.min_positive = math.floor(budget * MIN_POS_RATE)
        self.n_strong = math.floor(budget * STRONG_RATE)
        self.n_weak = math.floor(budget * WEAK_RATE)

    def get_embeds(self) -> np.ndarray:
        return np.concatenate([self.embeds[: self.n_cache], self.fifo[: self.n_fifo]], axis=0)

    @staticmethod
    def _pool_probs(logits: np.ndarray) -> np.ndarray:
        """Speaker probabilities at the encoder frame rate (mean over each group of 8 mel frames)."""
        p = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))
        n = p.shape[0] // SUBSAMPLING
        return p[: n * SUBSAMPLING].reshape(n, SUBSAMPLING, -1).mean(axis=1)

    @staticmethod
    def _boost(scores: np.ndarray, k: int, boost: float) -> np.ndarray:
        """Per speaker, add `boost` to the k highest-scoring frames (frames axis = 0)."""
        idx = np.argpartition(-scores, k - 1, axis=0)[:k]
        add = np.zeros_like(scores)
        np.put_along_axis(add, idx, boost, axis=0)
        return np.where(np.isneginf(scores), -np.inf, scores + add)

    def _compress(self, embeds: np.ndarray, probs: np.ndarray, silence: np.ndarray):
        """Keep the CACHE_LEN most important frames (grouped by speaker, arrival order within a speaker)."""
        n = probs.shape[0]
        thr = SCORE_THRESHOLD
        log_p = np.log(np.maximum(probs, thr))
        log_c = np.log(np.maximum(1.0 - probs, thr))
        scores = log_p - log_c + log_c.sum(axis=-1, keepdims=True) - math.log(0.5)
        is_speech = probs > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_pos = scores > 0
        has_enough = is_pos.sum(axis=1, keepdims=True) >= self.min_positive
        scores = np.where(~is_pos & is_speech & has_enough, -np.inf, scores)
        scores[CACHE_LEN:] += LATEST_BOOST
        scores = self._boost(scores, self.n_strong, -2.0 * math.log(0.5))
        scores = self._boost(scores, self.n_weak, -math.log(0.5))
        # reserve silence slots: one padded row of +inf scores per speaker
        scores = np.vstack([scores, np.full((NUM_SILENCE, NUM_SPEAKERS), np.inf, dtype=np.float32)])
        embeds = np.vstack([embeds, np.repeat(silence[None], NUM_SILENCE, axis=0)])
        probs = np.vstack([probs, np.zeros((NUM_SILENCE, NUM_SPEAKERS), dtype=np.float32)])
        num_scored = n + NUM_SILENCE
        sentinel = num_scored * NUM_SPEAKERS
        flat = scores.T.reshape(-1)                # speaker-major
        idx = np.argpartition(-flat, CACHE_LEN - 1)[:CACHE_LEN]
        idx = np.where(np.isneginf(flat[idx]), sentinel, idx)
        idx = np.sort(idx)
        frame_idx = np.where(idx == sentinel, n, np.minimum(idx % num_scored, n))
        return embeds[frame_idx], probs[frame_idx]

    def update(self, chunk_input_embeds: np.ndarray, logits: np.ndarray, silence: np.ndarray, num_chunk: int) -> None:
        probs = self._pool_probs(logits)
        chunk_start = self.n_cache + self.n_fifo
        chunk_emb = chunk_input_embeds[chunk_start: chunk_start + num_chunk]
        fifo = np.concatenate([self.fifo[: self.n_fifo], chunk_emb], axis=0)
        if fifo.shape[0] > FIFO_LEN:
            popped = min(max(UPDATE_PERIOD, fifo.shape[0] - FIFO_LEN), fifo.shape[0])
            fifo_probs = np.concatenate([probs[self.n_cache: self.n_cache + self.n_fifo],
                                         probs[chunk_start: chunk_start + num_chunk]], axis=0)
            stored = probs[: self.n_cache]
            cache_emb = np.concatenate([self.embeds[: self.n_cache], fifo[:popped]], axis=0)
            cache_probs = np.concatenate([stored, fifo_probs[:popped]], axis=0)
            fifo = fifo[popped:]
            if cache_emb.shape[0] > CACHE_LEN:
                cache_emb, cache_probs = self._compress(cache_emb, cache_probs, silence)
            self.n_cache = cache_emb.shape[0]
            self.embeds[: self.n_cache] = cache_emb
            self.probs[: self.n_cache] = cache_probs
        self.n_fifo = fifo.shape[0]
        self.fifo[: self.n_fifo] = fifo


def _infer(sess, feats: np.ndarray) -> np.ndarray:
    """Chunked offline inference over (T, 128) features -> logits (T, 8) at the 10 ms frame rate."""
    total = feats.shape[0]
    total_enc = -(-total // SUBSAMPLING)
    cache = _SpeakerCache()
    outs = []
    for start in range(0, total_enc, CHUNK_LEN):
        end = min(start + CHUNK_LEN, total_enc)
        num_chunk = end - start
        sub = feats[start * SUBSAMPLING: min((end + RIGHT_CONTEXT) * SUBSAMPLING, total)]
        sub_enc = -(-sub.shape[0] // SUBSAMPLING)
        cached = cache.get_embeds()
        feed = {
            "input_features": np.ascontiguousarray(sub[None]),
            "cached_embeds": np.ascontiguousarray(cached[None]),
            "attention_mask": np.ones((1, cached.shape[0] + sub_enc), dtype=np.int64),
        }
        logits, new_emb, silence = sess.run(None, feed)
        cache.update(np.concatenate([cached, new_emb[0]], axis=0), logits[0], silence, num_chunk)
        c0 = cached.shape[0] * SUBSAMPLING
        outs.append(logits[0][c0: c0 + num_chunk * SUBSAMPLING])
    return np.concatenate(outs, axis=0)[:total]


def decode(logits: np.ndarray, threshold: float = 0.5) -> list[dict]:
    """Per-frame speaker probabilities -> [{start, end, speaker: 'S0'...}], speakers numbered by first arrival."""
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float32)))
    active = probs > threshold
    raw: list[tuple[float, float, int]] = []
    for spk in range(active.shape[1]):
        col = active[:, spk]
        if not col.any():
            continue
        d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        for a, b in zip(starts.tolist(), ends.tolist()):
            raw.append((round(a * FRAME_DURATION, 2), round(b * FRAME_DURATION, 2), spk))
    raw.sort(key=lambda s: (s[0], s[1], s[2]))
    rename: dict[int, str] = {}
    turns = []
    for start, end, spk in raw:
        if end <= start:
            continue
        if spk not in rename:
            rename[spk] = f"S{len(rename)}"
        turns.append({"start": start, "end": end, "speaker": rename[spk]})
    return turns


def _session(graph: Path, threads: int, use_cuda: bool):
    """Cached ONNX Runtime session (loading the 398 MB model takes a few seconds; a chunked job calls this once per piece)."""
    global _SESSION, _SESSION_KEY
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if use_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    key = (str(graph), threads, tuple(providers))
    if _SESSION is None or _SESSION_KEY != key:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(1, threads)
        _SESSION = ort.InferenceSession(str(graph), so, providers=providers)
        _SESSION_KEY = key
    return _SESSION


def diarize(wav_path: str | Path, cfg, log=print) -> list[dict]:
    """Run Nemotron 3 Diarization on a wav file -> [{start, end, speaker: 'S0'...}]."""
    graph = ensure_models(cfg, log=log)
    samples = np.asarray(decode_audio(wav_path, sr=SAMPLE_RATE), dtype=np.float32).reshape(-1)
    if samples.size == 0:
        raise ValueError("no audio to diarize")
    threads = int(_num(cfg, "diarize.nemotron_threads", 4))
    threshold = _num(cfg, "diarize.nemotron_threshold", 0.5)
    want = str(cfg.get("diarize.device", cfg.get("device", "cpu")) or "cpu").strip().lower()
    sess = _session(graph, threads, want == "cuda")
    logits = _infer(sess, logmel(samples))
    turns = decode(logits, threshold)

    n = cfg.get("diarize.num_speakers")
    if n:
        n = int(n)
        dur: dict[str, float] = {}
        for t in turns:
            dur[t["speaker"]] = dur.get(t["speaker"], 0.0) + (t["end"] - t["start"])
        keep = set(sorted(dur, key=lambda s: (-dur[s], s))[:max(1, n)])
        if len(keep) < len(dur):
            turns = [t for t in turns if t["speaker"] in keep]
            remap = {old: f"S{i}" for i, old in enumerate(sorted(keep, key=lambda s: min(
                t["start"] for t in turns if t["speaker"] == s)))}
            turns = [{"start": t["start"], "end": t["end"], "speaker": remap[t["speaker"]]} for t in turns]

    speakers = sorted({t["speaker"] for t in turns})
    log(f"[diarize] Nemotron 3 Diarization (ONNX, token-free): {len(speakers)} speaker(s), {len(turns)} turn(s) "
        f"for {samples.size / SAMPLE_RATE:.1f}s audio")
    return turns
