"""Token-free speaker diarization with sherpa-onnx (ONNX Runtime, no PyTorch, no account, no token).

Used automatically when no Hugging Face token is available (`diarize.backend: auto`), or explicitly
with `diarize.backend: sherpa`. Pipeline:
  segmentation  pyannote/segmentation-3.0 exported to ONNX          (~6 MB)
  embedding     NeMo TitaNet Small (or 3D-Speaker ERes2Net zh/en)   (~40 MB)
  clustering    fast agglomerative clustering, threshold = distance  (auto speaker count)
All three model files are plain downloads from the k2-fsa/sherpa-onnx GitHub releases: no Hugging
Face gate, no token, no login. They are fetched once into <duborchestra home>/models/sherpa and
reused by every job (diarization and the SpeakerBank speaker embeddings).

Quality note (measured / published): it is a notch below pyannote community-1 (same segmentation
family as pyannote 3.1, simpler clustering). On clean 2-3 speaker podcast audio the speaker
attribution is reliable; `sherpa_min_duration_off` 1.0 avoids holes at sentence pauses.
"""

from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .utils import decode_audio

SAMPLE_RATE = 16000
_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEG_URL = f"{_RELEASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
SEG_FILE = "pyannote-segmentation-3-0.onnx"
SEG_MIN_BYTES = 1 << 20
EMBED_MIN_BYTES = 10 << 20
# key -> (local file name, url, approximate size in MB)
EMBEDDINGS: dict[str, tuple[str, str, int]] = {
    "nemo_en_titanet_small": (
        "nemo_en_titanet_small.onnx",
        f"{_RELEASE}/speaker-recongition-models/nemo_en_titanet_small.onnx",
        40,
    ),
    "3dspeaker_eres2net_zh_en": (
        "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        f"{_RELEASE}/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        40,
    ),
}
DEFAULT_EMBEDDING = "nemo_en_titanet_small"

_EXTRACTOR = None
_EXTRACTOR_KEY: str | None = None


def _num(cfg, key: str, default: float) -> float:
    v = cfg.get(key)
    return float(default if v is None else v)


def models_dir(cfg) -> Path:
    d = cfg.get("diarize.sherpa_model_dir")
    if d:
        return Path(d)
    home = os.environ.get("DUBORCHESTRA_HOME") or str(Path.home() / ".duborchestra")
    return Path(home) / "models" / "sherpa"


def _download(url: str, dst: Path, log=print, min_bytes: int = 1 << 20) -> None:
    """Fetch `url` into `dst` (atomic, one retry, size sanity check). Works with http(s) and file://."""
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
            os.replace(tmp, dst)
            return
        except Exception as exc:  # noqa: BLE001 - retry once, then report
            last = exc
            try:
                tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(f"could not download {url}: {last}")


def ensure_models(cfg, log=print) -> dict[str, Path]:
    """Download (first run only) and return the segmentation + embedding ONNX model paths."""
    d = models_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)

    seg_override = cfg.get("diarize.sherpa_seg_model")
    if seg_override:
        seg = Path(seg_override)
    else:
        seg = d / SEG_FILE
        if not seg.exists() or seg.stat().st_size < SEG_MIN_BYTES:
            archive = d / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
            log(f"[diarize] downloading {archive.name} (~7 MB, first run only) ...")
            _download(SEG_URL, archive, log=log, min_bytes=SEG_MIN_BYTES)
            tmp = seg.with_name(seg.name + ".part")
            with tarfile.open(archive, "r:bz2") as t:
                member = None
                for m in t.getmembers():
                    if m.isfile() and m.name.replace("\\", "/").endswith("/model.onnx"):
                        member = m
                        break
                if member is None:
                    raise RuntimeError("segmentation archive has no model.onnx")
                src = t.extractfile(member)
                with src, open(tmp, "wb") as f:
                    shutil.copyfileobj(src, f)
            os.replace(tmp, seg)
            try:
                archive.unlink()
            except OSError:
                pass

    emb_override = cfg.get("diarize.sherpa_embed_model")
    if emb_override:
        emb = Path(emb_override)
    else:
        key = str(cfg.get("diarize.sherpa_embedding") or DEFAULT_EMBEDDING).strip().lower()
        fname, url, mb = EMBEDDINGS.get(key, EMBEDDINGS[DEFAULT_EMBEDDING])
        emb = d / fname
        if not emb.exists() or emb.stat().st_size < EMBED_MIN_BYTES:
            log(f"[diarize] downloading {fname} (~{mb} MB, first run only) ...")
            _download(url, emb, log=log, min_bytes=EMBED_MIN_BYTES)
    return {"segmentation": seg, "embedding": emb}


def diarize(wav_path: str | Path, cfg, log=print) -> list[dict]:
    """Run sherpa-onnx offline diarization on a wav file -> [{start, end, speaker: 'S0'...}]."""
    import sherpa_onnx

    paths = ensure_models(cfg, log=log)
    samples = np.asarray(decode_audio(wav_path, sr=SAMPLE_RATE), dtype=np.float32).reshape(-1)
    if samples.size == 0:
        raise ValueError("no audio to diarize")
    threads = int(_num(cfg, "diarize.sherpa_threads", 4))
    n = cfg.get("diarize.num_speakers")
    num_clusters = int(n) if n else -1
    threshold = _num(cfg, "diarize.sherpa_threshold", 0.5)
    min_on = _num(cfg, "diarize.sherpa_min_duration_on", 0.3)
    min_off = _num(cfg, "diarize.sherpa_min_duration_off", 1.0)

    conf = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(paths["segmentation"])),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(paths["embedding"]), num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_clusters, threshold=threshold),
        min_duration_on=min_on,
        min_duration_off=min_off,
    )
    if not conf.validate():
        raise RuntimeError("invalid sherpa-onnx diarization configuration (check the model files)")
    sd = sherpa_onnx.OfflineSpeakerDiarization(conf)
    log(f"[diarize] sherpa-onnx (token-free): "
        f"{'auto speaker count' if num_clusters < 0 else f'{num_clusters} speaker(s)'}, threshold={threshold}")
    result = sd.process(samples).sort_by_start_time()
    turns = []
    for s in result:
        start, end = float(s.start), float(s.end)
        if end > start:
            turns.append({"start": start, "end": end, "speaker": f"S{int(s.speaker)}"})
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def _extractor(cfg, log=print):
    global _EXTRACTOR, _EXTRACTOR_KEY
    import sherpa_onnx

    paths = ensure_models(cfg, log=log)
    key = str(paths["embedding"])
    if _EXTRACTOR is None or _EXTRACTOR_KEY != key:
        threads = int(_num(cfg, "diarize.sherpa_threads", 4))
        _EXTRACTOR = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=key, num_threads=threads))
        _EXTRACTOR_KEY = key
    return _EXTRACTOR


def embed_clip(wav_path: str | Path, cfg, log=print) -> list[float]:
    """L2-normalised speaker embedding (TitaNet, 192-d) of a 16 kHz mono clip (token-free)."""
    ext = _extractor(cfg, log=log)
    x = np.asarray(decode_audio(wav_path, sr=SAMPLE_RATE), dtype=np.float32).reshape(-1)
    if x.size < 1600:
        raise ValueError("clip too short for a speaker embedding")
    stream = ext.create_stream()
    stream.accept_waveform(SAMPLE_RATE, x)
    if not ext.is_ready(stream):
        raise ValueError("clip too short for a speaker embedding")
    v = np.asarray(ext.compute(stream), dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v)) or 1.0
    return [float(t) for t in (v / n)]
