"""Cross-chunk speaker identity: one voice per person for the whole video.

Each piece is diarized on its own, so local labels (S0, S1...) restart every piece. The bank
embeds each speaker's reference clip (pyannote/embedding with a HF token, or the token-free
sherpa-onnx TitaNet embedding otherwise), matches it against the speakers it
already knows (cosine similarity) and keeps ONE reference clip per global speaker (G0, G1...).
Every piece's TTS clones from that bank clip, so a person sounds the same from start to end, and
the Edge draft voices map to the same slot too (G1 always gets voice slot 1).

If the embedding model cannot be loaded (offline first run), the bank degrades gracefully: each
piece gets fresh ids and per-piece reference clips - cloned voices still come from the person's own
audio inside that piece.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from .utils import cut_audio, decode_audio, load_json, save_json

_EMBED_MODEL = None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _default_embed(wav_path: str) -> list[float]:
    """pyannote/embedding (small WeSpeaker model) on a 16 kHz mono wav -> L2-normalised vector."""
    global _EMBED_MODEL
    import torch
    from pyannote.audio import Inference, Model

    if _EMBED_MODEL is None:
        _EMBED_MODEL = Inference(Model.from_pretrained("pyannote/embedding"), window="whole")
    x = decode_audio(wav_path, sr=16000)
    if x.size < 1600:
        raise ValueError("clip too short for a speaker embedding")
    wav = torch.from_numpy(np.asarray(x, dtype="float32"))[None, :]
    v = np.asarray(_EMBED_MODEL({"waveform": wav, "sample_rate": 16000}), dtype="float32").reshape(-1)
    n = float(np.linalg.norm(v)) or 1.0
    return [float(t) for t in (v / n)]


def _pick_embed(wav_path: str, cfg) -> list[float]:
    """Speaker embedding: pyannote/embedding only for the pyannote backend (HF token), else the
    token-free sherpa-onnx TitaNet embedding (used by the nemotron and sherpa backends). If the
    pyannote embedding cannot load (gated/offline), fall back to TitaNet so speaker identity still
    works without any Hugging Face token."""
    from . import deps, sherpa_diarize

    if deps.diarize_backend(cfg) in ("sherpa", "nemotron"):
        return sherpa_diarize.embed_clip(wav_path, cfg)
    try:
        return _default_embed(wav_path)
    except Exception:  # noqa: BLE001 - gated / offline / pyannote missing -> token-free embedding
        return sherpa_diarize.embed_clip(wav_path, cfg)


class SpeakerBank:
    """Global speaker registry: embedding match + one growing reference clip per speaker."""

    def __init__(self, bank_dir: str | Path, cfg, embed_fn=None, log=print):
        self.dir = Path(bank_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.log = log
        self.threshold = float(cfg.get("chunk.speaker_match_threshold", 0.70))
        self.ref_max = float(cfg.get("tts.ref_max_seconds", 20.0))
        self.index_path = self.dir / "bank.json"
        self._embed_fn = embed_fn
        self._embed_warned = False
        self.data: dict = {"input": None, "speakers": []}
        if self.index_path.exists():
            try:
                loaded = load_json(self.index_path, None)
                if isinstance(loaded, dict) and isinstance(loaded.get("speakers"), list):
                    self.data = loaded
            except Exception:  # noqa: BLE001 - corrupt index: start fresh
                pass

    # ------------------------------------------------------------ persistence
    def save(self) -> None:
        save_json(self.index_path, self.data)

    def reset(self) -> None:
        self.data = {"input": None, "speakers": []}
        for p in self.dir.glob("G*.wav"):
            try:
                p.unlink()
            except OSError:
                pass
        self.save()

    def reset_if_changed(self, input_path: str | Path) -> None:
        if self.data.get("input") != str(input_path):
            self.reset()
            self.data["input"] = str(input_path)
            self.save()

    # ------------------------------------------------------------ embedding
    def embed(self, wav_path: str | Path) -> list[float] | None:
        try:
            return (self._embed_fn or (lambda p: _pick_embed(p, self.cfg)))(str(wav_path))
        except Exception as exc:  # noqa: BLE001 - degrade to per-piece voices
            if not self._embed_warned:
                self._embed_warned = True
                self.log(f"[speakers] embedding unavailable ({type(exc).__name__}: {exc}) - "
                         f"speaker identity will not carry across pieces")
            return None

    # ------------------------------------------------------------ matching
    def assign(self, local_speaker: str, clip_wav: str | Path | None = None, chunk_index: int = 0) -> str:
        """Return the global id for a piece's local speaker, creating it (and its clip) if new."""
        speakers = self.data.setdefault("speakers", [])
        emb = self.embed(clip_wav) if clip_wav is not None else None
        sp = None
        if emb is not None:
            best, best_sim = None, -1.0
            for cand in speakers:
                e = cand.get("embedding")
                if not e:
                    continue
                sim = _cosine(emb, e)
                if sim > best_sim:
                    best, best_sim = cand, sim
            if best is not None and best_sim >= self.threshold:
                sp = best
                k = int(sp.get("matches", 1)) + 1
                sp["embedding"] = [(a * (k - 1) + b) / k for a, b in zip(sp["embedding"], emb)]
                sp["matches"] = k
        if sp is None:
            sp = {"id": f"G{len(speakers)}", "embedding": emb, "ref": None, "seconds": 0.0,
                  "matches": 1, "chunks": [], "local": []}
            speakers.append(sp)
        if chunk_index not in sp["chunks"]:
            sp["chunks"].append(chunk_index)
        if local_speaker not in sp["local"]:
            sp["local"].append(local_speaker)
        if clip_wav is not None:
            self._add_ref(sp, clip_wav)
        return sp["id"]

    def _add_ref(self, sp: dict, clip_wav: str | Path) -> None:
        """Store / extend the speaker's reference clip up to tts.ref_max_seconds."""
        try:
            have = float(sp.get("seconds") or 0.0)
            cur = (self.dir / sp["ref"]) if sp.get("ref") else None
            if cur is not None and cur.exists() and have >= self.ref_max - 0.25:
                return
            new = np.asarray(decode_audio(clip_wav, sr=16000), dtype="float32").reshape(-1)
            if new.size == 0:
                return
            cap = int(self.ref_max * 16000)
            if cur is not None and cur.exists() and have > 0:
                old = np.asarray(decode_audio(cur, sr=16000), dtype="float32").reshape(-1)
                room = max(0, cap - old.size)
                merged = np.concatenate([old[:cap], new[:room]])
            else:
                merged = new[:cap]
            out = self.dir / f"{sp['id']}.wav"
            pcm = (np.clip(merged, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm)
            sp["ref"] = out.name
            sp["seconds"] = round(merged.size / 16000.0, 3)
        except Exception as exc:  # noqa: BLE001 - a missing ref must not kill the job
            self.log(f"[speakers] could not store reference for {sp['id']}: {exc}")

    def refs_for(self, lines: list[dict] | None = None) -> dict[str, str]:
        """{global speaker id: reference wav path} for the speakers in `lines` (all when None)."""
        need = {str(ln.get("speaker")) for ln in lines} if lines is not None else None
        out: dict[str, str] = {}
        for sp in self.data.get("speakers", []):
            if not sp.get("ref"):
                continue
            p = self.dir / sp["ref"]
            if not p.exists():
                continue
            if need is None or sp["id"] in need:
                out[sp["id"]] = str(p)
        return out


def assign_chunk(bank: SpeakerBank, cfg, audio_src: str | Path, workdir: str | Path,
                 turns: list[dict], lines: list[dict], chunk_index: int = 0) -> dict[str, str]:
    """Map a piece's local speakers (S0, S1...) to global ids (G0, G1...) and relabel lines + turns.

    Each local speaker's reference clip is picked exactly like the single-pass TTS stage does
    (tts.pick_refs), cut from the piece audio and handed to the bank. Returns {local: global}.
    """
    from .stages import tts as tts_mod

    work = Path(workdir) / "_speaker_refs"
    work.mkdir(parents=True, exist_ok=True)
    refs = tts_mod.pick_refs(turns, lines, cfg)
    locals_ = sorted({str(t["speaker"]) for t in turns} | {str(ln["speaker"]) for ln in lines})
    mapping: dict[str, str] = {}
    for spk in locals_:
        ref = refs.get(spk)
        clip = None
        if ref and float(ref["end"]) - float(ref["start"]) >= 0.5:
            clip = work / f"{spk}.wav"
            try:
                cut_audio(audio_src, clip, float(ref["start"]), float(ref["end"]) - float(ref["start"]), sr=16000)
                if not clip.exists() or clip.stat().st_size <= 44:
                    clip = None
            except Exception:  # noqa: BLE001
                clip = None
        mapping[spk] = bank.assign(spk, clip, chunk_index)
    for ln in lines:
        ln["speaker"] = mapping.get(str(ln["speaker"]), str(ln["speaker"]))
    for t in turns:
        t["speaker"] = mapping.get(str(t["speaker"]), str(t["speaker"]))
    save_json(work / "mapping.json", {"chunk": chunk_index, "mapping": mapping})
    return mapping
