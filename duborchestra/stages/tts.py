"""Stage 6: tts — zero-shot voice cloning per speaker (VoxCPM2) or a CPU draft (Edge-TTS).

Reference clips are extracted automatically from the episode itself: for every
speaker we take the longest clean diarization turn inside [ref_min, ref_max] seconds,
cut it out of the original audio and pair it with its transcript. No manual clip,
no training.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
from collections import defaultdict
from pathlib import Path

from ..languages import EDGE_VOICES, clone_supported
from ..utils import audio_duration, cut_audio, load_json, save_json


# --------------------------------------------------------------------------- refs
def pick_refs(turns: list[dict], lines: list[dict], cfg) -> dict:
    """Choose one reference window per speaker: {speaker: {start, end, text}}."""
    lo = float(cfg.get("tts.ref_min_seconds", 8))
    hi = float(cfg.get("tts.ref_max_seconds", 20))
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for t in turns:
        by_spk[t["speaker"]].append(t)

    refs: dict[str, dict] = {}
    for spk, ts in by_spk.items():
        cands = [(t["end"] - t["start"], t) for t in ts if lo <= (t["end"] - t["start"]) <= hi]
        if cands:
            _, best = max(cands, key=lambda x: x[0])
            s, e = float(best["start"]), float(best["end"])
        else:
            best = max(ts, key=lambda t: t["end"] - t["start"])
            s = float(best["start"])
            e = min(float(best["end"]), s + hi)
            if e - s < 1.0:
                continue
        text = " ".join(
            ln["text"] for ln in lines
            if s <= (float(ln["start"]) + float(ln["end"])) / 2.0 <= e
        ).strip()
        refs[spk] = {"start": round(s, 3), "end": round(e, 3), "text": text}
    return refs


def build_refs(turns: list[dict], lines: list[dict], cfg, workdir: Path, audio_src: str | Path) -> dict:
    workdir = Path(workdir)
    refs_dir = workdir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    refs = pick_refs(turns, lines, cfg)
    for spk, ref in refs.items():
        wav = refs_dir / f"{spk}.wav"
        if not wav.exists():
            cut_audio(audio_src, wav, ref["start"], ref["end"] - ref["start"], sr=16000)
        ref["audio"] = str(wav)
    save_json(refs_dir / "refs.json", refs)
    return refs


# ------------------------------------------------------------------------ backends
def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


class VoxCPMBackend:
    """VoxCPM2 (Apache-2.0): zero-shot cloning, 30 languages, 48 kHz, ~8 GB VRAM - or system RAM on the CPU."""

    def __init__(self, cfg):
        from voxcpm import VoxCPM

        self.cfg = cfg
        dev = str(cfg.get("tts.device", "auto") or "auto").strip().lower()
        if dev in ("", "auto"):
            dev = str(cfg.get("device", "cpu") or "cpu").strip().lower()
        self.device = dev
        # voxcpm accepts cpu / cuda / mps explicitly; anything else (xpu) lets it pick, then .to() below
        load_dev = "cuda" if dev.startswith("cuda") else (dev if dev in ("cpu", "mps") else None)
        self.model = VoxCPM.from_pretrained(cfg.get("tts.model", "openbmb/VoxCPM2"), load_denoiser=False,
                                            device=load_dev)
        self.sr = int(getattr(getattr(self.model, "tts_model", None), "sample_rate", 48000))
        self._unsupported: set[str] = set()      # kwargs this voxcpm build rejects (learned from TypeError)
        self._n_lines = 0                        # used to vary the global seed per line when `seed` is unsupported
        if dev in ("cuda", "xpu", "mps") and hasattr(self.model, "to"):
            try:
                self.model.to(dev)          # best effort: some builds pick the device themselves
            except Exception:  # noqa: BLE001
                pass

    def _seed_everything(self, seed: int) -> None:
        """Seed Python/numpy/torch for builds whose generate() has no `seed` argument."""
        import random

        random.seed(seed)
        try:
            import numpy as np

            np.random.seed(seed % (2 ** 32))
        except Exception:  # noqa: BLE001
            pass
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:  # noqa: BLE001
            pass

    def _generate(self, kw: dict):
        """Call model.generate(**kw), dropping keyword arguments this voxcpm build does not know.

        voxcpm versions differ (e.g. released builds forward **kwargs to _generate(), which has no `seed`
        -> "VoxCPM._generate() got an unexpected keyword argument 'seed'"). Instead of failing every line,
        learn the unsupported names once and seed the RNGs globally for `seed`.
        """
        kw = {k: v for k, v in kw.items() if k not in self._unsupported}
        for _ in range(8):
            try:
                return self.model.generate(**kw)
            except TypeError as exc:
                m = re.search(r"unexpected keyword argument ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", str(exc))
                name = m.group(1) if m else ""
                if not name or name not in kw:
                    raise
                print(f"[tts] this VoxCPM build does not accept '{name}' - retrying without it", flush=True)
                self._unsupported.add(name)
                val = kw.pop(name)
                if name == "seed" and val is not None:
                    self._seed_everything(int(val) + self._n_lines)
                    self._n_lines += 1
        return self.model.generate(**kw)

    def synth(self, text: str, out_path: Path, ref: dict | None = None) -> None:
        import soundfile as sf

        c = self.cfg
        seed = int(c.get("tts.seed", 42))
        kw = dict(
            text=text,
            cfg_value=float(c.get("tts.cfg_value", 2.0)),
            inference_timesteps=int(c.get("tts.inference_timesteps", 10)),
        )
        if "seed" in self._unsupported:          # this build has no `seed=` argument: seed the RNGs instead
            self._seed_everything(seed + self._n_lines)
            self._n_lines += 1
        else:
            kw["seed"] = seed
        if ref and ref.get("audio"):
            kw["reference_wav_path"] = ref["audio"]
            if ref.get("text"):
                kw["prompt_wav_path"] = ref["audio"]
                kw["prompt_text"] = ref["text"]
        try:
            wav = self._generate(kw)
        except Exception:  # noqa: BLE001 - prompt/reference pair rejected by this build -> retry without prompt
            kw2 = {k: v for k, v in kw.items() if k not in ("prompt_wav_path", "prompt_text")}
            wav = self._generate(kw2)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, self.sr)


def speaker_indices(speakers: list[str]) -> dict[str, int]:
    """Stable speaker -> voice slot. Global ids from the SpeakerBank (G0, G1...) keep their own number,
    so a person gets the same draft voice in every chunk even when a chunk lacks some speakers."""
    out: dict[str, int] = {}
    for i, s in enumerate(speakers):
        m = re.fullmatch(r"G(\d+)", str(s))
        out[s] = int(m.group(1)) if m else i
    return out


def edge_voices_for(cfg) -> list[str]:
    """Draft voices for the target language: config by-lang map -> built-in locale map -> tts.edge_voices."""
    target = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
    by_lang = cfg.get("tts.edge_voices_by_lang") or {}
    if isinstance(by_lang, dict) and by_lang.get(target):
        return list(by_lang[target])
    if target in EDGE_VOICES:
        return list(EDGE_VOICES[target])
    return list(cfg.get("tts.edge_voices") or ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"])


class EdgeBackend:
    """Edge-TTS draft voices: CPU, free, no cloning. Good for a first client preview."""

    def __init__(self, cfg):
        import edge_tts  # noqa: F401

        self.cfg = cfg
        self.voices = edge_voices_for(cfg)

    def synth(self, text: str, out_path: Path, ref: dict | None = None, speaker_index: int = 0) -> None:
        import edge_tts

        voice = self.voices[speaker_index % len(self.voices)]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _run_async(edge_tts.Communicate(text, voice).save(str(out_path)))


def _cfg_with(cfg, path: str, value):
    """Shallow copy of cfg with one dot-path changed (works for Config and dict-like test doubles)."""
    import copy

    c = copy.deepcopy(cfg)
    c.set(path, value)
    return c


def make_backend(cfg):
    backend = str(cfg.get("tts.backend", "auto"))
    if backend == "auto":           # normally resolved by hardware.resolve(); safe fallback for direct calls
        backend = "voxcpm"
    if backend == "voxcpm":
        return VoxCPMBackend(cfg)
    if backend == "edge":
        return EdgeBackend(cfg)
    raise ValueError(f"unknown tts backend: {backend}")


def run_tts(lines: list[dict], refs: dict, cfg, workdir: Path, out_path: str | Path) -> list[dict]:
    workdir = Path(workdir)
    wav_dir = workdir / "tts"
    wav_dir.mkdir(parents=True, exist_ok=True)
    target = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
    if str(cfg.get("tts.backend", "auto")).strip().lower() == "voxcpm" and target and not clone_supported(target):
        print(f"[tts] '{target}' is not a VoxCPM2 clone language - using Edge draft voices for it")
        cfg = _cfg_with(cfg, "tts.backend", "edge")
    try:
        backend = make_backend(cfg)
    except Exception as exc:  # noqa: BLE001 - clone could not start on the chosen device
        backend = None
        clone = str(cfg.get("tts.backend", "auto")) == "voxcpm"
        cur_dev = str(cfg.get("tts.device", "") or cfg.get("device", "")).strip().lower()
        if clone and bool(cfg.get("tts.cpu_clone", True)) and cur_dev != "cpu":
            # PyTorch cannot spill VRAM to RAM like llama.cpp: either the model fits on the card or it does
            # not. The RAM path is running the clone on the CPU (weights in system RAM) - slow, keeps the voice.
            print(f"[tts] voice clone could not start on {cur_dev or 'the GPU'} ({type(exc).__name__}: {exc}); "
                  f"retrying on the CPU in system RAM - slower, but the cloned voice is kept")
            try:
                cfg = _cfg_with(cfg, "tts.device", "cpu")
                backend = make_backend(cfg)
            except Exception as exc2:  # noqa: BLE001
                print(f"[tts] CPU clone unavailable too ({type(exc2).__name__}: {exc2})")
        if backend is None:
            if clone and bool(cfg.get("tts.fallback_to_edge", True)):
                print("[tts] voice clone unavailable on this machine; falling back to edge draft voices")
                cfg = _cfg_with(cfg, "tts.backend", "edge")
                backend = make_backend(cfg)
            else:
                raise exc
    speakers = sorted({ln["speaker"] for ln in lines})
    spk_index = speaker_indices(speakers)

    out_lines = []
    for ln in lines:
        ln = dict(ln)
        ln.setdefault("flags", [])
        text = (ln.get("translation") or ln.get("text") or "").strip()
        wav = wav_dir / f"line_{int(ln['id']):04d}.wav"
        if not text:
            ln["flags"].append("empty_text")
        elif not wav.exists() or wav.stat().st_size == 0:
            try:
                if isinstance(backend, EdgeBackend):
                    backend.synth(text, wav, None, spk_index.get(ln["speaker"], 0))
                else:
                    backend.synth(text, wav, refs.get(ln["speaker"]))
            except Exception as exc:  # noqa: BLE001 - one bad line must not kill the run
                print(f"[tts] line {ln['id']} failed: {exc}")
                ln["flags"].append("tts_failed")
        if wav.exists() and wav.stat().st_size > 0:
            ln["audio_path"] = str(wav)
            ln["audio_dur"] = round(audio_duration(wav), 3)
        out_lines.append(ln)

    save_json(out_path, out_lines)
    return out_lines
