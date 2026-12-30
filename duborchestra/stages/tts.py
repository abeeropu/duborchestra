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
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..languages import (EDGE_VOICES, MAYA_LANGS, MMS_TTS_REPOS, XTTS_LANGS, clone_supported, maya_supported,
                         mms_supported, xtts_supported)
from ..utils import audio_duration, bin_path, cut_audio, decode_audio, input_stamp, load_json, save_json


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
        # the transcript must be THIS speaker's lines only: a prompt_text that does not match the
        # reference audio pulls the cloned voice away from the person
        text = " ".join(
            ln["text"] for ln in lines
            if str(ln.get("speaker", spk)) == str(spk)
            and s <= (float(ln["start"]) + float(ln["end"])) / 2.0 <= e
        ).strip()
        refs[spk] = {"start": round(s, 3), "end": round(e, 3), "text": text}
    return refs


def _clean_voice_source(audio_src: str | Path, workdir: Path, cfg) -> str | Path:
    """Audio for the voice-reference clips: isolated speech when available, else the raw mix.

    A reference cut from the raw mix carries the music / room noise, and the clone picks that up.
    The isolated vocal stem (the same Demucs run the render stage reuses from this workdir) gives
    the cloner a clean voice, and `tts.denoise_refs` runs DeepFilterNet3 over it when installed.
    Purely an improvement: any failure falls back to the previous source.
    """
    if not bool(cfg.get("tts.clean_refs", True)):
        return audio_src
    backend = str(cfg.get("tts.backend", "auto") or "auto").strip().lower()
    target = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
    if backend not in ("voxcpm", "chatterbox", "xtts", "maya", "auto") or not (
            clone_supported(target) or xtts_supported(target) or maya_supported(target)):
        return audio_src                     # draft voices do not use reference clips
    try:
        from . import render as render_mod
        stems = render_mod.separate_stems(audio_src, workdir, cfg)
    except Exception as exc:  # noqa: BLE001 - clean refs are an improvement, never a requirement
        print(f"[tts] clean voice reference unavailable ({type(exc).__name__}: {exc}); using the original mix")
        return audio_src
    voc = (stems or {}).get("vocals")
    if voc:
        print("[tts] voice-reference clips cut from the isolated speech (cleaner clone reference)", flush=True)
        return _denoise_refs(voc, workdir, cfg)
    return audio_src


def _denoise_refs(voc: str | Path, workdir: Path, cfg) -> str | Path:
    """DeepFilterNet3-denoise the clean reference audio (tts.denoise_refs: auto | true | off)."""
    mode = str(cfg.get("tts.denoise_refs", "auto") or "auto").strip().lower()
    if mode in ("off", "false", "0", "no", "none"):
        return voc
    try:
        from ..utils import denoise as denoise_mod
    except Exception:  # noqa: BLE001
        return voc
    if mode == "auto" and not denoise_mod.available():
        return voc
    out = denoise_mod.denoise_wav(voc, Path(workdir) / "vocals_denoised.wav")
    if out:
        print("[tts] voice-reference clips denoised (DeepFilterNet3)", flush=True)
        return out
    return voc


def build_refs(turns: list[dict], lines: list[dict], cfg, workdir: Path, audio_src: str | Path) -> dict:
    workdir = Path(workdir)
    refs_dir = workdir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    refs = pick_refs(turns, lines, cfg)
    # reference clips belong to ONE source audio (+ one reference source: isolated speech or raw mix):
    # when the input changed (new file / --force on a different video in the same workdir) the old
    # clips must not be handed to the clone model
    ref_src = _clean_voice_source(audio_src, workdir, cfg)
    stamp = dict(input_stamp(audio_src), source=str(ref_src))
    stamp_path = refs_dir / "_source.json"
    cached = bool(stamp) and load_json(stamp_path, {}) == stamp
    for spk, ref in refs.items():
        wav = refs_dir / f"{spk}.wav"
        if not cached or not wav.exists() or wav.stat().st_size <= 44:
            cut_audio(ref_src, wav, ref["start"], ref["end"] - ref["start"], sr=16000)
        ref["audio"] = str(wav)
    if stamp:
        save_json(stamp_path, stamp)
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


def _load_voxcpm(VoxCPM, model_id: str, load_dev: str | None, dev: str):
    """VoxCPM.from_pretrained without the host-RAM spike that OOM-kills a 12.7 GB Colab VM.

    VoxCPM2 builds its ~2.3B-parameter model in fp32 on the CPU (~9 GB), casts it to bf16 (~4.6 GB) and
    then loads the bf16 checkpoint next to it (another ~4.6 GB) -> ~14 GB host RAM -> the OOM killer
    SIGKILLs the job right after "Running on device: cuda, dtype: bfloat16" (exit -9). On CUDA we build
    the weights straight on the GPU in bf16 (torch default device/dtype for the call), so only the
    checkpoint tensors touch host RAM, and skip torch.compile (`optimize=False`: inductor compile +
    warm-up generate cost minutes and more RAM on a T4). Falls back to the plain call on builds that
    do not accept `optimize` or the default-device switch.
    """
    import torch

    kw = dict(load_denoiser=False, device=load_dev)
    on_cuda = bool(load_dev) and str(load_dev).startswith("cuda")
    if not on_cuda:
        try:
            return VoxCPM.from_pretrained(model_id, optimize=False, **kw)
        except TypeError:
            return VoxCPM.from_pretrained(model_id, **kw)
    prev_dtype = torch.get_default_dtype()
    try:
        if hasattr(torch, "set_default_device"):
            torch.set_default_device("cuda")
        torch.set_default_dtype(torch.bfloat16)
        try:
            return VoxCPM.from_pretrained(model_id, optimize=False, **kw)
        except TypeError:
            return VoxCPM.from_pretrained(model_id, **kw)
    finally:
        torch.set_default_dtype(prev_dtype)
        if hasattr(torch, "set_default_device"):
            torch.set_default_device("cpu")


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
        self.model = _load_voxcpm(VoxCPM, cfg.get("tts.model", "openbmb/VoxCPM2"), load_dev, dev)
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


def edge_voice_available(cfg, target: str) -> bool:
    """True when Edge has a draft voice for `target` (built-in locale map or `tts.edge_voices_by_lang`)."""
    t = str(target or "").strip().lower()
    by_lang = cfg.get("tts.edge_voices_by_lang") or {}
    return bool((isinstance(by_lang, dict) and by_lang.get(t)) or t in EDGE_VOICES)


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


class ChatterboxBackend:
    """Chatterbox Multilingual (Resemble AI, MIT, 0.5B, 23 languages incl. Hindi): the low-VRAM clone.

    ~2-4 GB VRAM (fits a 6 GB card, where VoxCPM2's ~8 GB does not): zero-shot clone from a reference
    clip, emotion via `exaggeration`, pacing hint via `cfg_weight`; the timing solver's atempo handles
    the rest of the speaking rate. Outputs carry the PerTh watermark.
    """

    def __init__(self, cfg):
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        self.cfg = cfg
        dev = str(cfg.get("tts.device", "auto") or "auto").strip().lower()
        if dev in ("", "auto"):
            dev = str(cfg.get("device", "cpu") or "cpu").strip().lower()
        if dev.startswith("cuda") and torch.cuda.is_available():
            self.device = "cuda"
        elif dev == "mps":
            self.device = "mps"
        else:
            self.device = "cpu"
        model = cfg.get("tts.chatterbox_model", "ResembleAI/chatterbox")
        try:
            self.model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
        except TypeError:                       # older signature takes the repo id positionally
            self.model = ChatterboxMultilingualTTS.from_pretrained(model, device=self.device)
        self.sr = int(getattr(self.model, "sr", 24000))

    def synth(self, text: str, out_path: Path, ref: dict | None = None) -> None:
        import numpy as np
        import soundfile as sf

        c = self.cfg
        target = str(c.get("target_lang", "hi") or "hi").strip().lower()
        kw = dict(language_id=target,
                  exaggeration=float(c.get("tts.exaggeration", 0.5)),
                  cfg_weight=float(c.get("tts.cfg_weight", 0.5)))
        if ref and ref.get("audio"):
            kw["audio_prompt_path"] = ref["audio"]
        try:
            wav = self.model.generate(text, **kw)
        except TypeError:                       # older builds: no cfg_weight / exaggeration kwargs
            kw.pop("cfg_weight", None)
            kw.pop("exaggeration", None)
            wav = self.model.generate(text, **kw)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), arr, self.sr)


class XttsBackend:
    """Coqui XTTS-v2 (CPML, non-commercial): the small-GPU / CPU voice clone for student mode.

    17 languages incl. Hindi, Turkish and Arabic, zero-shot from a ~6 s clip, 24 kHz, ~1.9 GB weights.
    Needs the maintained fork `coqui-tts` (pip, import name TTS) and the CPML accepted on the model
    card. `models.license: any` is required for the auto plan to pick it; CPML forbids paid use.
    """

    def __init__(self, cfg):
        import torch
        from TTS.api import TTS

        self.cfg = cfg
        dev = str(cfg.get("tts.device", "auto") or "auto").strip().lower()
        if dev in ("", "auto"):
            dev = str(cfg.get("device", "cpu") or "cpu").strip().lower()
        if dev.startswith("cuda") and torch.cuda.is_available():
            self.device = "cuda"
        elif dev == "mps":
            self.device = "mps"
        else:
            self.device = "cpu"
        model = str(cfg.get("tts.xtts_model", "tts_models/multilingual/multi-dataset/xtts_v2"))
        self.tts = TTS(model)
        try:
            self.tts.to(self.device)
        except Exception:  # noqa: BLE001 - older builds keep the model on CPU, still works
            pass
        self.sr = 24000

    def synth(self, text: str, out_path: Path, ref: dict | None = None) -> None:
        target = str(self.cfg.get("target_lang", "hi") or "hi").strip().lower()
        lang = XTTS_LANGS.get(target, target)
        kw = dict(text=text, language=lang, file_path=str(out_path))
        if ref and ref.get("audio"):
            kw["speaker_wav"] = ref["audio"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tts.tts_to_file(**kw)


class MmsBackend:
    """Meta MMS-TTS (CC-BY-NC 4.0): open local draft voice (student mode) for the clone-less targets.

    One small VITS model per language (facebook/mms-tts-<code>), CPU-friendly, single voice, no
    cloning. Covers Urdu plus every Indian language of the fleet (as, bn, gu, kn, ml, mr, or, pa, ta,
    te, hi) and Turkish; in student mode it replaces the proprietary Edge cloud voice so the job stays
    local, and it is the only voice for Assamese / Odia / Punjabi without a 12 GB+ NVIDIA GPU.
    """

    def __init__(self, cfg):
        from transformers import AutoTokenizer, VitsModel

        self.cfg = cfg
        target = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
        repo = str(cfg.get("tts.mms_model") or MMS_TTS_REPOS.get(target) or "")
        if not repo:
            raise ValueError(f"no MMS-TTS model for language '{target}'")
        self.device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        self.model = VitsModel.from_pretrained(repo).to(self.device).eval()
        cfg_obj = getattr(self.model, "config", None)
        self.sr = int(getattr(cfg_obj, "sampling_rate", 16000) or 16000)

    def synth(self, text: str, out_path: Path, ref: dict | None = None) -> None:
        import numpy as np
        import soundfile as sf

        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in dict(inputs).items()}
        with _torch_no_grad():
            wav = self.model(**inputs).waveform
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), arr, self.sr)


class MayaBackend:
    """Maya 2 Native (Apache-2.0, permissive): 2.5B, 24 kHz, 12 languages (11 Indian + English incl.
    Hindi AND Bengali), 20 built-in voices + zero-shot cloning from a reference clip + transcript.

    Linux + NVIDIA GPU only (~7.7 GB steady / 9.2 GB peak, 12 GB+ card recommended). Package `maya3`
    from the MayaResearch/maya2-native repo. With `tts.maya_voice` null each speaker is registered
    once from its clean reference clip; set a built-in voice name (e.g. "Ahana", "Abhay") to skip
    cloning. No audio watermark.
    """

    DEFAULT_VOICE = "Ahana"

    def __init__(self, cfg):
        from maya3 import Maya3TTS

        self.cfg = cfg
        self.model_id = str(cfg.get("tts.maya_model", "maya-research/maya2-native") or "maya-research/maya2-native")
        self.tts = Maya3TTS.from_pretrained(self.model_id, max_seats=1)
        self.sr = 24000
        self.voice = str(cfg.get("tts.maya_voice") or "").strip() or None
        self._registered: dict[str, str] = {}     # reference audio path -> registered voice name

    def _clone_voice(self, ref: dict) -> str:
        audio = str(ref.get("audio") or "")
        if audio in self._registered:
            return self._registered[audio]
        name = f"dub_{len(self._registered)}"
        src = str(self.cfg.get("source_lang", "en") or "en").strip().lower()
        # register_voice(lang=...) is the language of the REFERENCE clip; Maya has no Turkish/Urdu, so a
        # reference in a language Maya does not speak falls back to "en" (cross-lingual cloning still works).
        kw = dict(ref_audio=audio, lang=src if src in MAYA_LANGS else "en")
        text = str(ref.get("text") or "").strip()
        if text:
            kw["ref_text"] = text
        self.tts.register_voice(name, **kw)
        self._registered[audio] = name
        return name

    def synth(self, text: str, out_path: Path, ref: dict | None = None) -> None:
        import numpy as np
        import soundfile as sf

        target = str(self.cfg.get("target_lang", "hi") or "hi").strip().lower()
        voice = self.voice or (self._clone_voice(ref) if ref and ref.get("audio") else self.DEFAULT_VOICE)
        wav = self.tts.generate(text, lang=target, voice=voice, normalize=True)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), arr, self.sr)


def _torch_no_grad():
    """torch.no_grad() when torch is importable, else a no-op context manager (keeps tests torch-free)."""
    try:
        import torch

        return torch.no_grad()
    except Exception:  # noqa: BLE001
        import contextlib

        return contextlib.nullcontext()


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
    if backend == "chatterbox":
        return ChatterboxBackend(cfg)
    if backend == "xtts":
        return XttsBackend(cfg)
    if backend == "mms":
        return MmsBackend(cfg)
    if backend == "maya":
        return MayaBackend(cfg)
    if backend == "edge":
        return EdgeBackend(cfg)
    raise ValueError(f"unknown tts backend: {backend}")


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _cached_duration(wav: Path, sidecar: Path, text: str) -> float | None:
    """Duration of a reusable cached wav, or None when the cache is missing, stale or corrupt.

    `sidecar` (line_XXXX.txt) holds the exact text the wav was synthesized from: when the dub text
    changed (re-translate / --force with a new translation) the old audio must not be reused.
    A legacy cache without a sidecar is trusted once and then tracked.
    """
    if not wav.exists() or wav.stat().st_size == 0:
        return None
    if sidecar.exists():
        try:
            if sidecar.read_text(encoding="utf-8") != text:
                return None
        except OSError:
            return None
    try:
        dur = audio_duration(wav)
    except Exception as exc:  # noqa: BLE001 - corrupt leftover (partial / zero-byte file)
        print(f"[tts] cached wav {wav.name} is unreadable ({exc}) - synthesizing it again")
        dur = 0.0
    if dur <= 0.0:
        _remove(wav)
        return None
    if not sidecar.exists():
        try:
            sidecar.write_text(text, encoding="utf-8")
        except OSError:
            pass
    return dur


def _synthesize(ln: dict, text: str, wav: Path, sidecar: Path, backend, refs: dict,
                spk_index: dict[str, int]) -> float:
    """Run the backend for one line; returns the audio duration (0.0 on failure, partial wav removed)."""
    try:
        if isinstance(backend, EdgeBackend):
            backend.synth(text, wav, None, spk_index.get(ln["speaker"], 0))
        else:
            backend.synth(text, wav, refs.get(ln["speaker"]))
    except Exception as exc:  # noqa: BLE001 - one bad line must not kill the run
        print(f"[tts] line {ln['id']} failed: {exc}")
        _remove(wav)                               # a partial file must never look like a cache hit
        return 0.0
    try:
        dur = audio_duration(wav) if wav.exists() and wav.stat().st_size > 0 else 0.0
    except Exception as exc:  # noqa: BLE001
        print(f"[tts] line {ln['id']} produced an unreadable wav ({exc})")
        dur = 0.0
    if dur <= 0.0:
        _remove(wav)
        return 0.0
    try:
        sidecar.write_text(text, encoding="utf-8")
    except OSError:
        pass
    return dur


def trim_silence(wav: Path, cfg=None) -> float | None:
    """Trim leading/trailing silence from a TTS line wav in place (keeps a short pad on both sides).

    TTS models often return clips with 0.1-0.5 s of silence at the start; placed at the line's
    `new_start` that silence makes the speech arrive late against the speaker's mouth. Cutting it
    (keeping `tts.silence_pad_head` / `tts.silence_pad_tail`) puts the first syllable on the line
    start. Returns the new duration when the wav was trimmed, else None (already tight / disabled).
    """
    if cfg is not None and not bool(cfg.get("tts.trim_silence", True)):
        return None
    thr_db = float(cfg.get("tts.silence_trim_db", -40.0)) if cfg is not None else -40.0
    pad_head = float(cfg.get("tts.silence_pad_head", 0.04)) if cfg is not None else 0.04
    pad_tail = float(cfg.get("tts.silence_pad_tail", 0.08)) if cfg is not None else 0.08
    try:
        sr = 16000
        x = decode_audio(wav, sr=sr)
    except Exception:  # noqa: BLE001 - never fail a line over a polish step
        return None
    if x.size == 0:
        return None
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-5:
        return None
    thr = peak * float(10.0 ** (thr_db / 20.0))
    idx = np.flatnonzero(np.abs(x) >= thr)
    if idx.size == 0:
        return None
    try:
        total = float(audio_duration(wav))
    except Exception:  # noqa: BLE001
        return None
    if total <= 0.0:
        return None
    first = float(idx[0]) / sr
    last = float(idx[-1] + 1) / sr
    start = max(0.0, first - pad_head)
    end = min(total, last + pad_tail)
    if start < 0.02 and (total - end) < 0.02:
        return None                                  # already tight (or trimmed before)
    if end - start < 0.15:
        return None                                  # never eat a whole line
    tmp = wav.with_name(wav.stem + "_trim.wav")
    try:
        af = f"atrim=start={start:.4f}:end={end:.4f},asetpts=PTS-STARTPTS"
        r = subprocess.run([bin_path("ffmpeg"), "-y", "-v", "error", "-i", str(wav), "-af", af,
                            "-c:a", "pcm_s16le", str(tmp)], capture_output=True, text=True)
        if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size <= 44:
            return None
        tmp.replace(wav)
        return float(audio_duration(wav))
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _voice_line(ln: dict, backend, refs: dict, spk_index: dict[str, int], wav_dir: Path, cfg=None) -> None:
    """Synthesize (or reuse) one line's dub audio in place: sets audio_path/audio_dur or a flag.

    Fail closed: only the dub-language `translation` is ever spoken - never `text` (the source
    language). That fallback is how an undubbed video once shipped with a cloned voice reading
    the original text.
    """
    text = str(ln.get("translation") or "").strip()
    if not text:
        ln["flags"].append("empty_text" if "translation" in ln else "missing_translation")
        return
    wav = wav_dir / f"line_{int(ln['id']):04d}.wav"
    sidecar = wav.with_suffix(".txt")
    dur = _cached_duration(wav, sidecar, text)
    if dur is None:
        dur = _synthesize(ln, text, wav, sidecar, backend, refs, spk_index)
    if dur > 0.0:
        # trim leading/trailing silence so the speech starts on the line start (no late onset)
        try:
            trimmed = trim_silence(wav, cfg)
            if trimmed is not None and trimmed > 0.0:
                dur = trimmed
        except Exception:  # noqa: BLE001 - trimming is polish, never a failure
            pass
        ln["audio_path"] = str(wav)
        ln["audio_dur"] = round(dur, 3)
    else:
        ln["flags"].append("tts_failed")


def run_tts(lines: list[dict], refs: dict, cfg, workdir: Path, out_path: str | Path) -> list[dict]:
    workdir = Path(workdir)
    wav_dir = workdir / "tts"
    wav_dir.mkdir(parents=True, exist_ok=True)
    target = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
    backend_name = str(cfg.get("tts.backend", "auto")).strip().lower()
    if target and backend_name == "voxcpm" and not clone_supported(target):
        print(f"[tts] '{target}' is not a VoxCPM2 clone language - using Edge draft voices for it")
        cfg = _cfg_with(cfg, "tts.backend", "edge")
    elif target and backend_name == "xtts" and not xtts_supported(target):
        print(f"[tts] '{target}' is not an XTTS-v2 language - using Edge draft voices for it")
        cfg = _cfg_with(cfg, "tts.backend", "edge")
    elif target and backend_name == "mms" and not mms_supported(target) and not cfg.get("tts.mms_model"):
        print(f"[tts] no MMS-TTS model for '{target}' - using Edge draft voices for it")
        cfg = _cfg_with(cfg, "tts.backend", "edge")
    elif target and backend_name == "maya" and not maya_supported(target):
        print(f"[tts] '{target}' is not a Maya 2 Native language - using Edge draft voices for it")
        cfg = _cfg_with(cfg, "tts.backend", "edge")
    if target and str(cfg.get("tts.backend", "auto")).strip().lower() == "edge" and not edge_voice_available(cfg, target):
        # fail closed: never voice e.g. Assamese with the Hindi fallback voices
        raise ValueError(
            f"no voice for '{target}' on this machine: Edge has no {target} draft voice. "
            f"Use a 12 GB+ NVIDIA GPU (tts.backend: maya, Apache-2.0 clone) or student mode "
            f"(models.license: any) with tts.backend: mms (local MMS draft voice)"
        )
    try:
        backend = make_backend(cfg)
    except Exception as exc:  # noqa: BLE001 - clone could not start on the chosen device
        backend = None
        clone = str(cfg.get("tts.backend", "auto")) in ("voxcpm", "chatterbox", "xtts")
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
            can_fallback = clone or str(cfg.get("tts.backend", "auto")) == "maya"   # maya is NVIDIA-only: no CPU retry
            if can_fallback and bool(cfg.get("tts.fallback_to_edge", True)):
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
        ln["flags"] = list(ln.get("flags") or [])      # own copy: never mutate the caller's flag list
        _voice_line(ln, backend, refs, spk_index, wav_dir, cfg)
        out_lines.append(ln)

    save_json(out_path, out_lines)
    return out_lines
