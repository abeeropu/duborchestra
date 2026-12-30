"""Config loading: YAML file deep-merged over built-in defaults, dot-path access."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "source_lang": "auto",   # ISO 639-1, or "auto" = let Whisper detect it
    "target_lang": "hi",
    "device": "auto",        # auto | cuda | xpu | mps | cpu  (auto = picked from the detected hardware)
    "workdir": "work",
    "models": {
        # "permissive" (default): MIT / Apache-2.0 weights only.
        # "any" (student mode): also open weights with non-commercial terms (XTTS-v2 CPML, MMS-TTS CC-BY-NC):
        #   adds an XTTS clone on small GPUs / CPU and an open MMS draft voice for Urdu / Bengali (local, no Edge cloud).
        # See docs/BLUEPRINT.md and `duborchestra models`.
        "license": "permissive",
    },
    "hardware": {
        "min_vram_asr_fp16_gb": 4.0,  # below this VRAM, GPU ASR uses int8_float16 instead of float16
        "min_vram_diarize_gb": 3.0,   # below this memory, diarization stays on CPU
        "min_vram_clone_gb": 7.5,     # below this memory, the clone does not fit on the GPU (see tts.cpu_clone)
        "min_ram_clone_gb": 12.0,     # system RAM needed to run the VoxCPM2 clone on the CPU (small-GPU fallback)
        "min_vram_gpu_gb": 3.0,       # below this, a GPU is not worth a 2.5 GB PyTorch download (auto-install)
        "llm_layers": 28,             # Hy-MT3-7B blocks (for partial GPU offload)
        "llm_layer_gb": 0.185,        # ~VRAM per block at Q4_K_M
        "llm_reserve_gb": 1.5,        # VRAM kept free for compute buffers / context
        "llm_kv_gb": 1.2,             # KV-cache cost when all blocks are on the GPU
        "llm_min_layers": 4,          # fewer layers than this is not worth offloading
    },
    "deps": {
        "auto_install": True,         # before a job: pip-install missing stage packages into this venv
        "auto_gpu_torch": True,       # also install the vendor PyTorch wheel when the GPU is worth it (>= min_vram_gpu_gb)
    },
    "update": {
        "mode": "auto",             # auto (guarded) | notify | off
        "channel": "stable",        # stable = latest release tag (falls back to branch) | main
        "interval_hours": 24,
        "remote": "origin",
    },
    "asr": {
        "backend": "faster-whisper",
        "model": "large-v3-turbo",
        "device": "auto",           # auto -> cuda on NVIDIA CUDA, else cpu (CTranslate2 has no other GPU backend)
        "compute_type": "auto",     # auto -> float16 on CUDA, int8 on CPU (int8_float16 on <4 GB VRAM)
        "vad_filter": True,
        "beam_size": 5,
    },
    "diarize": {
        "backend": "auto",          # auto -> nemotron (NVIDIA Nemotron 3 Diarization ONNX: best open diarizer for up to 8 speakers, token-free); "pyannote" -> community-1 (needs a free HF token, strongest above 8 speakers); "sherpa" -> token-free ONNX fallback
        "model": "pyannote/speaker-diarization-community-1",   # pyannote backend only
        "device": "auto",           # auto -> the PyTorch device (cuda/xpu/mps) when memory allows, else cpu
        "num_speakers": None,   # None = auto-detect; set 2/3 only if auto gets it wrong
        "hf_token": None,
        # token-free Nemotron 3 backend (diarize.backend: auto / nemotron):
        # ONNX export from onnx-community/Nemotron-3-Diarization-ONNX - no account, no token, downloaded once
        "nemotron_model_dir": None,               # None -> <duborchestra home>/models/nemotron3
        "nemotron_threshold": 0.5,                # per-frame speaker probability threshold
        "nemotron_threads": 4,                    # ONNX Runtime CPU threads
        # token-free sherpa-onnx backend (fallback, or diarize.backend: sherpa):
        # models come from k2-fsa/sherpa-onnx GitHub releases - no account, no token, downloaded once
        "sherpa_model_dir": None,                 # None -> <duborchestra home>/models/sherpa
        "sherpa_embedding": "nemo_en_titanet_small",   # or "3dspeaker_eres2net_zh_en"
        "sherpa_threshold": 0.5,                  # clustering distance threshold (lower -> more speakers)
        "sherpa_min_duration_on": 0.3,
        "sherpa_min_duration_off": 1.0,           # merge speech gaps shorter than this (sentence pauses)
        "sherpa_threads": 4,
        "sherpa_seg_model": None,                 # override: local pyannote-segmentation ONNX path
        "sherpa_embed_model": None,               # override: local speaker-embedding ONNX path
    },
    "segments": {
        "min_line_seconds": 0.5,
        "max_line_seconds": 14.0,
        "merge_gap": 0.25,
    },
    "translate": {
        "backend": "llama_cpp",
        "hf_repo": "tencent/Hy-MT3-7B-GGUF",
        "hf_file": "*Q4_K_M.gguf",
        "model_path": None,
        "base_url": "http://127.0.0.1:8080/v1",
        "n_ctx": 8192,
        "n_gpu_layers": "auto",   # auto -> -1 (all blocks on GPU) if they fit, else a partial count, else 0 (CPU)
        "temperature": 0.3,
        "top_p": 0.6,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "batch_size": 8,
        "chars_per_sec": 15.0,
        "budget_tolerance": 0.08,
        "glossary": {},
        "keep_latin": "proper nouns, brand names, English tech terms",
        "context_lines": 1,      # neighbouring source lines passed to the prompt as context (0 = off)
        "speaker_genders": {},   # optional, e.g. {"S0": "female", "S1": "male"}: correct grammatical gender per speaker
        "style": "natural",      # natural = draft + dubbing adaptation pass (sounds originally said in the dub language, not like a translation) | literal = draft only
        "brief": "",             # optional context for tone/vocabulary: show, hosts, audience, vibe ("tech podcast, two friends, casual Hinglish, funny")
        "speaker_style": {},     # optional per-speaker style notes, e.g. {"S0": "female host, warm, playful, uses 'yaar'", "S1": "male guest, polite, uses 'aap'"}
    },
    "tts": {
        "backend": "auto",       # auto -> the voice fleet by target language: voxcpm (clone) on GPU >= 7.5 GB | chatterbox on 5-7.5 GB | voxcpm CPU-RAM | maya (clone) for bn/as/gu/kn/ml/mr/or/pa/ta/te on 12 GB+ NVIDIA | xtts (student mode) | mms (student mode: ur + Indic draft) | edge draft | explicit: voxcpm | chatterbox | maya | xtts | mms | edge
        "device": "auto",        # auto -> the GPU for the clone, "cpu" -> force the clone to run in system RAM (slow)
        "cpu_clone": True,       # GPU below min_vram_clone_gb but RAM >= min_ram_clone_gb -> clone on the CPU instead of edge draft
        "fallback_to_edge": True,  # if the clone cannot start on the GPU or on the CPU, drop back to edge draft
        "model": "openbmb/VoxCPM2",
        "cfg_value": 2.0,
        "inference_timesteps": 10,
        "seed": 42,
        "ref_min_seconds": 8,
        "ref_max_seconds": 20,
        "clean_refs": True,      # cut the voice-reference clips from Demucs-isolated speech (cleaner clone) when available
        "denoise_refs": "auto",  # auto = DeepFilterNet3-denoise the clean reference clips when the package is installed | true (auto-install) | off
        "chatterbox_model": "ResembleAI/chatterbox",   # tts.backend: chatterbox (MIT, 0.5B, 23 languages incl. Hindi)
        "exaggeration": 0.5,     # chatterbox emotion/intensity control (0.25-2.0; higher = more expressive, faster)
        "cfg_weight": 0.5,       # chatterbox pacing guidance (lower = slower, more deliberate pacing)
        "xtts_model": "tts_models/multilingual/multi-dataset/xtts_v2",   # tts.backend: xtts (CPML, non-commercial; student mode)
        "mms_model": None,       # tts.backend: mms (CC-BY-NC; student mode); None -> facebook/mms-tts-* for the target language (ur, bn, hi, tr + as, gu, kn, ml, mr, or, pa, ta, te)
        "maya_model": "maya-research/maya2-native",   # tts.backend: maya (Apache-2.0; 2.5B, 24 kHz, 12 languages incl. hi + bn; Linux + NVIDIA, ~8-10 GB)
        "maya_voice": None,      # maya: None = clone each speaker from the reference clip; or a built-in voice name (e.g. "Ahana", "Abhay", "Nivedita")
        "trim_silence": True,    # trim leading/trailing silence from every TTS line (speech starts on the line start, not late)
        "silence_trim_db": -40.0,   # silence threshold relative to the clip peak (dB): below this = silence
        "silence_pad_head": 0.04,   # seconds of lead-in kept before the first syllable
        "silence_pad_tail": 0.08,   # seconds of tail kept after the last syllable
        "edge_voices": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],   # fallback when the target has no locale map
        "edge_voices_by_lang": {},   # optional per-language override, e.g. {"ur": ["ur-PK-UzmaNeural", "ur-PK-AsadNeural"]}
    },
    "shots": {"detect": True, "min_shot_seconds": 0.6, "threshold": 27.0},
    "timing": {
        "min_gap": 0.12,
        "max_audio_stretch": 0.10,      # speech pacing: TTS lines may be sped up to +10% (pitch preserved) before the picture moves
        "max_video_speed": 1.08,        # video retime band without lip-sync: at most +8% / -6% keeps a talking head natural
        "min_video_speed": 0.94,
        "lipsync_min_video_speed": 0.88,   # lipsync.enabled: the mouth is re-rendered, so the reel may stretch to ~40 s from 36 s
        "lipsync_max_video_speed": 1.12,
    },
    "render": {
        "fps": None,
        "crf": 18,
        "preset": "fast",
        "bed": "separated",        # separated = Demucs keeps only the music/SFX under the dub (auto-installed) | original = raw original track | none = dubbed voices only
        "bed_model": "auto",       # auto -> htdemucs_ft on a GPU (best quality), htdemucs on CPU (4x faster) | htdemucs | htdemucs_ft
        "bed_separator": "demucs", # demucs | roformer (Mel-Band RoFormer via audio-separator, vocals SDR ~12.9 vs ~8.4) | auto (roformer when installed)
        "roformer_model": "model_mel_band_roformer_ep_317_sdr_12.9755.ckpt",   # audio-separator model filename for bed_separator: roformer
        "bed_device": "auto",      # auto -> CUDA when torch sees a GPU, else CPU
        "bed_volume": 0.45,
        "duck_db": 6.0,            # music/SFX bed is ducked by this much (dB) while a dubbed line is speaking
        "loudnorm": True,          # two-pass EBU R128 loudness normalisation of the final dub mix (linear, no pumping)
        "loudness_lufs": -14.0,    # target integrated loudness (-14 social/reels, -16 podcast, -23 broadcast)
        "true_peak_db": -1.5,      # true-peak ceiling (dBTP)
        "audio_sr": 48000,
        "burn_subtitles": False,
    },
    "lipsync": {
        "enabled": False,          # opt-in: re-render the speaker's mouth to the dubbed audio (GPU >= 5 GB)
        "backend": "auto",         # auto | musetalk | latentsync | off  (auto = by VRAM: MuseTalk 6-16 GB, LatentSync 24 GB)
        "auto_setup": True,        # the one-line setup installs the built-in engine automatically when the GPU plan picks one
        "repo_dir": "",            # MuseTalk / LatentSync checkout (or its parent folder); "" = search cwd, project folder, home
        "python": "",              # interpreter for the engine venv ("" = the current python)
        "model": "auto",           # auto | v15 / v1 (MuseTalk) | 1.5 / 1.6 (LatentSync)
        "batch_size": 0,           # MuseTalk frames per batch: 0 = auto (4 below 8 GB VRAM, 8 above)
        "float16": True,           # MuseTalk --use_float16
        "parsing_mode": "jaw",     # MuseTalk 1.5 face blending: jaw | face
        "extra_margin": 10,        # MuseTalk 1.5 extra chin margin (px of the face crop)
        "steps": 20,               # LatentSync diffusion steps (20-50)
        "guidance_scale": 1.5,     # LatentSync guidance (1.0-3.0)
        "deepcache": True,         # LatentSync --enable_deepcache (fits 1.5 into 8 GB)
        # custom argv template; wins over `backend` when non-empty. Placeholders {video} {audio} {out}
        # {workdir} {plan}; {plan} = lipsync_plan.json (shots + lines with new_start/new_end/speaker)
        "command": [],
        "timeout": 7200,
    },
    "chunk": {
        "enabled": True,               # long videos are split into pieces, dubbed, then stitched back
        "min_seconds": 300,            # 5 min: no cut is placed earlier than this inside a piece
        "max_seconds": 360,            # 6 min: a cut is placed by here (at a pause); videos up to this run single pass
        "target_seconds": 330,         # preferred cut time inside the 5-6 min window (breaks ties between pauses)
        "hard_max_seconds": 480,       # 8 min: if the window has no sentence pause, look up to here for a real one
        "sentence_pause_seconds": 0.6, # a pause at least this long counts as a sentence boundary
        "min_tail_seconds": 45,        # a leftover shorter than this stays in the last piece (no stub piece)
        "silence_db": -35.0,           # pause threshold used to find clean cut points
        "silence_seconds": 0.35,       # minimum pause length to consider as a cut point
        "cut_crf": 14,                 # x264 quality of the intermediate piece cuts
        "speaker_bank": True,          # one voice per person across pieces (embedding match)
        "speaker_match_threshold": 0.70,  # cosine similarity needed to treat two clips as the same speaker
    },
    "subtitles": {
        "language": "none",      # none | english | target (dub language) | source (original language)
        "burn": True,            # True = burned into the video | False = delivered as dub.srt only (not burned in)
        "font": "Noto Sans",
        "font_size": 56,         # px at 1080p, auto-scaled to the video height
        "primary_color": "#FFFFFF",
        "outline_color": "#000000",
        "outline": 3.0,
        "shadow": 2.0,
        "bold": True,
        "position": "three_quarter",   # three_quarter (default: text bottom edge at 75% of frame height, clear of reel UI) | bottom | middle | top | fraction 0..1 from top
        "margin_v": 48,                # px at 1080p: distance from the bottom edge (position: bottom) or top edge (position: top)
    },
    "import": {
        "max_height": 0,         # YouTube import: 0 = highest resolution YouTube offers (no downscale); e.g. 1080 to cap
    },
    "ui": {
        "port": 7860,
        "share": False,
        "inbrowser": True,
        "tunnel": "auto",        # auto | off | cloudflared | share  (auto = browser locally, Colab proxy, cloudflared on Kaggle, hint on headless)
        "allowed_paths": [],     # extra folders Gradio may serve files from (the job workdir is always allowed)
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    def __init__(self, data: dict | None = None):
        self.data = _deep_merge(DEFAULTS, data or {})

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        if path is None:
            return cls()
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            return cls(yaml.safe_load(f) or {})

    def get(self, path: str, default=None):
        cur = self.data
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, path: str, value) -> None:
        parts = path.split(".")
        cur = self.data
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def resolve_paths(self, base: str | os.PathLike) -> None:
        """Make workdir absolute relative to `base` if it is relative."""
        wd = Path(self.get("workdir", "work"))
        if not wd.is_absolute():
            self.set("workdir", str(Path(base) / wd))
