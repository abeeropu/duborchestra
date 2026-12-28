"""Model registry: every model the orchestrator can run, with its license class.

`models.license: permissive` (default) only lets MIT / Apache-2.0 weights run.
`models.license: any` ("student mode") also allows open weights published under
non-commercial terms (CC-BY-NC, CPML, CC-BY-NC-SA) - XTTS-v2 (small-GPU / CPU voice clone),
MMS-TTS (open draft voice for Urdu / Bengali instead of the proprietary Edge cloud voice),
Tower+, NLLB, Wav2Lip/Sonic, ... Every entry carries its license and a one-line note,
so `duborchestra models` shows exactly which picks are non-commercial. The orchestrator code
stays MIT; which weights you download is your call (non-commercial weights are not licensed
for paid client work - that risk is yours, the tag is here so you can see it).
"""

from __future__ import annotations

LICENSE_CLASSES = ("permissive", "noncommercial")

# stage, id, license, license_class, languages, vram_gb, role, wired, notes
MODELS: list[dict] = [
    # ------------------------------------------------------------------ ASR
    dict(stage="asr", id="faster-whisper large-v3-turbo", license="MIT", license_class="permissive",
         languages="99 source languages", vram_gb=1.6, role="default",
         notes="word timestamps, fast; asr.model: large-v3 is a bit more accurate on low-resource languages, slower"),
    dict(stage="asr", id="faster-whisper large-v3", license="MIT", license_class="permissive",
         languages="99 source languages", vram_gb=3.1, role="option (asr.model)",
         notes="full non-distilled Whisper large-v3; try it if turbo mishears a language"),
    dict(stage="asr", id="Qwen3-ASR-1.7B", license="Apache-2.0", license_class="permissive",
         languages="52 languages incl. Turkish + Hindi", vram_gb=4.0, role="roadmap",
         notes="better Hindi WER than Whisper; no word-level forced aligner for tr/hi yet -> not wired"),
    # ------------------------------------------------------------------ diarization
    dict(stage="diarize", id="NVIDIA Nemotron 3 Diarization (ONNX)", license="OpenMDW-1.1", license_class="permissive",
         languages="language-agnostic", vram_gb=0.0, role="default",
         notes="token-free, CPU ONNX, up to 8 speakers, auto speaker count"),
    dict(stage="diarize", id="pyannote/speaker-diarization-community-1", license="MIT", license_class="permissive",
         languages="language-agnostic", vram_gb=2.0, role="fallback (needs a free HF token)",
         notes="strongest open diarizer above 8 speakers"),
    dict(stage="diarize", id="sherpa-onnx (segmentation-3.0 + TitaNet)", license="Apache-2.0", license_class="permissive",
         languages="language-agnostic", vram_gb=0.0, role="fallback (token-free)",
         notes="~3-6 DER points behind community-1, last resort"),
    # ------------------------------------------------------------------ translation
    dict(stage="translate", id="Hy-MT3-1.8B Q4_K_M", license="Apache-2.0", license_class="permissive",
         languages="102 languages", vram_gb=2.0, role="CPU / 6 GB tier",
         notes="beats commercial APIs at 1.8B; partial offload on 6 GB cards"),
    dict(stage="translate", id="Hy-MT3-7B Q4_K_M / Q8_0", license="Apache-2.0", license_class="permissive",
         languages="102 languages", vram_gb=7.0, role="default (8-16 GB)",
         notes="Q4_K_M ~5.2 GB file, Q8_0 ~10.6 GB; prompt has char budget + glossary + context + speaker gender"),
    dict(stage="translate", id="Hy-MT3-30B-A3B Q4_K_M", license="Apache-2.0", license_class="permissive",
         languages="102 languages", vram_gb=21.0, role="24 GB tier",
         notes="MoE, 3B active; best open translation quality"),
    dict(stage="translate", id="Tower+ 9B (Unbabel)", license="CC-BY-NC 4.0", license_class="noncommercial",
         languages="English-centric pairs, 30+ languages", vram_gb=6.0, role="candidate (not wired)",
         notes="strong on European pairs; benchmark against Hy-MT3-7B for tr->hi before using"),
    dict(stage="translate", id="NLLB-200 3.3B", license="CC-BY-NC 4.0", license_class="noncommercial",
         languages="200 languages", vram_gb=7.0, role="not wired",
         notes="broad coverage, older and clearly below Hy-MT3 on quality - kept for reference only"),
    # ------------------------------------------------------------------ TTS / voice clone
    dict(stage="tts", id="VoxCPM2 (2B)", license="Apache-2.0", license_class="permissive",
         languages="30 languages incl. Hindi, Turkish, Chinese", vram_gb=8.0, role="main vehicle (auto on >= 7.5 GB)",
         notes="48 kHz zero-shot clone, style/pace control; covers 30 of the 43 dub languages (no bn / Indic)"),
    dict(stage="tts", id="Chatterbox Multilingual (0.5B)", license="MIT", license_class="permissive",
         languages="23 languages incl. Hindi", vram_gb=4.0, role="5-7.5 GB GPUs",
         notes="zero-shot clone, exaggeration/cfg_weight knobs, PerTh watermark"),
    dict(stage="tts", id="Maya 2 Native (2.5B)", license="Apache-2.0", license_class="permissive",
         languages="as bn en gu hi kn ml mr or pa ta te (11 Indian + English)", vram_gb=10.0,
         role="fleet: auto clone for bn/as/gu/kn/ml/mr/or/pa/ta/te on 12 GB+ NVIDIA; tts.backend: maya for hi",
         notes="Oct 2026 open weights + inference code; 24 kHz, 20 built-in voices + zero-shot clone (ref clip + transcript, "
               "cross-lingual), streaming, no audio watermark; Linux + NVIDIA only (~7.7 GB steady / 9.2 GB peak); "
               "covers Bengali with cloning; no Urdu/Turkish; package maya3 (MayaResearch/maya2-native)"),
    dict(stage="tts", id="XTTS-v2 (Coqui, coqui-tts fork)", license="CPML (non-commercial)", license_class="noncommercial",
         languages="17 languages incl. Hindi, Turkish, Arabic", vram_gb=3.0, role="student mode: small-GPU / CPU clone",
         notes="zero-shot clone from ~6 s, 24 kHz, 1.9 GB; wired as tts.backend: xtts (auto in student mode on < 5 GB GPUs and CPU)"),
    dict(stage="tts", id="MMS-TTS (facebook/mms-tts-*)", license="CC-BY-NC 4.0", license_class="noncommercial",
         languages="~1100 languages; wired repos: ur, bn, hi, tr + as, gu, kn, ml, mr, or, pa, ta, te", vram_gb=0.0,
         role="student mode: local draft voice (ur + Indic)",
         notes="VITS, CPU, single voice, no cloning; replaces the proprietary Edge cloud voice so the job stays local; "
               "wired as tts.backend: mms (auto in student mode for ur, and for as/or/pa where Edge has no voice)"),
    dict(stage="tts", id="OpenAudio S1-mini (0.5B)", license="CC-BY-NC-SA 4.0", license_class="noncommercial",
         languages="13 languages (en zh ja de fr es ko ar ru nl it pl pt) - NO Hindi, NO Turkish", vram_gb=4.0,
         role="not usable for tr->hi (kept for reference)",
         notes="Fish Audio S1 distilled; natural with emotion markers + zero-shot clone, but Hindi/Turkish are not supported "
               "- checked on the HF card (Dec 2026), so it cannot dub this job"),
    dict(stage="tts", id="F5-TTS (Hindi finetune SPRINGLab/F5-Hindi-24KHz)", license="CC-BY-4.0 (hi finetune) / CC-BY-NC-4.0 (base weights) / MIT (code)",
         license_class="permissive", languages="zh/en base; Hindi finetune (hi); NO Urdu finetune", vram_gb=2.0,
         role="candidate (not wired): Hindi only",
         notes="fast flow-matching clone, 24 kHz small model; the Hindi finetune is CC-BY-4.0 (attribution) but there is "
               "no Urdu finetune - Urdu still has no open clone model"),
    dict(stage="tts", id="Edge-TTS draft voices", license="proprietary cloud service", license_class="permissive",
         languages="32 dub languages", vram_gb=0.0, role="draft fallback",
         notes="online Microsoft service (not open, needs internet); kept as the last-resort draft voice"),
    # ------------------------------------------------------------------ lip-sync
    dict(stage="lipsync", id="MuseTalk 1.5", license="MIT", license_class="permissive",
         languages="face crop 256 px", vram_gb=5.0, role="auto on 6-16 GB GPUs (lipsync.backend: auto|musetalk)",
         notes="real-time, single face; official min 4 GB, measured peak ~6.8-7.5 GB fp16 (6 GB cards: batch <= 4); "
               "weights OK for commercial use per the Commercial Use FAQ; cloned repo + sh download_weights.sh"),
    dict(stage="lipsync", id="LatentSync 1.5 / 1.6", license="Apache-2.0", license_class="permissive",
         languages="face crop 256 / 512 px", vram_gb=8.0,
         role="auto on 24 GB (1.6) / optional on 8-16 GB (1.5, deepcache)",
         notes="diffusion lip-sync; 1.5 min 8 GB with --enable_deepcache (10.7 GB raw), 1.6 is 512 px and needs ~18 GB; "
               "weights license: commercial terms not stated by the authors"),
    dict(stage="lipsync", id="InfiniteTalk (MeiGen)", license="Apache-2.0", license_class="permissive",
         languages="talking video", vram_gb=24.0, role="quality frontier via lipsync.command (not wired)",
         notes="sparse-frame video dubbing: lips + head motion + body + expressions, long videos; Wan-based, heavy"),
    dict(stage="lipsync", id="Wav2Lip / Sonic", license="research / non-commercial", license_class="noncommercial",
         languages="face crop", vram_gb=4.0, role="not wired",
         notes="older quality, restrictive terms - MuseTalk/LatentSync are better and permissive"),
    # ------------------------------------------------------------------ separation
    dict(stage="separation", id="Demucs htdemucs_ft", license="MIT", license_class="permissive",
         languages="music vs speech", vram_gb=2.6, role="default",
         notes="vocals SDR ~8.4; htdemucs on CPU"),
    dict(stage="separation", id="Mel-Band RoFormer (audio-separator)", license="MIT (package + model)", license_class="permissive",
         languages="music vs speech", vram_gb=3.0, role="option: render.bed_separator: roformer",
         notes="vocals SDR ~12.9 vs ~8.4 Demucs; cleaner bed and cleaner clone references"),
    # ------------------------------------------------------------------ denoise
    dict(stage="denoise", id="DeepFilterNet3", license="MIT", license_class="permissive",
         languages="speech enhancement", vram_gb=0.0, role="option: tts.denoise_refs: auto|true",
         notes="cleans voice-reference clips before cloning (noisy rooms / mic rumble); pip deepfilternet"),
    dict(stage="denoise", id="Resemble Enhance", license="MIT", license_class="permissive",
         languages="speech enhancement + super-resolution", vram_gb=2.0, role="candidate (not wired)",
         notes="denoise + bandwidth extension; heavier than DeepFilterNet3"),
]


def allow_noncommercial(cfg) -> bool:
    """True when `models.license` is "any" (student mode: non-commercial open weights allowed)."""
    mode = str(cfg.get("models.license", "permissive") or "permissive").strip().lower()
    return mode in ("any", "all", "noncommercial", "non-commercial", "student")


def license_mode(cfg) -> str:
    return "any" if allow_noncommercial(cfg) else "permissive"


def allowed(entry: dict, cfg) -> bool:
    """Is this registry entry allowed under the configured license policy?"""
    return entry.get("license_class") == "permissive" or allow_noncommercial(cfg)


def stage_models(stage: str, cfg=None) -> list[dict]:
    """Registry entries for one stage, filtered by the license policy when a config is given."""
    return [m for m in MODELS if m["stage"] == stage and (cfg is None or allowed(m, cfg))]


def noncommercial_models() -> list[dict]:
    return [m for m in MODELS if m.get("license_class") == "noncommercial"]


def table(cfg=None) -> list[str]:
    """Human-readable registry listing for `duborchestra models` / doctor."""
    lines = [f"model registry ({len(MODELS)} entries) - license policy: "
             + (f"{license_mode(cfg)}" if cfg is not None else "permissive (default)")]
    stage = None
    for m in MODELS:
        if m["stage"] != stage:
            stage = m["stage"]
            lines.append(f"[{stage}]")
        mark = "" if m["license_class"] == "permissive" else "  (!) non-commercial"
        lines.append(f"  - {m['id']}: {m['license']}{mark} | {m['role']} | {m['languages']} | {m['notes']}")
    return lines
