# DubOrchestra — Blueprint: an open-source, local, HeyGen-class dubbing orchestrator

Status: **v1, reviewed** (2026-12-29). Scope: turn DubOrchestra from "a working local dubber" into the
best open-source dubbing orchestrator for talking-head reels / podcasts (2–3 speakers), on consumer GPUs
(6 / 8 / 12 / 16 GB VRAM, CPU spill), with zero APIs. Target job: Turkish → Hindi, 2–3 host reel.

This document is the plan; the "What shipped in this pass" section at the bottom lists what is already
wired in code (and tested) versus what is roadmap.

---

## 1. How HeyGen dubbing actually works (research, Dec 2026)

HeyGen Video Translation / Dubbing is a 5-step pipeline:

1. **Transcribe** the source (single-language source only; auto or manual source language).
2. **Translate** sentence-by-sentence (Precision mode adds context- and gender-aware translation; brand
   glossary for terms; Proofread = human-edited SRT before the final render; **no translation prompt /
   tone / context field** in the API).
3. **Voice-clone the original speaker** and re-voice the translation (Base language keeps the original
   accent/identity; "Localized variant" aims for a native accent; optional Enterprise stock voice;
   `enable_speech_enhancement` boosts clarity).
4. **Lip-sync** with one engine in two modes — Speed (front-facing, simple shots, ~$0.84/min) and
   Precision (avatar inference, side profiles / camera cuts / multi-speaker, ~$1.74/min). Audio-only mode
   skips lip-sync. Lip-sync is controlled by the engine choice, not a toggle.
5. **Captions + export** (SRT/VTT, burned or clean), `enable_dynamic_duration` (±20 % segment duration
   stretch/compress to make speech sound natural), `disable_music_track` (optional remove background
   music; **sound effects are always removed**).

Known HeyGen weak spots (from its own docs + 2026 third-party benchmarks):

- **Multi-speaker is the #1 failure source**: wrong `speaker_num` → voices bleed across speakers; on
  two-person clips the lip-sync engine sometimes moves the wrong person's mouth or leaves the original
  mouth on ~37–40 % of talking intervals (Familiar Labs benchmark, 2026-12-03).
- **Background SFX are always dropped**; only music can be kept.
- **No tone/context prompt** — tone control only via manual Proofread edits.
- **Source must be a single language**; mixed-language audio fails or transcribes badly.
- Lip-sync quality depends on the source: front-facing, well-lit, ≥720p, few cuts.
- Output URLs expire in 7 days; Precision is slow and expensive; billed per source minute.

**What "beating HeyGen" therefore means for us** — not "have a lip-sync model", but:
(a) voice that sounds like the person and like a human (not "slightly off / fake"),
(b) background that is preserved *with* the original sound effects and music, never the original voice,
(c) timing that follows the voice **without** turning the reel into slow motion,
(d) speaker separation that is right for 2–3 hosts (diarization + per-speaker voice + per-speaker lip-sync),
(e) context/tone-aware translation with a glossary (we can prompt; HeyGen cannot),
(f) everything local, MIT/Apache-clean, on 6–16 GB cards, with fail-closed QA.

## 2. Post-mortem: why the last run was worse than the first

Last run (job with `c7eb971`): music bed restored, clone reference cleaned, QA clean — but the result
was perceived as much worse. Root cause is a design conflict, not a crash:

- The dub timeline grew 36.47 s → 42.95 s (+17.8 %) because the 12 Hindi lines overflowed their slots
  (TTS + audio atempo capped at +5 %, translation over budget).
- The solver did what it was asked (video bends to voice): the **whole reel was slowed to 0.849×** to
  fill 42.95 s. ffmpeg now renders that correctly, so the entire video plays in slow motion.
- A talking face slowed by 15 % moves its lips 15 % slower than the speech → **visible lip-sync error**
  everywhere, and the music bed (retimed with atempo) drags by the same 15 %. That is why it looks
  "worse than before" even though the bed and clone are technically better.
- The first run had natural-speed picture and voice, with the defect only at the tail (truncation).

**Lesson** (matches HeyGen's design): "dynamic duration" is **speech pacing** (±20 % on the speech),
not slow motion of the picture. Slow-mo is only acceptable when the mouth is re-rendered (lip-sync) or
on non-talking shots. So the timing order must be:

> translation length budget → TTS pace / pitch-preserving atempo → absorb in pauses → small video retime
> on non-talking shots → (if lip-sync enabled) larger video retime with re-rendered mouth → flag.

## 3. Design principles

1. **Voice is the ruler; the picture bends — but a talking face bends at most a little unless lips are
   re-rendered.** Hard bounds with visible flags, never silent slow-mo.
2. **Local-first, license-clean defaults**: MIT / Apache-2.0 models only (VoxCPM2, Hy-MT3, Whisper,
   Demucs, MuseTalk, DeepFilterNet3, Chatterbox MIT). No non-commercial weights by default (Wav2Lip,
   Sonic, Fish S2 Pro, XTTS-v2, F5 base are excluded from defaults).
3. **Fail closed** — a job never ships a video that only looks dubbed (no source-language speech, no
   untranslated text, no silent 0/N pass); QA block in the report and in the UI.
4. **One model in VRAM at a time** (sequential stages + `release_gpu_memory`), tiered by VRAM, with
   explicit CPU spill (llama.cpp partial offload, CPU clone, ONNX diarizer, CPU Demucs).
5. **Cache everything, keyed to its input** (stamps), so re-runs and long chunked jobs are cheap.
6. **Every quality claim is measurable** (QA metrics + a listening protocol), so "better" is provable.

## 4. Target architecture

```
 input video
   │
   ├─ 0 extract  (ffprobe meta)                                  [exists]
   ├─ 1 shots    (PySceneDetect; fallback single shot)           [exists]
   ├─ 1b faces   (face presence / boxes per shot, for lip-sync)  [roadmap]
   ├─ 2 asr      faster-whisper large-v3-turbo, word timestamps  [exists]
   ├─ 3 diarize  Nemotron 3 ONNX → pyannote community-1 → sherpa [exists]
   ├─ 4 segments sentence units, speaker-true, pause-aware       [exists]
   ├─ 5 translate Hy-MT3-7B/30B-A3B, glossary, length budget,
   │              shrink pass for over-budget lines              [upgraded]
   ├─ 6 stems    Demucs htdemucs_ft (vocals + music/SFX bed)     [exists]
   │              optional Mel-Band RoFormer for better SDR     [roadmap]
   ├─ 7 tts      VoxCPM2 (primary) | Chatterbox V3 (low VRAM) |
   │              Edge draft; clean refs from isolated vocals    [upgraded]
   ├─ 8 align    speech-rate first, bounded video retime         [upgraded]
   ├─ 9 render   per-shot retime, bed per-shot atempo, ducking,
   │              two-pass EBU R128 loudnorm + true peak         [upgraded]
   ├─ 10 lipsync built-in MuseTalk 1.5 / LatentSync 1.5-1.6
   │              (auto by VRAM) + custom command adapter       [wired, opt-in]
   └─ 11 QA      counts, duration drift, loudness, lip-sync,
                 round-trip WER (roadmap)                        [partly]
```

## 5. Model registry (defaults are MIT / Apache-2.0)

| Role | Default | License | VRAM (practical) | Why / notes |
|---|---|---|---|---|
| ASR | `faster-whisper` `large-v3-turbo` | MIT | ~1.6 GB int8 / ~3.1 GB fp16 | Only mature option covering **Turkish + Hindi** with word timestamps; ~55× real time. Qwen3-ASR-1.7B is better on Hindi but has no Turkish/Hindi forced aligner → optional QA pass (roadmap). |
| Diarization | Nemotron 3 ONNX → pyannote community-1 → sherpa | MIT / Apache | ONNX CPU or ~2 GB | Speaker count is the #1 quality factor (same as HeyGen's `speaker_num`). |
| Translation | `Hy-MT3-7B-GGUF` Q4_K_M (1.8B on ≤6 GB, 30B-A3B on 24 GB) | Apache-2.0 | 7 GB @ 8K Q4, 10.6 GB Q8 | Best open tr→hi: 102 languages, XX↔XX evals, glossary/context/style prompt templates. |
| TTS (primary) | `VoxCPM2` (2B) | Apache-2.0 | ~8 GB | Native Hindi, 48 kHz, controllable clone (style/pace instructions), active; already wired. |
| TTS (low VRAM) | `Chatterbox Multilingual V3` (0.5B) | MIT | ~2–4 GB | 23 languages incl. Hindi; emotion `exaggeration`; archived + PerTh watermark; no numeric rate knob. |
| TTS (draft) | `edge-tts` | — (free service) | CPU | Draft preview / fallback only. |
| Source separation | `htdemucs_ft` (GPU) / `htdemucs` (CPU) | MIT | 2.6–6 GB | 4 stems; bed = drums+bass+other; vocals stem = clean clone reference. Optional Mel-Band RoFormer (MIT, 228M, ~1.5–4 GB, vocal SDR ~11 vs ~8.4). |
| Lip-sync (opt-in) | MuseTalk 1.5 (6–16 GB) / LatentSync 1.5 (8–16 GB) / 1.6 (18 GB+) | MIT / Apache-2.0 | 4–18 GB | **Wired** (auto by VRAM). MuseTalk = real-time, 256 px crop, soft detail, ~6.8–7.5 GB measured fp16, weights commercial-OK per project FAQ. LatentSync = sharper 512 px (1.6), slow, 1.5 fits 8 GB with DeepCache; weights commercial terms not stated. Wav2Lip/Sonic excluded (non-commercial). |
| Loudness / mix | ffmpeg `loudnorm` two-pass (EBU R128) + ducking | — | CPU | Targets: −14 LUFS social, −16 podcast, −23 broadcast; true peak −1.5 dBTP. |
| Ref denoise | DeepFilterNet3 (optional) | MIT/Apache | CPU real-time | Cleaner clone reference; not needed when Demucs vocals is clean. |

Not chosen on purpose: Fish Audio S2/Drama (research / custom licenses), Higgs v2/v3 (≥24 GB, community
license), IndexTTS 2.5 (no Hindi), Qwen3-TTS (no Hindi), XTTS-v2 / F5 base (non-commercial weights),
Tower+ (no Turkish), NLLB/SeamlessM4T (older, NC), MOSS-TTSD / SoulX-Podcast (no Indic).

## 6. Hardware tiers (6 / 8 / 12 / 16 / 24 GB + CPU spill)

Rules: stages run sequentially and free VRAM between stages; llama.cpp can keep only some layers on
the GPU (partial offload); VoxCPM2 can run on CPU in system RAM when RAM ≥ 12 GB; Demucs and the ONNX
diarizer run on CPU; ONNX diarizer never needs VRAM.

| Tier | ASR | Translate | TTS (auto) | Lip-sync | Separation | Notes |
|---|---|---|---|---|---|---|
| **CPU only** | turbo int8 | Hy-MT3-1.8B Q4 or 7B partial | VoxCPM2 CPU if RAM ≥ 12 GB else Edge | off | htdemucs CPU | slow but complete; 16 GB RAM recommended |
| **6 GB** | turbo int8 | Hy-MT3-1.8B Q4 (or 7B partial offload) | Chatterbox V3 (fits) or VoxCPM2 on CPU RAM | MuseTalk 1.5 fp16, batch ≤ 4 | htdemucs | the "6 GB laptop" tier; close other GPU apps |
| **8 GB** | turbo fp16 | Hy-MT3-7B Q4_K_M (~7 GB @ 8K) | VoxCPM2 (~8 GB, close: close other apps) or Chatterbox | MuseTalk 1.5 fp16 (or LatentSync 1.5 + deepcache) | htdemucs_ft | sweet spot for the client job |
| **12 GB** | turbo fp16 | Hy-MT3-7B Q8_0 (~10.6 GB @ 8K) | VoxCPM2 comfortable | MuseTalk 1.5 (or LatentSync 1.5 + deepcache) | htdemucs_ft or Mel-Band RoFormer | |
| **16 GB** | turbo fp16 | Hy-MT3-7B Q8_0 | VoxCPM2 + headroom | MuseTalk 1.5 (LatentSync 1.6 needs 18 GB → use 1.5) | htdemucs_ft / RoFormer | Kaggle T4 / V100 16 GB class |
| **24 GB** | turbo fp16 | Hy-MT3-30B-A3B Q4_K_M (~21 GB) | VoxCPM2 | LatentSync 1.6 (512 px) or MuseTalk 1.5 | RoFormer | L4 / A10 / RTX 3090-4090 |

The profile reports `device / asr / diarize / translate layers / tts / lipsync`; `hardware.resolve()`
adds `tier`, `lipsync_engine` and the per-stage `plan`, logged as `tier=12g | ... | lipsync=musetalk`.

## 7. Timing policy v2 ("dynamic duration" without slow motion)

Order of levers (first that fits wins; later levers only for what is left):

1. **Translation length budget** (already in `translate.py`): `max_chars` per line from the slot; this
   pass adds a **shrink pass**: an over-budget dub line is re-asked once with "must be ≤ N characters";
   if still over → `over_budget` flag (the flag now fires at > `max_chars`, not > 1.35×).
2. **Speech pacing** (`align.py`): audio may be sped up by `timing.max_audio_stretch` (now **10 %**,
   `atempo` keeps pitch; HeyGen's own dynamic duration is ±20 %). Speech is never slowed down.
3. **Pauses**: overflow ripples into the gap before the next line (`min_gap` stays).
4. **Video retime**: each shot's rate = orig/new, bounded by policy:
   - no lip-sync: `[timing.min_video_speed=0.94, timing.max_video_speed=1.08]` — at most 6 % slow-mo,
     which stays below the lip-sync error threshold on a talking head;
   - lip-sync enabled (`lipsync.enabled: true`): `[timing.lipsync_min_video_speed=0.88, 1.12]` — the
     mouth is re-rendered, so the reel may stretch up to ~12 % (a 36 s reel → 40 s) without looking
     slow;
   - a shot outside the band is flagged `video_too_slow` / `video_too_fast` and the render QA warns
     explicitly ("slowed below 94 % — tighten translation or enable lip-sync") — never silent.
5. **Flag `needs_rewrite`** for lines that still overflow; the render QA counts them.

This keeps the promise "a 36 s reel can stretch to 40 s if needed" while making sure the common case
(the 18 % overflow of the client reel) is absorbed by shorter translation + faster speech, so the
picture stays at natural speed.

## 8. Audio chain ("smooth like butter")

- TTS at native rate (VoxCPM2 48 kHz); per-line atempo only when the solver asks (≤ 10 %).
- Mix bus: dub lines on the new timeline + bed (music/SFX, original voices removed) per-shot retimed.
- **Ducking**: the bed is attenuated by `render.duck_db` (6 dB) while a dub line is speaking, with
  ~30 ms attack / ~250 ms release — music sits under the voice and comes back in pauses.
- **Loudness**: two-pass EBU R128 via ffmpeg `loudnorm` (`render.loudnorm: true`,
  `render.loudness_lufs: -14.0`, `render.true_peak_db: -1.5`) with `linear=true` (no pumping), applied to
  the final dub mix; falls back to the raw mix if ffmpeg fails.
- Optional (roadmap): DeepFilterNet3 on clone references, Mel-Band RoFormer stems, per-line loudness
  match before the bus.

## 9. Lip-sync (the HeyGen differentiator, opt-in, built-in engines)

- `lipsync.enabled: false` by default (needs a GPU ≥ 5 GB and a cloned engine + weights download).
- `lipsync.backend: auto` (default) picks the engine from the detected VRAM
  (`hardware.lipsync_engine`: 6g/8g/12g/16g → `musetalk`, 24g → `latentsync`, CPU/Apple/2–4 GB → none)
  and the first checkout it finds (`lipsync.repo_dir` — the repo or its parent —, cwd, project folder,
  home; `musetalk/` vs `latentsync/` package folder tells the repos apart). Explicit `musetalk` /
  `latentsync` forces one; `off` disables; a non-empty `lipsync.command` always wins.
- **MuseTalk 1.5** (MIT, 256 px crop): argv built for the checkout —
  `python -m scripts.inference --inference_config <workdir>/lipsync/musetalk_inference.yaml
  --result_dir <workdir>/lipsync/musetalk_out --unet_model_path models/musetalkV15/unet.pth
  --unet_config models/musetalkV15/musetalk.json --batch_size {4 below 8 GB, else 8} --use_float16
  --ffmpeg_path <dir> [--version v15 --parsing_mode jaw --extra_margin 10]` with cwd = repo. The YAML is
  written per run (`task_0: video_path, audio_path, result_name: lipsync_raw.mp4`); the output is picked
  from `result_dir/<version>/` (MuseTalk exits 0 even when a task fails, so a missing file = not applied).
  v1.0 checkouts (no `--version`/`--parsing_mode` in `scripts/inference.py`) get the v1 argv instead;
  `lipsync.model: auto` prefers v15 weights, falls back to v1 when only `models/musetalk/` exists.
- **LatentSync 1.5 / 1.6** (Apache-2.0 code): argv
  `python -m scripts.inference --unet_config_path configs/unet/stage2.yaml|stage2_512.yaml
  --inference_ckpt_path checkpoints/latentsync_unet.pt --inference_steps 20 --guidance_scale 1.5
  --video_path {video} --audio_path {audio} --video_out_path <workdir>/lipsync/latentsync_raw.mp4
  --temp_dir <workdir>/lipsync/latentsync_temp [--enable_deepcache]` with cwd = repo. `auto` picks 1.6
  only at ≥ 18 GB VRAM and when `configs/unet/stage2_512.yaml` exists, else 1.5 (DeepCache on by default
  so 1.5 fits 8 GB). Missing config / checkpoint / whisper files are reported with the setup hint.
- **Dub audio is re-muxed:** the built-in engines write a raw video; DubOrchestra re-muxes it with the
  dub audio mix (`-c:v copy -c:a aac -q:a 2`, no `-shortest`) into `final_lipsync.mp4`, so the delivered
  video always carries the exact dub track even if the engine's own audio muxing dropped or trimmed it.
- Runs inside `run_render` after mux and before subtitle burn; any failure (repo not found, weights
  missing, non-zero exit, missing output, remux error) never fails the job — it keeps the non-lip-synced
  final and QA records `lipsync.applied=false`, `backend`, `reason` + a warning.
- `lipsync.command` (argv template with `{video} {audio} {out} {workdir} {plan}`) remains for other
  tools (InfiniteTalk, a custom wrapper); `{plan}` = `lipsync_plan.json` with shots (orig/new start/end,
  speed) + dub lines (id, speaker, new_start, new_end) for turn-aware cropping.
- Because lips are re-rendered, the solver unlocks a larger video stretch band (0.88–1.12) when
  lip-sync is on.
- License note: MuseTalk weights are MIT and the project's Commercial Use FAQ allows commercial use;
  LatentSync weights have no stated commercial terms → prefer MuseTalk for paid client work.
- Remaining gap: multi-face scenes (only the active speaker should be re-rendered) and per-shot face
  detection are roadmap — both engines today process the dominant face of the whole frame.

## 10. QA gates & "better than HeyGen" proof

Already in the render QA block: dubbed/silent lines, translate_failed, same_as_source, tts_failed,
bed used/requested, duration drift > 0.5 s, bed dropped. Added in this pass: slow-shot warnings,
lipsync applied, loudness measurement.

Roadmap (Phase 2/3): round-trip ASR WER on the dubbed audio vs the translation (Qwen3-ASR or Whisper),
speaker-similarity cosine between clone reference and TTS output, loudness LUFS/true-peak in the QA
block, lip-sync SyncNet score. Proof protocol for the client: same reel, 5-point listener preference
(naturalness, similarity, background, timing) + objective metrics above.

## 11. Roadmap

| Phase | Content | Status |
|---|---|---|
| P0 | Bed fix (`no_vocals` KeyError), `-t` retime fix, clean refs, speaker-true transcript | shipped (`c7eb971`) |
| P1 | Timing policy v2, shrink pass, ducking + R128 loudness, hardware tiers, Chatterbox backend, lip-sync adapter, QA warnings | **this pass** |
| P2 | MuseTalk/LatentSync turn-aware integration with face detection; Mel-Band RoFormer stems; DeepFilterNet3 refs; round-trip ASR QA + take selection | roadmap |
| P3 | VoxCPM2 pace/style instructions per line, speaker-bank quality scoring, multi-take selection, LUFS/lip-sync metrics in QA | roadmap |

## 12. Blueprint review (validation pass)

Checked before wiring:

- **Feasibility on 6–16 GB**: every tier's models fit *one at a time* (stage sequencing + VRAM release
  already in `pipeline.py`); 6 GB uses Chatterbox (2–4 GB) or CPU VoxCPM2; 8 GB runs VoxCPM2 at the
  edge (documented: close other GPU apps) or Chatterbox; lip-sync only where VRAM allows.
- **Kaggle budget** (T4/P100 16 GB): whisper-turbo ~1.6–3 GB, Hy-MT3-7B Q4 ~7 GB, VoxCPM2 ~8 GB,
  Demucs ~2.6–6 GB, MuseTalk ~4–7 GB — all fit sequentially; model downloads ~15 GB total (Demucs 0.3,
  Whisper 1.5, Hy-MT3 5.2, VoxCPM2 5.0, MuseTalk 4) — fits the ~20 GB working budget, keep lip-sync off
  by default to stay fast.
- **Licenses**: defaults MIT/Apache-2.0 only (VoxCPM2 Apache, Chatterbox MIT, Hy-MT3 Apache, Whisper MIT,
  Demucs MIT, MuseTalk MIT, LatentSync Apache, DeepFilterNet3 MIT/Apache). Non-commercial weights are
  not defaults (Wav2Lip, Sonic, Fish S2, XTTS, F5 base). Chatterbox outputs carry a PerTh watermark.
- **Failure modes**: no lip-sync tool → keep video + QA warning; loudnorm failure → raw mix; Demucs
  failure → voices only; clone failure → CPU retry → Edge draft; TTS 0/N → job stops (fail-closed).
- **Regression risk**: existing 430 tests were checked; only 6 asserted the old defaults and were updated
  to the new intent: 3 per-shot bed-retiming tests (they assert absolute bed RMS, so they run with
  `render.loudnorm: false`; EBU R128 re-gains the whole mix) and 3 hardware-profile tests (6 GB NVIDIA
  and 6 GB Apple now pick `chatterbox` on the GPU; the CPU-RAM VoxCPM2 path is asserted on a 4 GB card,
  where Chatterbox does not fit). `max_audio_stretch` 0.05 → 0.10, `min/max_video_speed` 0.90/1.12 →
  0.94/1.08, `over_budget` threshold 1.35× → `max_chars`; 39 new tests cover every new behaviour
  (469 total, all green, plus `compileall` and `smoke_render.py`).
- **Gap found & fixed in review**: (1) the solver's rate band only flags, so the QA must *warn* when a
  shot is slowed beyond the band — added to `run_render`; (2) `over_budget` at 1.35× let 18 % overflows
  pass unflagged — tightened; (3) loudnorm on the dub mix must run after ducking and before writing the
  wav, not on the muxed mp4 — ordered in `build_audio`.

## 13. What shipped in this pass (code map)

- `duborchestra/config.py`: `timing.max_audio_stretch: 0.10`, `timing.min_video_speed: 0.94`,
  `timing.max_video_speed: 1.08`, `timing.lipsync_min_video_speed: 0.88`,
  `timing.lipsync_max_video_speed: 1.12`, `render.duck_db: 6.0`, `render.loudnorm: true`,
  `render.loudness_lufs: -14.0`, `render.true_peak_db: -1.5`, `lipsync.enabled: false`,
  `lipsync.backend: auto`, `lipsync.repo_dir: ""`, `lipsync.python: ""`, `lipsync.model: auto`,
  `lipsync.batch_size: 0`, `lipsync.float16: true`, `lipsync.parsing_mode: jaw`, `lipsync.extra_margin: 10`,
  `lipsync.steps: 20`, `lipsync.guidance_scale: 1.5`, `lipsync.deepcache: true`, `lipsync.command: []`,
  `lipsync.timeout: 7200`, `tts.chatterbox_model`, `tts.exaggeration`, `tts.cfg_weight`.
- `duborchestra/stages/align.py`: lip-sync-aware speed band, summary `slow_shots`/`fast_shots`.
- `duborchestra/stages/translate.py`: shrink pass for over-budget dub lines, tighter `over_budget`.
- `duborchestra/stages/render.py`: bed ducking, two-pass R128 loudnorm, QA warnings (slow shots,
  needs_rewrite, loudness, lip-sync), lip-sync hook.
- `duborchestra/stages/lipsync.py`: built-in MuseTalk 1.5 / LatentSync 1.5-1.6 engine adapter (engine
  choice by VRAM, argv + inference yaml, raw-video re-mux with the dub audio) + custom `lipsync.command`
  template + `{plan}` hand-off.
- `duborchestra/stages/tts.py`: `ChatterboxBackend` (low-VRAM tier) + `make_backend` dispatch.
- `duborchestra/hardware.py`: `tier_for()` + `TIER_PLANS` + `stage_plan()`, `tier` + per-stage `plan`
  in the `resolve()` profile, `describe` shows `tier=`, 6 GB cards auto-select Chatterbox on the GPU
  (CPU-RAM VoxCPM2 only below 5 GB VRAM, Edge when RAM is short or the language has no clone).
- `duborchestra/deps.py`: `chatterbox` specs for the chatterbox TTS backend.
- `tests/`: `test_blueprint_tiers.py` (12 tests) + `test_blueprint_audio.py` (23 tests) + 4 new solver /
  translate tests in `test_core.py`; 6 existing tests updated to the new defaults (see §12). Full suite:
  **469 tests OK** (2 skipped), `python -m compileall duborchestra` clean, `tests/smoke_render.py` OK.
  README + `config.example.yaml` updated; `config.example.yaml` matches `DEFAULTS` key-for-key.

**Known limits of this pass (deliberate, for the next pass):** lip-sync is an adapter only (no bundled
model); Mel-Band RoFormer, DeepFilterNet3 denoise, Maya 2 Native and Hy-MT3-30B tier tests are roadmap;
translation still has no tone/context prompt (same as HeyGen); Chatterbox output carries the PerTh
watermark; the shrink pass costs one extra LLM call per over-budget line.

## 14. Blueprint v2 — "student mode" (`models.license: any`)

**Why.** The v1 rule "MIT / Apache-2.0 only" is the right default for a product, but it hides a lot of
strong open weights whose only restriction is "non-commercial" (XTTS-v2, MMS-TTS, Tower+, NLLB, F5-TTS,
OpenAudio S1-mini, Wav2Lip/Sonic). Students and hobbyists do not need to leave that quality on the table.
So the policy is now a **switch**, not a hard wall:

```yaml
models:
  license: permissive   # default: MIT / Apache-2.0 / OpenMDW-1.1 only (unchanged behaviour)
  # license: any        # student mode: also open non-commercial weights
```

`duborchestra models` prints the whole registry (27 entries, grouped by stage, each with license,
license class, role, languages, VRAM and notes; non-commercial rows are marked `(!) non-commercial`).
With `permissive` nothing changes at all; with `any` the auto hardware plan gains the student-mode
backends below (and still prefers a permissive backend when it is at least as good — VoxCPM2 on ≥ 7.5 GB,
Chatterbox on 5–7.5 GB, the CPU-RAM VoxCPM2 clone on 4 GB + 16 GB RAM).

**Honest caveat (said once, clearly):** XTTS-v2 weights are under the Coqui Public Model License
(non-commercial, model *and* outputs), MMS-TTS is CC-BY-NC 4.0. Using them for unpaid learning,
research, demos and personal projects is what this mode is for. For **paid client work** (e.g. the
Turkish → Hindi podcast job) turn student mode off (`license: permissive`) or use it only as an internal
draft, and deliver with the permissive chain. The registry records the class so you can check per model.

### 14.1 What got wired

| Area | Change | Default (permissive) | Student mode (`any`) |
|---|---|---|---|
| **Registry** | `duborchestra/registry.py` + `duborchestra models` CLI | lists permissive entries; NC rows hidden from `stage_models` | all 27 entries visible, NC marked |
| **Clone on small GPU / CPU** | `XttsBackend` (`tts.backend: xtts`, coqui-tts fork, CPML, 17 langs incl. hi/tr/ar, 24 kHz, ~1.9 GB) | not selected | auto after the permissive chain: GPU ≥ 3 GB VRAM or CPU with RAM ≥ 6 GB, for `XTTS_LANGS` (`zh` → `zh-cn`) |
| **Open draft voice for Urdu / Bengali** | `MmsBackend` (`tts.backend: mms`, VITS, CC-BY-NC, CPU, no cloning) | not selected | auto for `ur`, `bn` (also `hi`, `tr` via `tts.mms_model`), fully local — replaces the proprietary Edge cloud voice |
| **Reference denoise** | `utils/denoise.py` DeepFilterNet3 (MIT, CPU), `tts.denoise_refs: auto \| true \| off` | `auto` = runs when `deepfilternet` is installed | same; `true` auto-installs it (`df` in `deps`) |
| **Music bed / clone refs separator** | `_roformer_stems` in `stages/render.py`, Mel-Band RoFormer via `audio-separator` (vocals SDR ~12.9 vs ~8.4 Demucs), `render.bed_separator: demucs \| roformer \| auto` | Demucs | `roformer` or `auto` (uses it when installed, falls back to Demucs on any failure) |
| **Translation quality** | `translate.context_lines: 1` (neighbouring source lines, meaning-only) + `translate.speaker_genders: {S0: female}` (grammatical gender per speaker) in the prompt; single-line retry also gets context | on (context 1 line) | same |
| **Lip-sync hand-off** | `{plan}` placeholder → `lipsync_plan.json` written next to the output: shots (orig/new start/end, speed) + lines (id, speaker, new_start, new_end) | same | same |

Notes on the auto chain in student mode (`hardware.resolve`): permissive choices first (VoxCPM2 GPU
≥ 7.5 GB → Chatterbox 5–7.5 GB → VoxCPM2 CPU-RAM when RAM ≥ 12 GB) → **XTTS-v2** (GPU ≥ 3 GB, or CPU
with RAM ≥ 6 GB, language in `XTTS_LANGS`) → **MMS-TTS** (ur/bn, CPU) → Edge draft. Explicit
`tts.backend` always wins; an `xtts` target outside its 17 languages, or `mms` without a repo, falls back
to Edge with a log line. Clean reference clips are now also cut for `chatterbox` and `xtts` (they clone
from references too); `edge`/`mms` skip the separator entirely. `profile["license"]` and
`describe()` report `licenses=any (student mode: non-commercial weights allowed)`.

### 14.2 Candidates (registry only — not wired yet)

> Updated in §15: **Maya 2 Native is now wired** (`tts.backend: maya`); OpenAudio S1-mini turned out
> to have no Hindi/Turkish (cannot dub tr→hi); F5-TTS has a CC-BY-4.0 Hindi finetune but no Urdu.

- **Maya 2 Native (2.5B, Apache-2.0)** — 12 languages (11 Indian + English), 20 voices + zero-shot
  clone, 24 kHz — **wired in §15** as `tts.backend: maya` (permissive).
- **OpenAudio S1-mini (0.5B, CC-BY-NC-SA)** — 13 languages, **no Hindi/Turkish** → not usable here.
- **F5-TTS** — Hindi finetune `SPRINGLab/F5-Hindi-24KHz` is CC-BY-4.0; no Urdu finetune → candidate
  only (Hindi).
- **Tower+ 9B / NLLB-200** — translation candidates (Hy-MT3-7B already stronger on tr→hi).
- **InfiniteTalk (Apache-2.0, heavy)** — lip-sync quality frontier; plugs in through `lipsync.command`
  + `{plan}` today without code changes.
- **Resemble Enhance (MIT)** — heavier denoise/super-resolution alternative to DeepFilterNet3.
- **Qwen3-ASR-1.7B (Apache-2.0)** — better Hindi WER than Whisper, blocked on word-level timestamps.

### 14.3 Validation

- New `tests/test_student_mode.py` — 40 tests: registry completeness/policy/table; student-mode hardware
  plan (permissive unchanged; 4 GB GPU + 8 RAM → `xtts/cuda`; CPU PC → `xtts/cpu`; 12 GB → voxcpm;
  6 GB → chatterbox; 4 GB + 16 RAM → voxcpm CPU-RAM; ur/bn → `mms/cpu`; ja → xtts; explicit backends
  honoured; plan/describe text); XTTS backend with fake torch/TTS (`tr`, `speaker_wav`, `.to("cuda")`,
  `zh → zh-cn`, no ref → no `speaker_wav`, CUDA fallback); MMS backend with fake transformers/soundfile
  (`facebook/mms-tts-urd-script_arabic`, 16 kHz, shape, override, unknown language raises); `run_tts`
  guards (xtts bn → edge, mms xx → edge, mms ur stays mms); dependency specs; translation prompt context
  and speaker gender (neighbour context, `context_lines: 0`); DeepFilterNet3 denoise + caching + failure
  fallback + `_clean_voice_source` behaviour per backend; RoFormer separation (cache, model filename,
  vocals-only → mix − vocals, failure → Demucs, `auto` skips when missing, default never calls it);
  lip-sync `{plan}` placeholder/file + end-to-end `run_render` with real ffmpeg and a fake tool
  (plan lines/shots match the timeline, QA `lipsync.applied`).
- Full suite: **511 tests OK** (2 skipped, optional-model tests), `compileall` clean, `cli models` OK,
  `config.example.yaml` matches `DEFAULTS` key-for-key.
- Bugs caught during validation: `denoise.available()` failed on faked modules without `__spec__`
  (now checks `sys.modules` first); the test helper shared one mutable `Config` across `resolve()` calls
  (each call writes resolved values back into `cfg`).

### 14.4 Known limits of this pass

- Maya 2 Native, OpenAudio S1-mini, F5-TTS, Tower+, InfiniteTalk, Resemble Enhance, Qwen3-ASR are
  registry entries/candidates only.
- XTTS-v2 needs `COQUI_TOS_AGREED=1` / the Coqui TOS consent on first run and is slower than realtime on
  CPU; it is a *student-mode* clone, not a permissive replacement for VoxCPM2.
- MMS draft voices are single-voice (no cloning) and robotic compared to Edge; they exist to keep the job
  100% local and license-open.
- RoFormer/DeepFilterNet3 are not installed in the test env — their code paths are covered with fakes,
  not a real-model run yet; first real run downloads weights (~1 GB RoFormer, ~2 MB DFN3) once.
- `speaker_genders` is manual (`{S0: female}`); automatic gender detection from the reference audio is
  not wired yet.

## 15. Blueprint v2.1 — "is the non-permissive list worth it?" (Maya 2 Native wired)

**Question (from the user):** if the non-commercial models can make us equal to HeyGen, use them; if
the permissive ones already match them, say so. **Checked on the model cards (Dec 29, 2026):**

| Candidate | License | Verdict for a Turkish → Hindi / Urdu / Bengali dubbing job |
|---|---|---|
| **OpenAudio S1-mini (0.5B)** | CC-BY-NC-SA | **Cannot dub Hindi or Turkish.** Its 13 languages are en zh ja de fr es ko ar ru nl it pl pt (HF card, Dec 2026) — no `hi`, no `tr`. Earlier registry note ("incl. Hindi") was wrong; fixed. Not wired. |
| **F5-TTS** | Hindi finetune `SPRINGLab/F5-Hindi-24KHz` is **CC-BY-4.0** (attribution); base zh/en weights CC-BY-NC-4.0; code MIT | Hindi finetune is permissive-class, small (24 kHz, dim 768 / depth 18), but **no Urdu finetune exists** in the official SHARED.md list. Quality vs VoxCPM2 2B unproven → candidate only, registry class corrected to `permissive` (Hindi). |
| **Tower+ 9B / NLLB-200** | CC-BY-NC | English-centric / older; Hy-MT3-7B (Apache-2.0) already beats them on tr→hi. No gain. |
| **Wav2Lip / Sonic** | research / NC | Older and worse than MuseTalk 1.5 (MIT) / LatentSync (Apache-2.0). No gain. |
| **XTTS-v2 / MMS-TTS** | CPML / CC-BY-NC | Already wired in student mode (§14) for small GPUs / CPU and the local Urdu-Bengali draft voice. Kept there. |
| **Maya 2 Native (2.5B)** | **Apache-2.0** (weights + inference code) | **The one that actually helps — and it is permissive.** 24 kHz, 12 languages (`as bn en gu hi kn ml mr or pa ta te`), 20 built-in voices **and** zero-shot cloning (reference clip + transcript, cross-lingual), no audio watermark, streaming. Covers **Hindi and Bengali with cloning** (Maya is the only clone-capable model for Bengali). No Urdu / Turkish. Linux + NVIDIA only, ~7.7 GB steady / 9.2 GB peak → 12 GB+ card (fits Kaggle T4 16 GB). |

**Conclusion:** the non-commercial tools do **not** close the HeyGen gap. The remaining gap is not a
licence question: it is (1) actually running a lip-sync engine — MuseTalk 1.5 (MIT), LatentSync
(Apache-2.0) or InfiniteTalk (Apache-2.0), all permissive, through `lipsync.command` + `{plan}` — and
(2) translation tone. For voice quality the strongest permissive option is Maya 2 Native, so it is
wired now instead of more NC weights. Student mode (`models.license: any`) stays as the opt-in for
small GPUs (XTTS) and the local Urdu draft voice (MMS).

### 15.1 What got wired

- `duborchestra/languages.py`: `MAYA_LANGS` + `maya_supported(code)` (12 codes, includes `bn`).
- `duborchestra/stages/tts.py`: `MayaBackend` (`tts.backend: maya`): `Maya3TTS.from_pretrained(
  "maya-research/maya2-native", max_seats=1)`; `tts.maya_voice: null` registers each speaker once
  from its clean reference clip (`register_voice(name, ref_audio=..., ref_text=..., lang=...)`,
  `lang` = `source_lang` when Maya speaks it, else `"en"` for cross-lingual cloning) and calls
  `generate(text, lang=target, voice=..., normalize=True)`; set `tts.maya_voice: "Ahana"` (or any of
  the 20 built-in voices) to skip cloning. 24 kHz float32 wav written via soundfile.
  `run_tts` guards: `maya` on a non-Maya target → Edge draft with a log line; Maya failing to start
  (no NVIDIA / OOM) → Edge draft when `tts.fallback_to_edge` (no CPU retry — Maya has no CPU path).
  Clean reference clips are also cut for `maya` (it clones from references).
- `duborchestra/hardware.py`: explicit `tts.backend: maya` → device follows `device`/`tts.device`;
  the **auto** chain is unchanged (VoxCPM2 stays default on ≥ 7.5 GB; Maya is an explicit A/B option,
  not a silent replacement). `TIER_PLANS` 12g/16g/24g mention `maya2-native` as the option.
- `duborchestra/deps.py`: `tts.backend: maya` → `maya3[server] @ git+https://github.com/MayaResearch/maya2-native`
  (+ soundfile, edge-tts).
- `duborchestra/registry.py`: Maya entry updated (wired, Apache-2.0, 10 GB, 12 languages, clone,
  no watermark, Linux+NVIDIA); OpenAudio S1-mini corrected (no Hindi/Turkish → cannot dub tr→hi);
  F5-TTS corrected (Hindi finetune CC-BY-4.0, no Urdu finetune → permissive class, candidate only).
- `config.py` / `config.example.yaml`: `tts.maya_model: "maya-research/maya2-native"`,
  `tts.maya_voice: null`.

### 15.2 How to use it (A/B on Kaggle T4 16 GB)

```yaml
tts:
  backend: maya        # instead of voxcpm / auto
  maya_voice: null     # clone the hosts from their reference clips; or "Ahana" / "Abhay" / "Nivedita"
```

Run the same job once with `tts.backend: voxcpm` and once with `maya` and compare — the rest of the
pipeline (translation, timing, bed, loudness, lip-sync) is identical, so the voice is the only
variable. For Bengali (`target_lang: bn`) `tts.backend: maya` gives a cloned Bengali voice instead
of the Edge draft.

### 15.3 Validation

- New `tests/test_maya_backend.py` — 15 tests: registry entry permissive + wired + no Urdu; corrected
  OpenAudio/F5 notes; language coverage (12 true, tr/ur/sw/fr/zh false); explicit `maya` → `cuda`,
  auto unchanged, stage plan mentions maya2-native on big cards; `MayaBackend` with fake `maya3` +
  soundfile (built-in voice, clone per speaker registered once, `lang` fallback `tr→en` and `hi→hi`,
  default voice without ref, `normalize=True`, 24 kHz float32); `make_backend` dispatch; `run_tts`
  guards (tr → edge, start failure → edge); deps git spec; clean refs for Bengali.
- Full suite: **526 tests OK** (2 skipped), `compileall` clean, `config.example.yaml` == `DEFAULTS`.

### 15.4 Known limits

- Maya needs Linux + NVIDIA (Kaggle/Colab GPU: fine; Windows laptop: not supported) and 12 GB+ VRAM;
  the `maya3` package is installed from GitHub (first install is slow).
- Maya's cloning is approximate ("similarity and accent vary" per the card) — the 20 built-in Hindi
  voices may be more consistent for a two-host podcast than cloning a Turkish voice into Hindi.
- Not run against the real model in this pass (no GPU here); wiring is covered by fakes. The A/B above
  is the real test.
- No open clone model covers Urdu yet (F5-TTS has no Urdu finetune); Urdu stays draft voice (Edge, or
  local MMS in student mode).

## 16. Blueprint v2.2 — the language fleet (43 dub languages, one auto router)

**Why.** One model cannot cover everything well. Instead of a single TTS, the orchestrator now runs a
**fleet**: a main vehicle for the broad set, plus specialist models that add the languages it lacks,
and `tts.backend: auto` routes per target language and machine.

| Model | License | Languages | Role in the fleet | Auto picks it when |
|---|---|---|---|---|
| **VoxCPM2** 2B | Apache-2.0 | 30 (tr, hi, zh, ar, …) | **main vehicle** | GPU ≥ 7.5 GB and target in its 30 |
| **Maya 2 Native** 2.5B | Apache-2.0 | 12 Indian + English | **Indic specialist** — adds `as bn gu kn ml mr or pa ta te`; native `hi` | 12 GB+ NVIDIA (`cuda` + `nvidia` + ≥ 10 GB) and target is one of its 12 (after VoxCPM2/Chatterbox/CPU-RAM steps, so Hindi stays VoxCPM2) |
| **Chatterbox** 0.5B | MIT | 23 incl. hi | low-VRAM clone | 5–7.5 GB GPU, target in VoxCPM2 set |
| **XTTS-v2** | CPML (student mode) | 17 — adds `cs hu` | small-GPU / CPU clone | `models.license: any` and GPU ≥ 3 GB or CPU RAM ≥ 6 GB |
| **MMS-TTS** | CC-BY-NC (student mode) | ur + all 10 Indic + hi, tr | local draft voice | `models.license: any`; Urdu, or `as/or/pa` when Maya does not fit |
| **Edge-TTS** | proprietary cloud (draft) | 40 of 43 (no `as or pa`) | last-resort draft | everything else |

**43 dub languages** = 30 VoxCPM2 + 10 Maya Indic + 2 XTTS (`cs`, `hu`) + Urdu. **42 have a clone path**
on some machine; **Urdu is the only draft-only target** (no open clone model covers it yet).
`as`, `or`, `pa` have **no Edge voices** (checked live against `edge_tts.list_voices()`): they need Maya
(12 GB+ NVIDIA) or MMS (student mode). If neither is available the TTS stage **fails closed** with a
message naming both options — it never voices them with the Hindi fallback voices.

### 16.1 What changed

- `duborchestra/languages.py`: `EXTRA_DUB_LANGS` (13: as bn cs gu hu kn ml mr or pa ta te ur),
  `DUB_LANGS = VOXCPM2 ∪ EXTRA` (43), `DRAFT_ONLY_LANGS = {ur}`, `EDGE_VOICES` + 8 live-checked
  locales (cs, gu, hu, kn, ml, mr, ta, te; `[female, male]`), `MMS_TTS_REPOS` extended to 13
  (repos verified on HF: `mms-tts-asm/ory/pan/guj/kan/mal/mar/tam/tel`), `clone_capable(code)`
  (VoxCPM2 ∪ Maya ∪ XTTS), `dub_coverage(code)` (which models voice a language, clone first),
  `dub_label` uses `clone_capable` (only Urdu shows "(draft voice, no clone)"), `summary()` counts.
- `duborchestra/hardware.py`: auto chain gains the Maya step (after the permissive VoxCPM2/Chatterbox/
  CPU-RAM steps, before XTTS/MMS): `device == "cuda" and vendor == "nvidia" and mem >= 10.0 and
  maya_supported(target)` → `maya` on the GPU. AMD ROCm / Apple MPS / Intel XPU never get Maya.
- `duborchestra/stages/tts.py`: `edge_voice_available(cfg, target)`; `run_tts` raises a clear
  `ValueError` when the resolved backend is Edge and the target has no Edge voice (nor a
  `tts.edge_voices_by_lang` override). `MmsBackend` docstring updated (ur + Indic).
- `duborchestra/cli.py`: `duborchestra langs` prints the fleet: every dub language with the models
  that cover it (`hi - Hindi: voxcpm (clone), maya (clone), xtts (clone, student mode), mms (draft,
  student mode), edge (draft)`).
- `duborchestra/registry.py`: VoxCPM2 role "main vehicle", Maya role "fleet: auto clone for bn/as/gu/
  kn/ml/mr/or/pa/ta/te on 12 GB+ NVIDIA; tts.backend: maya for hi", MMS role "student mode: local
  draft voice (ur + Indic)".
- `config.py` / `config.example.yaml`: `tts.backend` comment describes the fleet (keys unchanged).

### 16.2 Routing examples (`tts.backend: auto`)

| Target | 24 GB NVIDIA | 16 GB T4 | 8 GB NVIDIA | 6 GB NVIDIA | CPU PC (16 GB RAM) |
|---|---|---|---|---|---|
| `hi` | voxcpm | voxcpm | voxcpm | chatterbox | voxcpm (CPU-RAM) / edge |
| `tr`, `zh` | voxcpm | voxcpm | voxcpm | chatterbox | voxcpm (CPU-RAM) / edge |
| `bn` | **maya** | **maya** | edge (draft) | edge (draft) | edge (draft) |
| `as`, `or`, `pa` | **maya** | **maya** | fail-closed message | fail-closed message | fail-closed message |
| `gu`, `kn`, `ml`, `mr`, `ta`, `te` | **maya** | **maya** | edge (draft) | edge (draft) | edge (draft) |
| `ur` | edge (draft) | edge (draft) | edge (draft) | edge (draft) | edge (draft) |

Student mode (`models.license: any`) adds on top: `cs`/`hu` → XTTS clone (GPU ≥ 3 GB / CPU RAM ≥ 6 GB);
`ur` and `as/or/pa` → local MMS draft where Maya does not fit; `hi`/`tr` etc. on small GPUs → XTTS before
Edge. A language not in the 43 (e.g. `xx`) now fails closed instead of borrowing Hindi voices.

### 16.3 Validation

- `tests/test_languages_subtitles.py`: 61 → **72 tests** (43-language fleet, labels, coverage map,
  Edge-voice coverage + the 3 missing, MMS repos, summary, hardware routing for bn/Indic/AMD/cs/hu/as,
  fail-closed for `as` without a voice, Maya/MMS/XTTS guards, client pairs es/de/it/fr/pt/pl/no → hi/en).
- `tests/test_student_mode.py`: 40 → **41 tests** (MMS guard now uses French for the Edge fallback;
  unknown target fails closed).
- Full suite: **538 tests OK** (2 skipped), `compileall` clean, `smoke_render` OK,
  `config.example.yaml` == `DEFAULTS`.

### 16.5 Client-pair check (es / de / it / fr / pt / pl / no → hi / en)

A Spanish, German, Italian, French, Portuguese, Polish or Norwegian client targeting Hindi (Indian
audience) or English (international audience) is covered end to end on every tier:

| Step | Coverage |
|---|---|
| ASR (Whisper large-v3-turbo, 99 langs) | all seven source codes (`es de it fr pt pl no`, plus `nn`) are in `WHISPER_LANGS`; `source_lang: auto` detects, or set it explicitly |
| Translation (Hy-MT3, 102 langs, checked on the official README) | `es de it fr pt pl hi en` listed since Hy-MT2; Norwegian listed as `nb`/`nn` — the prompt carries the full name (`lang_name("no") == "Norwegian"`), so Whisper's `no` code never reaches the model as a code |
| Voice (`hi`, `en`) | both in VoxCPM2's 30 (main vehicle): T4 16 GB → `voxcpm/cuda`, 6 GB → `chatterbox/cuda`, CPU PC with `tts.device: cpu` and ≥ 12 GB RAM → `voxcpm/cpu`; Maya/XTTS/Edge as fallbacks; `hi` also has MMS (student) |
| Diarization | language-agnostic (Nemotron / pyannote / sherpa) |

Caveats: translation quality per pair is not equal — the Hy-MT3 team itself warns that the 102
languages do not all have the same domain data, so for Norwegian → Hindi do a quick read of the
translated lines before the final render (`translate.glossary` for brand names; `translate.speaker_genders`
for grammatical gender). Subtitles: set `subtitles.language` to `target` or `english` as needed.
Locked by `test_client_pairs_*` in `tests/test_languages_subtitles.py`.

### 16.4 Known limits

- Maya needs Linux + NVIDIA with ≥ ~10 GB VRAM; on 8 GB and smaller cards Bengali and the other
  Maya-only languages still fall back to Edge (or MMS in student mode). Urdu has no clone model.
- Chatterbox's own 23-language list is not used for routing: it is only chosen for VoxCPM2's 30
  languages on 5–7.5 GB cards (Chatterbox's set is almost entirely inside VoxCPM2's).
- `tts.edge_voices_by_lang` can add Edge voices for `as/or/pa` manually if Microsoft ships them later;
  the fail-closed check honours that override.
- Edge voice names were checked live (Dec 2026); Microsoft can retire voices — `duborchestra langs`
  and the fail-closed error make a missing voice visible immediately.

### 16.6 Subtitle burn placement (3/4 line default)

Burned-in subtitles now sit on the **3/4 line** instead of the bottom edge: the text block's bottom
edge is at 75% of the frame height (1080x1920 reel → 480 px from the bottom, y = 1440; 1920x1080 →
270 px from the bottom, y = 810). On vertical reels the bottom 15–25% is covered by the TikTok /
Reels / Shorts caption + button UI, so bottom-anchored text was hidden or looked detached.

- `subtitles.position`: `three_quarter` (default; aliases `3/4`, `lower`, `reel`), `bottom` (classic
  bottom-centre using `margin_v`), `middle` (ASS alignment 5), `top` (alignment 8, `margin_v` from
  the top), or a fraction of the frame height from the top (`0.72`, `"72%"`). Unknown values fall
  back to `three_quarter`.
- `duborchestra/utils/ass.py`: new `subtitle_placement()` maps the position to ASS
  (alignment, MarginV); `write_ass()` takes an `alignment` argument. The 3/4 margin is a share of
  the real frame height (not the short-side scale), so landscape and vertical frames both land on
  the 3/4 line; font/outline sizes still scale by the short side as before.
- `render.py` passes the placement into `write_ass`; the UI has a **Subtitle position** dropdown
  (default "3/4 height (reels)") wired through `job_config.yaml` → `subtitles.position`.
- Locked by `TestSubtitlePlacement`, `TestRenderSubtitleModes.test_burn_*` and
  `TestUiSubtitleOptions.test_job_stream_maps_subtitle_position` in `tests/test_languages_subtitles.py`.
- `tests/test_languages_subtitles.py`: 72 → **83 tests**; full suite **549 tests OK** (2 skipped),
  `compileall` clean, `smoke_render` OK, `config.example.yaml` == `DEFAULTS`. Real libass burn on a
  1080x1920 frame measured with ffmpeg: `three_quarter` text rows 1393–1429 (≈73–74% of height) vs
  `bottom` 1825–1861, `middle` 941–977, `top` 57–93.

## 17. Sync fix pass — "late talk" after a real reel dub

User feedback on a real Turkish->Hindi reel: "no face and talk sync, late talk comes". Two code
causes were found and fixed (lip-sync re-rendering itself is still the opt-in `lipsync.command`
adapter - no engine is bundled):

### 17.1 Late lines: uniform shot retime vs. ripple-shifted line starts (`align.py`)

`solve_timeline` placed every line at `orig_start + delta` (delta = cumulative overflow push) but
retimed each shot with ONE uniform speed `orig_dur / new_dur`. Inside a shot the two disagree:
the picture maps orig time `t` to `shot_new_start + (t - orig_start) / speed`, so a line after an
overflow started late by `push * (1 - frac_through_shot)`. Measured on a 2-line 4 s shot with a
1.5 s overflow: line 1 audio started at 3.302 s while its mouth appeared at 2.651 s -> **0.65 s
late**; worse with a long Hindi line in a short Turkish slot.

Fix: the retime map is pinned at every line start (`anchors: orig_t -> new_t`) and each shot is
emitted as consecutive segments (merged when the speed is equal, slivers < 80 ms suppressed).
Example above -> segments `[0, 2] @ 0.606` and `[2, 4] @ 1.0`; line 1 now starts at 3.302 s and
its mouth appears at 3.302 s (0.000 s error). `retime_video`, the per-shot bed retime and the
lip-sync plan already consume a generic shot list, so they follow the segments unchanged.

### 17.2 Late onset inside a line: TTS leading silence (`tts.py`)

TTS clips often carry 0.1-0.5 s of leading silence; placed at `new_start` the speech arrived late
even when the timing was exact. New `trim_silence(wav, cfg)` trims leading/trailing silence in
place (ffmpeg `atrim`, threshold `tts.silence_trim_db: -40` dB relative to the clip peak, keeps
`silence_pad_head: 0.04` / `silence_pad_tail: 0.08`), idempotent on cached wavs, and
`_voice_line` records the trimmed duration so the solver budgets the real speech length.
`tts.trim_silence: false` restores the raw clips.

### 17.3 Validation

- `tests/test_core.py`: 38 -> **44 tests** (piecewise ripple tests rewritten; new
  `test_every_line_starts_when_its_mouth_appears_in_the_retimed_video`,
  `test_no_sliver_segments_are_created`, `TestTtsSilenceTrim` x4). `test_blueprint_audio` and
  `test_render_bed` updated to look at the slowed segment instead of `shots[0]`.
- Full suite **555 tests OK** (2 skipped), `compileall` clean, `smoke_render` OK,
  `config.example.yaml` == `DEFAULTS`.
- Not fixed by this pass: face/mouth re-rendering itself — see §18 (MuseTalk 1.5 / LatentSync 1.5-1.6
  are now wired as built-in engines; until an engine is cloned, slowed picture segments still move the
  lips slower than the speech). On the user's laptop (MX250 2 GB, CPU torch, 12.7 GB RAM) auto TTS
  resolves to `edge` draft voices; a cloned voice locally needs `tts.device: cpu` (VoxCPM2 in RAM) or
  student-mode XTTS.

## 18. Lip-sync engines for real GPU tiers (6 / 8 / 12 / 16 / 24 GB)

User direction: stop optimising for the 2 GB laptop card; target real GPUs (cloud T4 / L4 / A10 and
6–16 GB desktop cards). Both open-source engines that fit permissive licensing are now wired as
built-in backends instead of a hand-written `lipsync.command`:

- **`hardware.lipsync_engine(vram, vendor)`**: `musetalk` on the 6g / 8g / 12g / 16g tiers,
  `latentsync` on 24g (LatentSync 1.6, 512 px, needs ~18 GB), `""` on CPU / Apple Silicon / ≤ 4 GB
  cards. Added to `hardware.resolve()` as `lipsync_engine` and to `describe()` (`lipsync=…`), and
  `TIER_PLANS[...]["lipsync"]` now lists MuseTalk for 6g too (fp16, batch ≤ 4; official min 4 GB).
- **`lipsync.choose_engine(cfg, info)`**: `command` (non-empty template) → `off` → explicit
  `musetalk`/`latentsync` (must have a repo) → `auto` (VRAM preference order, then the first checkout
  found). Every "nothing can run" case returns an actionable reason (needs a CUDA GPU ≥ 4.5 GB;
  engine repo not found → clone URL + download script; installed engine does not fit the VRAM).
- **`lipsync.engine_invocation(...)`**: builds the exact argv + env + cwd for the checkout and writes
  the per-run inference YAML (MuseTalk) / output path (LatentSync). MuseTalk version from
  `models/musetalkV15/unet.pth` vs `models/musetalk/pytorch_model.bin` (v15 preferred), old 1.0
  checkouts detected from the CLI flags in `scripts/inference.py`; LatentSync 1.5 vs 1.6 from
  `configs/unet/stage2*.yaml` + VRAM (`--enable_deepcache` default on). Missing weights/config/whisper
  files are reported before running.
- **Raw video → dub audio remux**: both engines write their own video (`--video_out_path` for
  LatentSync, `result_dir/<version>/lipsync_raw.mp4` for MuseTalk); `run_lipsync` re-muxes it with the
  dub audio mix (`ffmpeg -c:v copy -c:a aac -q:a 2`, no `-shortest`) into `final_lipsync.mp4`.
  MuseTalk exits 0 even when a task throws (it prints `Error occurred during processing`), so the
  output file check + error-line extraction is what decides `applied`.
- **UI / CLI / doctor**: UI checkbox **Lip-sync (re-render the mouth)** → `job_config.yaml`
  `lipsync.enabled`; `duborchestra run --lipsync`; `duborchestra doctor` prints the chosen engine +
  repo path or the reason none is available.
- **License notes recorded in the registry**: MuseTalk 1.5 weights MIT, commercial use allowed per the
  project's Commercial Use FAQ; LatentSync code Apache-2.0 but weight commercial terms are not stated.
- **Validation**: new `tests/test_lipsync_engines.py` (19 tests) — engine choice per VRAM tier
  (6/8/12/16 → musetalk, 24 → latentsync, 2 GB/CPU/Apple → none), fallback when only one repo is
  installed, explicit backend/command precedence, MuseTalk 1.5 argv + YAML + 6 GB batch 4 + float16
  off + batch override + v1.0 checkout + missing weights; LatentSync 1.5/1.6 argv + deepcache + steps
  + guidance + missing config/weights/whisper; end-to-end runs with fake `scripts/inference.py`
  checkouts writing real mp4s (raw silent video + dub wav → output has audio, duration matches, cwd =
  repo, engine argv recorded), engine exit 0 without output, non-zero exit, custom command wins.
  Updated: `test_blueprint_tiers.py` (6 GB lip-sync plan + `lipsync_engine`/`describe`), the two
  `test_blueprint_audio.py` no-engine tests, `test_languages_subtitles.py` (UI `--lipsync` toggle).
- **Not covered here**: no real GPU run of MuseTalk/LatentSync in this pass (the engines and weights
  are not installed on the dev laptop); the argv matches the upstream `scripts/inference.py` argument
  parsers checked on GitHub (MuseTalk main: `--version v15|v1`, `--parsing_mode`, `--extra_margin`,
  `result_name`; LatentSync main: `stage2_512.yaml`, `--enable_deepcache`, `--video_out_path`).
  First real run on a 6–24 GB card may still surface a checkout-specific quirk (e.g. a 1.0-era MuseTalk
  without `scripts/__init__.py`) — it fails soft and the QA reason carries the engine's last error line.


## 19. Dubbing-grade translation + one-command lip-sync install

User feedback after the sync-fix pass: "much improved, salute — though the lip sync didn't work, and
can the translation feel like a real dub (meaning, feel) instead of Google Translate?"

### 19.1 Translation: draft + dubbing adaptation pass (`translate.style: natural`, default)

The old prompt asked a translation-specialised model for one faithful line per segment — accurate, but
literal ("MT feel"). A dub needs the meaning, feeling, humour and rhythm of the source in the words a
native speaker would actually use. `stages/translate.py` now runs two passes for the dub:

1. **Draft** (`build_prompt`): faithful, slot-aware, written for speech. New rules: translate the
   *meaning, feeling and intent — never word for word*; idioms/proverbs/culture-specific phrases →
   closest natural target equivalent (no explanations, nothing added or dropped); everyday spoken
   language of podcasts/reels (common loanwords allowed), not textbook/literary register unless the
   speaker is formal. Plus `translate.brief` (show, hosts, audience, vibe) and `translate.speaker_style`
   (per-speaker register/slang notes), on top of `glossary`, `keep_latin`, `speaker_genders`,
   `context_lines`.
2. **Adaptation** (`build_adapt_prompt` / `_adapt_into`): a native target-language dubbing scriptwriter
   rewrites every draft; each item carries `source` (original line) + `draft` + context, so the model
   can check fidelity while it removes translation-ese. Keeps the exact meaning (no added/dropped
   facts), fits `max_chars`, numbers as words. Per batch: JSON array → single-line JSON retry → plain
   single-line prompt (`build_adapt_line_prompt`); if all fail the draft is kept (it is still a valid
   translation — never a job failure). Over-budget adapted lines get one shrink pass; `over_budget` /
   `same_as_source` flags are recomputed on the final text (`_flag_line`).

`translate.style: literal` restores the single-pass behaviour. English subtitles keep their own plain
pass (not adapted). UI: **Translation style** dropdown + **Story / tone brief** box → `job_config.yaml`
(`translate.style`, `translate.brief`). `config.example.yaml` keys match `DEFAULTS` (tested).

Honest limits: a 7B local model cannot match a human dubbing adaptor; the adaptation pass reliably
removes stiff/literal phrasing and localises idioms, but humour and wordplay may still need a human
pass on the SRT. `translate.brief` / `speaker_style` / `glossary` are the highest-leverage inputs the
user controls.

### 19.2 Lip-sync install: `duborchestra lipsync-setup` (`duborchestra/lipsync_setup.py`)

Why the toggle "didn't work": the built-in engines only orchestrate a MuseTalk / LatentSync checkout —
without one on the machine `auto` returns `no lip-sync engine installed - …` and the job keeps the plain
video (QA warning shows the reason). MuseTalk also cannot be pip-installed into DubOrchestra's own
environment (it pins torch 2.0.1+cu118, numpy 1.23.5, tensorflow 2.12, gradio 5.24, mmcv 2.0.1).

`duborchestra lipsync-setup [--dir PATH] [--check] [--no-save]` automates the official MuseTalk install
in an isolated venv, resumably:

- clone `https://github.com/TMElyralab/MuseTalk` (`--depth 1`) into `<engines>/MuseTalk`
  (`$DUBORCHESTRA_ENGINES_DIR` → `lipsync.repo_dir` → `<DUBORCHESTRA_HOME>/engines`)
- venv `<repo>/.venv` via `uv venv --python 3.10 --seed` (uv auto-installed if missing; fallback: local
  `python3.10 -m venv`)
- into that venv only: `torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118`
  (`--extra-index-url` download.pytorch.org/whl/cu118), the inference packages (diffusers 0.30.2, accelerate 0.28.0,
  numpy 1.23.5, opencv-python-headless 4.9, soundfile, transformers 4.39.2, huggingface_hub 0.30.2,
  librosa 0.11, einops, omegaconf, ffmpeg-python, imageio[ffmpeg], requests, face-alignment 1.4.1,
  openmim, gdown — the training/UI extras tensorflow, tensorboard, gradio, moviepy are skipped), then
  `mim install` mmengine / mmcv 2.0.1 / mmdet 3.1.0 / mmpose 1.1.0 (the pose stack MuseTalk's
  `preprocessing.py` imports)
- weights: HF `TMElyralab/MuseTalk` (V1.5 unet + json, V1.0), `stabilityai/sd-vae-ft-mse`,
  `openai/whisper-tiny`, `yzd-v/DWPose`, `ByteDance/LatentSync` syncnet; pytorch.org resnet18; Google
  Drive `79999_iter.pth` via gdown (`HF_ENDPOINT` respected; existing files skipped)
- verify `import torch, diffusers, transformers, mmpose, mmdet, mmcv, face_detection`, write marker
  `<venv>/.duborchestra_musetalk_ok`, save `lipsync.repo_dir` + `lipsync.python` into `config.yaml`
  (other keys kept; a broken file is replaced cleanly)
- `--check` verifies an existing install without downloading; `--dir /kaggle/temp/engines` keeps the
  ~12 GB off Kaggle's 20 GB working quota (logged free-space warning); `stages/lipsync.repo_roots`
  also searches `<home>/engines` and `<home>/../engines`; the "repo not found" hint now names
  `duborchestra lipsync-setup` first.
- **Automatic install from the one-liner** (`lipsync.auto_setup: true` default, env
  `DUBORCHESTRA_AUTO_LIPSYNC=0` off / `=1` force): `bootstrap.main` calls
  `lipsync_setup.auto_setup(cfg, kind, config_path, log)` for `ui` and `run` (not for doctor / langs /
  lipsync-setup) after provisioning and the import self-heal, before the CLI starts. It skips when a
  custom `lipsync.command` is set, `backend` is off or `latentsync`, or `hardware.lipsync_engine(vram,
  vendor)` is empty (no CUDA GPU / Apple); when the engine is already ready (`installed_ok`: checkout +
  weights + venv python + marker) it only completes a missing `lipsync.repo_dir` / `lipsync.python` in
  `config.yaml`. Otherwise it runs `setup_musetalk` into `/kaggle/temp/engines` (Kaggle),
  `/content/engines` (Colab) or `<home>/engines`, saves the config, and logs how to tick the switch. A
  failed or crashing install is logged (`install failed at step '<name>' … continuing without it`) and
  never stops the launch. Guard env `DUBORCHESTRA_LIPSYNC_AUTO_DONE` prevents a second attempt in the
  same process tree. The Kaggle/Colab runner notebooks are back to one cell (the old separate lip-sync
  cell is gone; `--lipsync` documented in the headless lines).

### 19.3 Validation

- `tests/test_translation_dubbing.py` (13): two-pass default, literal skip, prompt content anchors
  (meaning/feeling/idioms/everyday speech), brief + speaker_style in both passes, adapt prompt carries
  source+draft+gender+glossary+context+budget, adapt failure keeps draft (batch → single JSON → plain
  line prompt), plain single-line fallback, over-budget adaptation → one shrink pass and flag update,
  English pass not adapted, same-as-source flagged once, identity backend, config parity.
- `tests/test_lipsync_setup.py` (27): fresh install command sequence (clone, uv venv py3.10, torch,
  requirements without tensorflow, mim stack via the venv's mim, gdown, import verify, marker), HF URLs
  + HF_ENDPOINT, resume skips everything, git missing / clone / pip / mim / gdown / verify failures
  reported at the right step, no uv + no python3.10 hint, python3.10 fallback, `--check` states,
  `save_config` merge/repair, `engines_root` precedence, `find_repo` finds `<home>/engines/MuseTalk`,
  CLI paths, parser flags; auto-setup: config/env switches (env wins), skips without CUDA GPU / custom
  command / `backend: off` / latentsync, install saves repo_dir + python into config.yaml, Kaggle
  `/kaggle/temp/engines` and Colab `/content/engines` targets, ready engine reused and config completed
  only when needed, failure and crash reported without raising and without saving, real installer run
  through `auto_setup`, `bootstrap.main` triggers it for `ui`/`run` only, passes `kind` + `--config`,
  and survives a crash.
- Updated: `test_languages_subtitles.py` (single-pass tests pinned to `style: literal`; +1 UI mapping
  test), `test_lipsync_engines.py` unaffected. Full suite 617 OK (2 skips).
- Not verified here: no CUDA GPU on the dev laptop, so neither `lipsync-setup` nor the engine run was
  executed for real; every external command is faked in tests and failures are reported per step.

## 20. Colab: ASR died on `libcublas.so.12` (preload pip CUDA libs + CPU retry)

Colab T4 headless run (2026-12-30, job_20261230_152244) reached `[3/9] run asr` and crashed with
`RuntimeError: Library libcublas.so.12 is not found or cannot be loaded` inside faster-whisper's
`transcribe()` (CTranslate2 dlopen()s `libcublas.so.12` / `libcudnn.so.9` by bare soname).

- **Root cause:** on a pip-torch machine (Colab: Python 3.13, torch cu12x, CUDA runtime split into
  `nvidia-*` wheels under `site-packages/nvidia/<pkg>/lib`) those libs are only loaded into the process
  when `torch` is imported. A job process never imports torch, so nothing had `libcublas.so.12` loaded
  and it is not on `LD_LIBRARY_PATH` (Kaggle worked because the image exposes CUDA libs system-wide).
- **`deps._cuda_lib_dirs()`** now discovers every `site-packages/nvidia/*/lib` (ordered
  `cuda_runtime`, `cublas`, `cudnn`, then the rest) instead of only `cuda_runtime` + `cublas`;
  **`deps._CUDA_LIBS`** = `libcudart.so.12`, `libcublasLt.so.12`, `libcublas.so.12`, `libcudnn.so.9`,
  `libcudnn.so.8` (libcublasLt first: libcublas links it); **`deps.preload_cuda_libs()`** loads them
  `RTLD_GLOBAL` in two passes (a lib whose dependency loaded in pass 1 loads in pass 2), never raises.
  Same helper `llama.cpp` already used (hardware probe + `LlamaCppTranslator`).
- **`stages/asr.py`**: `_choice(cfg)` -> (device, compute_type, name); `_load_model(cfg)` returns
  `(model, device_used)` and calls `deps.preload_cuda_libs()` before `WhisperModel(...)` when
  `asr.device == cuda`; `_transcribe(...)` is a separate function that consumes the segment generator
  (errors surface there, not at the `transcribe()` call); `run_asr` catches a run-time failure of a CUDA
  model, logs `[asr] cuda transcription failed (<err>); retrying on cpu/int8`, rebuilds the model on
  CPU and transcribes again (a CPU failure is raised as before). A CPU transcript is still a correct dub.
- `tests/test_asr_cuda.py` (9): preload called on cuda / not on cpu, CUDA runtime failure -> cpu/int8
  retry keeps the transcript + artifact, CUDA model-creation failure -> cpu fallback, CPU failure not
  swallowed, `_cuda_lib_dirs` finds all nvidia wheel dirs, preload order (cublasLt before cublas,
  cudnn), two-pass retry, never raises. Full suite 626 OK (2 skips).
- Not verified on real CUDA here; the exact Colab lib layout is emulated (pip `nvidia-*` wheels).

## 21. Colab CUDA 13 torch: CUDA 12 runtime wheels, GPU llama.cpp, VoxCPM2 low-RAM load

Second Colab T4 run (2026-12-30, job_20261230_164854, Python 3.13, torch cu13, 12.7 GB RAM) got past
ASR (CPU fallback) but: ASR still ran on CPU (142 s), translate ran on CPU (2970 s = 50 min) and the
job died with `[error] job exited with code -9` (SIGKILL = OOM killer) right after VoxCPM2 printed
`Running on device: cuda, dtype: bfloat16`.

- **Root cause (Colab moved to CUDA 13, Oct 2026):** Colab's torch is a cu13 build; the CUDA runtime
  wheels are `nvidia-cublas-cu13` / `nvidia-cuda-runtime-cu13` -> only `libcublas.so.13` /
  `libcudart.so.13` exist. CTranslate2 (faster-whisper) and the llama.cpp cu124 wheel are built for
  CUDA 12 and need `libcublas.so.12` / `libcudart.so.12`:
  * ASR: `Library libcublas.so.12 is not found or cannot be loaded` -> CPU retry (94ab144) kept it
    alive but slow; preloading could not help because the file does not exist.
  * llama.cpp: the CUDA wheel installed fine, `_probe_import` failed for the same reason ->
    `_install_one` replaced it with the CPU wheel -> `translate=cpu layers=0` -> 50 min for 11 lines.
- **`deps` CUDA 12 runtime wheels:** `CUDA12_WHEELS = ("nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12")`,
  `CUDA12_LIBS = ("libcublas.so.12", "libcudart.so.12")`; `find_cuda_lib` (pip `nvidia/*/lib`, `torch/lib`,
  `/usr/local/cuda*/lib64`, `LD_LIBRARY_PATH`), `has_cuda_lib`, `cuda12_missing`, `install_cuda12_libs`
  (pip install, never raises). NOT `nvidia-cudnn-cu12`: its `libcudnn.so.9` would overwrite torch's
  `nvidia-cudnn-cu13` file; cuDNN 9 from the cu13 wheel loads by name for CTranslate2. cu12 and cu13
  cublas/cudart files have different names (`libcublas.so.12` vs `.13`) -> coexist in `nvidia/cublas/lib`.
- **`deps.ensure`:** on Linux NVIDIA GPU with `asr`/`translate` selected, missing cu12 libs are installed
  BEFORE the llama.cpp wheel probe (so the CUDA wheel probe succeeds); after that a CPU llama.cpp wheel
  (`installed and not gpu_offload`) on a usable GPU is swapped for the CUDA one (uninstall + reinstall,
  only when `llama_wheel(...)` says cuda and the cu12 libs are present). `hardware.detect.cache_clear()`
  + re-resolve after each step so the plan flips to `translate=cuda layers=-1`.
- **`deps.preload_cuda_libs`** loads RTLD_LOCAL (not GLOBAL): sonames are still found by `dlopen` /
  `DT_NEEDED`, but a CUDA 13 torch imported later in the same process keeps binding to its own cu13 libs.
- **`stages/asr._load_model`:** on CUDA, installs the cu12 wheels if `libcublas.so.12` is absent, preloads,
  and if it is still absent goes straight to `cpu/int8` (`[asr] libcublas.so.12 is not available ...`)
  instead of loading a CUDA model that can only fail.
- **VoxCPM2 OOM (`-9`):** `VoxCPM2Model.from_local` builds ~2.3B params in fp32 on the CPU (~9 GB), casts
  to bf16 (~4.6 GB), then `load_file`s the 4.6 GB safetensors next to it -> ~14 GB host RAM > 12.7 GB.
  `tts._load_voxcpm` (used by `VoxCPMBackend`): on CUDA sets `torch.set_default_device("cuda")` +
  `torch.set_default_dtype(bfloat16)` for the `from_pretrained` call (weights are built on the GPU in
  bf16; only the checkpoint touches host RAM), passes `optimize=False` (no torch.compile / warm-up
  generate: minutes + GBs on a T4), restores both defaults in `finally`, retries without `optimize` on
  TypeError. `pipeline._stage_tts` calls `release_gpu_memory()` after `build_refs` (Demucs) before the
  clone loads.
- **`translate.parse_json_array`** repairs trailing commas (`, }` / `, ]`) instead of discarding the
  batch: the adaptation batch failed with `JSONDecodeError: Illegal trailing comma` and fell back to
  11 single-line calls on CPU.
- Tests: `test_asr_cuda.py` (11), `test_colab_cuda13.py` (12: cu12 wheel detection/install, ensure()
  on a simulated T4 Colab installing cu12 wheels then swapping CPU->CUDA llama.cpp, `_load_voxcpm`
  device/dtype/optimize behaviour + restore, trailing-comma JSON). Full suite 640 OK (3 skips: 1 Windows-only skip in test_asr_cuda + 2 pre-existing).
- Not verified on a real Colab runtime; the cu13 layout is emulated. If ctranslate2 still complains
  about `libcudnn.so.9`, the next step is a private cu12 cudnn dir (not nvidia-cudnn-cu12 in place).

## 22. Real-hardware check on a Pascal laptop (MX250, Windows, CUDA 13.5 toolkit): same bug, fixed for Windows too

The dev laptop (ASUS VivoBook, NVIDIA MX250 2 GB, compute 6.1, driver 582.78, CUDA 13.5 toolkit =
`cublas64_13.dll` only, project python's torch is 2.10.0+cpu) turned out to reproduce the Colab failure
on real hardware: CTranslate2 4.8.5 sees the GPU (`get_cuda_device_count() == 1`) but faster-whisper on
CUDA dies with `RuntimeError: Library cublas64_12.dll is not found or cannot be loaded` (and, because
Pascal has no fp16 kernels, `ValueError: Requested float16 compute type ...` / `int8_float16` too;
supported types on the card: `int8_float32`, `int8`, `float32`).

- **`deps` is now platform-aware for the CUDA 12 runtime:** `cuda12_lib_names()` -> `libcublas.so.12` /
  `libcudart.so.12` on Linux, `cublas64_12.dll` / `cudart64_12.dll` on Windows; `_cuda_lib_dirs()` also
  lists `nvidia/<pkg>/bin` (pip wheels put the DLLs there); `_extra_cuda_dirs()` adds `CUDA_PATH` /
  `CUDA_HOME` / `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin`; `install_cuda12_libs()`
  now runs on win32 too (the win_amd64 wheels of `nvidia-cublas-cu12` / `nvidia-cuda-runtime-cu12` exist);
  `preload_cuda_libs()` loads the DLLs by full path and registers their dirs with
  `os.add_dll_directory` (handles kept alive in `_DLL_DIR_HANDLES`; Python 3.8+ does not search PATH for
  bare `LoadLibrary("cublas64_12.dll")`); `cuda_lib_path_env()` prepends `PATH` on Windows;
  `_probe_code()` preloads in the probe child on Windows; `ensure()` installs the cu12 wheels on win32 too.
- **`stages/asr._load_model`** uses `deps.cuda12_missing()` (platform-neutral) instead of
  `has_cuda_lib("libcublas.so.12")`, and when CTranslate2 rejects the compute type on CUDA
  (`ValueError ... compute type`) it retries **on the same GPU** with `cuda/int8_float32` before
  falling back to `cpu/int8`.
- **`hardware.resolve`**: `asr.compute_type: auto` on CUDA picks `int8_float32` for compute capability
  < 7.0 (Pascal), `float16` / `int8_float16` otherwise. `_compute_cap()` helper shared with `wheel_plan`.
- **Real run on the MX250 (2026-12-31):** `pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12`
  (win_amd64, 553 MB + small) -> `cuda12_missing() == []`; `asr.run_asr` on a real speech clip with
  `asr.device: cuda, compute_type: auto`: `[asr] cuda/float16 is not supported by this GPU (...); using
  cuda/int8_float32` -> `Hello, this is a test of the dubbing pipeline running on the laptop graphics card.`
  in 14.6 s (model load + first-run cuDNN search included) vs 9.1 s on `cpu/int8` (the 2 GB MX250 is
  slower than 4 CPU cores for the `small` model - honest result; GPU ASR matters on a T4, not here).
- Tests: `test_asr_cuda.py` (13), `test_colab_cuda13.py` (15: + Windows `bin`/DLL layout, Windows preload
  + PATH, Windows cu12 wheel install), `test_update_hardware.py` Pascal case now expects `int8_float32`.
  Full suite 645 OK. Still not run on a real Colab runtime.

## 23. Subtitle font default + YouTube-link import that froze the UI

User report: uploading the reel worked, importing the **same reel via its YouTube Shorts link** printed
"Imported — 1080x1920 25.000 fps 46.1 s" and then the UI stopped responding ("stopped work after some loading").

- **Reproduced** (Gradio 6.34 venv, Playwright, real link): the second import took ~63 s from "Fetching from
  YouTube…" to "Imported" although the fetch child finished in 1.9 s. Server log:
  `UserWarning: Video does not have browser-compatible container or codec. Converting to mp4.`; ffprobe of the
  cached download: `vp9 / aac` inside `.mp4`. Gradio's `video_is_playable` only accepts (.mp4, h264|av1),
  (.webm, vp9|vp8|av1), (.ogg, theora) -> Gradio's Video postprocess **re-encoded the VP9 file inside the UI
  server process**, blocking the event loop for about a minute on the laptop (several on a Colab VM); the tunnel /
  Colab tab times out meanwhile. Uploads were H.264, so the upload path never hit it.
- **`fetch.py`**: `build_command` sorts `-S "res,fps,vcodec:h264,ext:mp4:m4a"` (H.264/AAC mp4 when YouTube offers
  it — fresh download: 1080x1920 25 fps, 12.2 MB, `h264/aac`, 9.8 s). `_stream_codecs()` (ffprobe JSON),
  `needs_browser_conversion()` (.mp4 + h264/av1 + aac/mp3/empty; unknown codec -> False), `make_browser_playable()`
  converts in the fetch child (`libx264 -preset veryfast -crf 20 -pix_fmt yuv420p`, `aac 192k`, `+faststart`,
  progress line every 5 s, replaces the original on rc 0, keeps it on failure, never raises) — applied to fresh
  **and** cached downloads (46 s 1080x1920 VP9 reel: 25 s on the laptop, then `h264/aac`).
- **`deps.ensure`**: `stages == ["fetch"]` fast path installs only a missing `yt-dlp` — no `hardware.detect()`,
  no torch / CUDA / llama.cpp installs into the environment of the running UI (a GPU laptop with CPU torch would
  otherwise pip-install the torch wheel into the live server mid-import). `bootstrap.main` also skips provision +
  preflight heal for `fetch` argv. UI: an import failure without a `[fetch] error:` line now shows the last real
  output line instead of "see the console for details".
- **Live checks** (Gradio 6.34 + Playwright, real YouTube): cached H.264 import 2.1 s ("Imported in 2.1s"); fresh
  download through the UI 12.3 s; server log clean (no conversion warning); imported file `h264/aac`; the font
  dropdown value is `Arial`.
- **Subtitle font**: default `subtitles.font` = "Arial" (`config.py` DEFAULTS, `config.example.yaml`, `write_ass`
  default, UI `SUB_FONTS` first + default). `utils/ass.resolve_font()` reads `fc-list : family` once (lru_cache)
  and maps a missing family to the first installed of Arial -> Liberation Sans -> Helvetica -> DejaVu Sans ->
  Noto Sans (no fontconfig -> keep the name); `render.run_render` burns with `resolve_font(...)`. Gotham is a
  commercial font and is not bundled. On the laptop `installed_font_families()` = 252 families incl. arial,
  segoe ui; Arial / Gotham / Noto Sans all resolve to Arial.
- **Tests**: `test_fetch_format` 19 -> 28 (browser-playable matrix, in-place conversion, no-op for h264, failure
  keeps the original, never raises, fresh + cached conversion, real ffmpeg VP9 -> H.264, fetch-only ensure),
  `test_core` 38 -> 40 (default font Arial, `resolve_font` fallbacks), `test_quickstart` 96 -> 97 (fetch-only
  bootstrap skips provision + heal). Full suite 657 OK (2 skipped).
