# DubOrchestra

[![tests](https://github.com/abeeropu/duborchestra/actions/workflows/tests.yml/badge.svg)](https://github.com/abeeropu/duborchestra/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![100% local](https://img.shields.io/badge/100%25-local%20%7C%20no%20API%20keys-brightgreen.svg)](#one-line-any-machine)

**Open, fully local universal dubbing machine.** Feed it a video in any of 99 languages, of **any duration**, and get back a dub with cloned voices, matched timing, the original music bed, subtitles and the original format preserved. Long videos are cut after sentences (at quiet pauses) into 5–6 minute pieces, dubbed one by one, and stitched back into one video. No API keys, no paid services, every model open-source and runnable on a free Kaggle T4.

```
video.mp4
   │
   ├─ 1  extract     probe + 16 kHz wav
   ├─ 2  shots       camera-cut detection (per-speaker shots)
   ├─ 3  asr         faster-whisper large-v3-turbo      (MIT)         99 languages
   ├─ 4  diarize     NVIDIA Nemotron 3 Diarization ONNX (token-free, default) + pyannote community-1 / sherpa-onnx fallbacks   who spoke when
   ├─ 5  segments    speaker-attributed lines + merge
   ├─ 6  translate   Hy-MT3-7B GGUF via llama.cpp        (Apache-2.0)  102 languages, duration-aware
   ├─ 7  tts         VoxCPM2 zero-shot cloning           (Apache-2.0)  30 languages (+ Bengali, Urdu draft voices)
   ├─ 8  align       4-layer timing solver               (pure Python) "dynamic duration"
   ├─ 9  render      per-shot retime + vocal-separated music bed (Demucs) + mix + mux + SRT   (ffmpeg)
   └─ (auto)         any duration: long videos are chunked after sentences (5-6 min pieces),
                     dubbed piece by piece (same voices across pieces), then stitched into one final.mp4
```

## Language coverage — the voice fleet

Several open TTS models, each covering what it is best at; `tts.backend: auto` picks the right one per
target language and machine (see "Maya 2 Native" and "Student mode" below).

| Stage | Model | Languages |
|---|---|---|
| **Source (ASR)** | faster-whisper large-v3-turbo | **99** |
| **Translation** | Hy-MT3-7B (Apache-2.0) | **102** (includes Turkish + Hindi) |
| **Main voice (clone)** | VoxCPM2 (Apache-2.0) | **30** + 9 Chinese dialects (incl. Turkish, Hindi, Chinese, Arabic) |
| **Indic voice (clone)** | Maya 2 Native (Apache-2.0) | **12** (11 Indian + English): adds **Bengali, Assamese, Gujarati, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu**; native Hindi |
| Low-VRAM clone | Chatterbox (MIT) | 23 incl. Hindi (5–7.5 GB cards) |
| Clone, student mode | XTTS-v2 (CPML, non-commercial) | **17** incl. Hindi, Turkish, Arabic; adds **Czech, Hungarian** (`models.license: any`) |
| Draft voice, student mode | MMS-TTS (CC-BY-NC, local) | Urdu + all 10 Indic languages of the fleet + Hindi, Turkish |
| Draft voice (no clone) | Edge-TTS | 40 of the 43 dub languages (no Assamese / Odia / Punjabi voices) |

**Matrix: any of 99 source languages → any of 43 dub languages** (42 with a clone path across the fleet; Urdu is draft-only; every pair inside Hy-MT3's 102-language set).

**Client pairs, checked:** e.g. a Spanish, German, Italian, French, Portuguese, Polish or Norwegian client targeting **Hindi** (Indian audience) or **English** (international audience) is fully covered on every tier: Whisper transcribes all seven source languages (99-language set), Hy-MT3 translates all seven (102-language set — Norwegian is listed as `nb`/`nn`; the prompt carries the full name "Norwegian", so Whisper's `no` code is fine), and both `hi` and `en` are cloned by VoxCPM2 on ≥ 7.5 GB cards, Chatterbox on 6 GB cards, or VoxCPM2 in RAM on a CPU PC with `tts.device: cpu`. Locked by `test_client_pairs_*` in `tests/test_languages_subtitles.py`.

- VoxCPM2 (main vehicle): `ar my zh da nl en fi fr de el he hi id it ja km ko lo ms no pl pt ru es sw sv tl th tr vi`
- Maya 2 Native adds: `as bn gu kn ml mr or pa ta te` (and native `hi`, `en`)
- XTTS-v2 adds: `cs hu` (student mode; also covers the VoxCPM2 clone languages on small GPUs / CPU)
- Draft-only: `ur` (Urdu) — no open clone model covers it yet; Edge `ur-PK-UzmaNeural` / `ur-PK-AsadNeural`, or local MMS in student mode.
- `as`, `or`, `pa` have **no Edge voices**: they need Maya 2 Native (12 GB+ NVIDIA GPU) or MMS (student mode); without either the TTS stage fails with a clear message instead of voicing them with the wrong language.
- On a 12 GB+ NVIDIA card `auto` picks **Maya** for the 10 Maya-only languages (Bengali, Assamese, Gujarati, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu); Hindi stays VoxCPM2 by default (`tts.backend: maya` switches it). For burned-in Urdu/Arabic-script subtitles set `subtitles.font: "Noto Nastaliq Urdu"` (or `"Noto Sans Arabic"`) — the default `Arial` has no Arabic-script glyphs; the SRT file itself is always fine.

Both UI dropdowns (Video language, Dub language) are sorted **alphabetically by language name** and include **all 43 dub languages**.

```bash
duborchestra langs     # summary + every dub language with the models that voice it (clone first, then draft)
```

## Design principles

1. **Speech pacing first, the picture bends only a little.** A line is squeezed into its
   slot by translation (one "say it shorter" pass) and ≤ +10% TTS speed-up; a shot is
   retimed only within 0.94–1.08× (0.88–1.12× when lip-sync re-renders the mouth). A shot
   that would need more is flagged in QA instead of turning the reel into slow motion.
2. **Translate to length, not just meaning.** Every line gets a character budget
   (`seconds × chars_per_sec × 1.08`) so most overflows never happen.
3. **Zero-shot cloning needs no training.** Reference clips are cut automatically from
   each speaker's longest clean diarization turn in the episode itself.
4. **Every stage is cached as JSON.** Re-run one stage without redoing the rest.
5. **Fail closed — never ship a video that only *looks* dubbed.** A translation that fails is an error (it is
   never silently replaced by the source text, which a cloned voice would read out in the original language),
   TTS that synthesizes nothing stops the job, the renderer refuses to mix a timeline with no dubbed speech,
   and a failed vocal separation drops the music bed instead of putting the original voices under the dub.
   Only the dub-language `translation` is ever voiced (never the source `text`), a failed stage never leaves a
   cached artifact behind (the next run retries it instead of skipping it), and stale caches keyed to the
   old text / old input (per-line wav, reference clips, Demucs bed) are rebuilt when the text or input changes.
   The render QA also warns when the finished video's length differs from the dub timeline by more than 0.5 s
   (a slowed shot that failed to stretch would silently drift the voices against the picture).
   Every finished job writes a `qa` block into `09_render/timing_report.json` (dubbed/silent lines, failed
   translations, same-as-source lines, TTS failures, bed actually used, warnings) that the UI shows under the
   status line — for long chunked videos the block is summed across all pieces (warnings prefixed `piece N:`).
6. **Every license is permissive** (MIT / Apache-2.0). Free to publish, free to sell.

## The 4-layer timing solver (`stages/align.py`)

For each line `delta = D_dub − D_original`, absorbed in order:

| Layer | Mechanism | Limit |
|---|---|---|
| 0 | absorb in the pause before the next line | keeps `min_gap` (0.12 s) |
| 1 | speed up the TTS line (pitch-preserving atempo) | **≤ +10%** |
| 2 | retime the shot: `setpts = PTS / (orig_dur / new_dur)` | **0.94× – 1.08×** (0.88–1.12× with lip-sync) |
| 3 | flagged `needs_rewrite` / `slow_shots` for QA | never ship rushed audio or silent slow-mo |

Lines are never pulled earlier and speech is never slowed, so natural pauses stay.
A line that overflows ripples everything after it; shot boundaries move with the
ripple so video speed is computed against the shot's *new* duration. Each shot gets
its own local timeline, so timing drift never accumulates across an episode.
Output: `09_render/timing_report.json` (per line: layer used, final speed, flags).

## Any duration — auto-chunking + stitching (`universal.py`)

There is no length limit. `UniversalDubber` wraps the 9-stage pipeline:

- **Short videos** (≤ `chunk.max_seconds`, default 360 s = 6 min) run the normal pipeline in one pass — nothing changes.
- **Long videos** are planned in `chunker.py`: ffmpeg `silencedetect` finds quiet pauses (`chunk.silence_db`, `chunk.silence_seconds`). Every cut must fall inside a pause, and every cut lives in the **5–6 minute window** (`chunk.min_seconds` 300 s → `chunk.max_seconds` 360 s). Inside that window the **longest pause wins** — a long pause is what follows a finished sentence, while a short mid-sentence breath is passed over when a real pause exists (ties go to the pause closest to `chunk.target_seconds`, 330 s); the cut is placed at the pause midpoint. A pause of at least `chunk.sentence_pause_seconds` (0.6 s) counts as a sentence boundary: if the 5–6 min window only holds short breaths, the planner keeps looking for a real sentence pause up to `chunk.hard_max_seconds` (480 s = 8 min) before settling. If nothing at all is found it cuts at the longest pause in the window, and only an audio track with no pause anywhere gets a hard cut at 6 min. A leftover tail shorter than `chunk.min_tail_seconds` (45 s) is never split off as a stub piece — it stays inside the last piece.
- **Per piece**: `chunk_XXXX.mp4` is cut (`chunk.cut_crf`) and the full 9-stage pipeline runs in `work/chunks/chunk_XXXX/` — each piece has its own cache, so finished pieces are skipped on re-run (`[chunk 2/5] cached … skipping`) and an interrupted job resumes where it stopped. The manifest is `work/chunks.json` (reset automatically when the input file or its duration changes, or with `--force`).
- **One voice per person across pieces** (`speakers.py`, `SpeakerBank`): each local diarized speaker is matched to a global identity `G0, G1, …` by voice embedding (token-free sherpa-onnx TitaNet embedding by default; `pyannote/embedding` when the pyannote backend is selected with a HF token; cosine ≥ `chunk.speaker_match_threshold`, default 0.70; running-average update). Reference clips for cloning are accumulated per global speaker up to `tts.ref_max_seconds` in `work/speakers/`. Lines are relabelled to global ids (`05b_speakers.json`), so piece 4 gives the same person the same cloned voice as piece 1. Edge draft voices use the same global slot, so they are stable too. If the embedding model is unavailable the bank logs once and degrades to per-piece speaker ids (cloning still works inside each piece).
- **Detected language is locked**: with `source_lang: auto`, the language detected on the first piece is reused for every later piece so the language cannot flip mid-video.
- **Stitch**: pieces are joined with ffmpeg concat (`-c copy`; automatic re-encode fallback if the streams do not line up), and `09_render/` gets one `final.mp4`, one `dub.srt` (subtitle lines offset by each piece's real output duration; chosen subtitle language, or dub language by default) and one `timing_report.json` with `chunked: true` and a `pieces` list (source range, output start/duration, subtitle mode). Summary counters are summed over the pieces.

Disable with `--no-chunk` or `chunk.enabled: false`.

Honest limits: cuts are placed by an audio-only rule (longest pause in the 5–6 min window), which in normal speech is a sentence boundary, but it does not read punctuation — a speaker who pauses mid-sentence for longer than they pause between sentences can still get cut there; a very long unbroken stretch with no pause at all still gets a hard cut at 6 min; translation is done per piece, so a sentence split across a boundary loses a little context; audio joins can carry a few ms of AAC priming discontinuity. Speaker embeddings are the token-free TitaNet ONNX by default (`pyannote/embedding` when the pyannote backend is selected); diarization: the default **NVIDIA Nemotron 3 Diarization** (ONNX, token-free, up to 8 speakers, SHA-256-pinned weights, streaming speaker cache for any length) needs no token; **`pyannote/speaker-diarization-community-1`** (needs a free HF token) is the fallback and the strongest above 8 speakers (VoxConverse 11.2 % / AMI 17.0 % DER, collar 0); the token-free sherpa-onnx backend (pyannote segmentation-3.0 ONNX + TitaNet + agglomerative clustering) is the last-resort fallback and a notch below (published/independent tests put it ~3–6 DER points behind on broadcast/meeting audio; a clean 2-speaker test here: right speaker on every turn, 2/2 speakers detected, DER 13.9 % after `min_duration_off: 1.0`). Set `diarize.num_speakers: 2` (or 3) if auto speaker count is wrong.

## One line. Any machine.

| Where | Paste this one line |
|---|---|
| **Windows** (PowerShell) | `irm https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.ps1 \| iex` |
| **Linux / macOS / WSL** | `curl -fsSL https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.sh \| sh` |
| **Kaggle / Colab** (one notebook cell) | `!curl -fsSL https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.sh \| sh` |
| **Anywhere with Python 3.10+** (the same thing in one universal form) | `python -c "import urllib.request as u;exec(u.urlopen('https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.py').read())"` |
| **Docker (GPU)** | `docker compose up --build` → http://localhost:7860 |

That is the whole install. The line clones the code, creates a private environment (local machines) or uses the notebook's own (Kaggle / Colab), installs DubOrchestra, installs ffmpeg if it is missing, picks the right PyTorch + llama.cpp wheels for your GPU (prebuilt — no compiler needed; a wheel that installs but fails to load is swapped for the CPU build automatically), and **starts the app**. On a CUDA GPU (including the free Kaggle / Colab T4) it also installs the **lip-sync engine** (MuseTalk 1.5, its own Python 3.10 venv, ~12 GB) when none is ready yet, so the UI's lip-sync switch works without a second command — `DUBORCHESTRA_AUTO_LIPSYNC=0` skips that (see "Lip-sync" below):

- **no arguments** → the web UI: your browser opens locally, a public `https://….trycloudflare.com` link is printed on Kaggle, a tab opens on Colab;
- **`run <video>`** → dub a file headless: `… | sh -s -- run episode.mp4` · PowerShell: `iex "& { $(irm https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.ps1) } run episode.mp4"` · Python form: append `run episode.mp4` after the `-c "…"`. On a home PC a YouTube link works in place of a path.

Run the same line again any time: it updates the code, skips what is already installed and starts the app. The one-liner also puts a `duborchestra` command on your PATH, so from a new terminal `duborchestra` (UI), `duborchestra run -i ep.mp4`, `duborchestra doctor` work directly.

**Where things live:** app + virtualenv in `~/.duborchestra/` (`app/`, `venv/`, `work/`); results in `~/.duborchestra/work/09_render/final.mp4` (+ `dub.srt`, `timing_report.json`). On Kaggle work files live in `/kaggle/temp/work` and finished files are copied to `/kaggle/working/out/`; on Colab to `/content/out/`. Nothing is installed into your system Python.

**Next session on Kaggle / Colab — no model re-download:** notebook hosts hand you a fresh machine every session, so DubOrchestra parks the model cache (Whisper, Hy-MT3, VoxCPM2, Nemotron, Demucs) and the pip wheels on the persistent disk instead of `~/.cache`: on Kaggle `/kaggle/working/duborchestra_cache` (kept when the notebook has **Persistence: Files only** or you press **Save Version** before closing — and since `/kaggle/working` belongs to that notebook, **re-open the same notebook next day**; a brand-new Kaggle notebook starts with an empty working dir and downloads again), on Colab `MyDrive/duborchestra_cache` once Google Drive is mounted (the Colab runner cell mounts it automatically; needs ~12 GB free on the Drive and a Drive mount that supports symlinks — Colab's Drive FUSE usually does not, in which case DubOrchestra logs `cloud cache skipped ... does not support symlinks` and downloads normally). The first run fills the cache once (~12 GB); every later session loads the models straight from disk and only the ~1 min package reinstall remains. `DUBORCHESTRA_CLOUD_CACHE=0` disables it, `DUBORCHESTRA_CLOUD_CACHE=/path` picks another folder, `DUBORCHESTRA_CLOUD_PIP_CACHE=0` skips the wheel cache (it is trimmed to 4 GB automatically). An existing cache from earlier in the same session is moved in, not downloaded again.

**Results always end up in Downloads:** when a UI job finishes, DubOrchestra copies `final.mp4`, `dub.srt` and `timing_report.json` to `<Downloads>/DubOrchestra/<job>/`. On a local PC that is your real Downloads folder (`C:\Users\<you>\Downloads\DubOrchestra\job_…\`, `~/Downloads/...` on macOS/Linux). On Kaggle/Colab the files are copied to `/kaggle/working/Downloads/DubOrchestra/<job>/` (`/content/Downloads/...` on Colab) **and** the UI automatically triggers a browser download of `final.mp4` + `dub.srt`, so they land in your own PC's Downloads folder too (the browser may ask once to "allow multiple downloads"). `DUBORCHESTRA_DOWNLOADS_DIR=/some/folder` overrides the target on any host.

**Speaker diarization — token-free by default, and how the optional token works:** by default DubOrchestra uses **NVIDIA Nemotron 3 Diarization** (OpenMDW-1.1, exported to ONNX by `onnx-community/Nemotron-3-Diarization-ONNX`): it runs fully locally through ONNX Runtime with **no Hugging Face token**, handles up to 8 speakers, and the two ONNX files (~398 MB, SHA-256 pinned in `nemotron_diarize.py`) are downloaded once into `~/.duborchestra/models/nemotron3` (the mel front-end and the streaming speaker cache are ported in pure numpy — long audio is processed in 3.4 s encoder chunks, so memory stays flat). It was verified here against the reference implementation: same mel features, same turns for short and chunked long audio.
- **Optional token (free) — unlocks the fallback diarizer:** a Hugging Face token adds **`pyannote/speaker-diarization-community-1`** as the second diarizer (used automatically if Nemotron cannot load; strongest open diarizer above 8 speakers, VoxConverse 11.2 % / AMI 17.0 % DER) and `pyannote/embedding` for cross-piece speaker identity. It is never shipped in the repo:
  - **Web UI**: the collapsed "Speaker diarization — optional: pyannote community-1 (free Hugging Face token)" box has a **Hugging Face token** field + **Save token** button. It validates the token with Hugging Face, tells you if the model terms are not accepted yet, and saves it to `~/.duborchestra/hf_token` (this machine only, created 0600; never written to job files or logs — jobs get it through the `HF_TOKEN` env var).
  - **First local run**: the one-liner asks for the token on the terminal (press Enter to skip — the token-free diarizer is used).
  - **CLI**: `duborchestra token hf_xxx` (save + verify), `duborchestra token` (status), `duborchestra token --clear`. On Kaggle / Colab also works as a secret named `HF_TOKEN` (the launcher picks it up automatically).
  - To get a token (2 minutes, free): accept the terms at https://huggingface.co/pyannote/speaker-diarization-community-1, create a **Read** token at https://huggingface.co/settings/tokens.
- **Fallback chain**: `nemotron` → (if a token is set) `pyannote` → `sherpa` (token-free sherpa-onnx: pyannote segmentation-3.0 + NeMo TitaNet embeddings, ~46 MB from the k2-fsa/sherpa-onnx GitHub releases into `~/.duborchestra/models/sherpa`) — a job never dies on the diarizer. Force one with `diarize.backend: nemotron | pyannote | sherpa`. Honest difference: sherpa is ~3–6 DER points behind community-1 on hard benchmarks (on clean 2–3 host audio both assign the right speaker per turn).

**Background bed — original voices never play under the dub:** `render.bed` defaults to `separated`: Demucs (`htdemucs` on CPU, `htdemucs_ft` on a CUDA GPU, auto-installed) separates the speech (`vocals`) from the music / sound effects (the other stems — `drums`, `bass`, `other` — are summed; a Demucs build that exposes a ready-made `no_vocals` stem is used directly). The bed is cached as `<workdir>/bed_demucs.wav` and the isolated speech as `<workdir>/vocals_demucs.wav` (mono, used as the cleaner voice-clone reference, `tts.clean_refs`), and each shot's slice of the bed is retimed with ffmpeg `atempo` to follow that shot's speed change (a single global retime would drift against the retimed video). Any separation failure drops the bed (dubbed voices only) — the original track is never used as a fallback bed, because it still contains the source voices; `render.bed: original` skips separation on purpose, `none` = voices only (the UI's "Remove background sound" toggle). The bed is **sidechain-ducked** under the dub (`render.duck_db`, default 6 dB: 40 ms attack, 280 ms release, full level in the pauses) and the finished mix goes through a **two-pass EBU R128 loudness normalisation** (`render.loudnorm`, linear gain to `loudness_lufs` −14 with a −1.5 dBTP ceiling — change to −16 for podcasts / −23 for broadcast), so a reel that used to come out quiet or with the music fighting the voice now lands at a consistent social-ready level.

**Blueprint (v1) — how the orchestrator is put together now:** `docs/BLUEPRINT.md` is the full design (HeyGen dubbing teardown, model registry, hardware tiers, timing policy, audio chain, lip-sync, QA, roadmap). In short:
- **Timing policy v2 — speech pacing first, the picture bends only a little:** the translation is squeezed into the char budget with one extra "say it shorter" pass, TTS audio may be sped up by up to **+10%** (`timing.max_audio_stretch`), and a shot is retimed only inside the natural band **0.94–1.08×** (`timing.min_video_speed` / `max_video_speed`). Anything that would need a slower shot is flagged in QA (`slow_shots`, `needs_rewrite`, "slow-motion look") instead of silently slowing the whole reel down (the old 0.90× band + 5% stretch produced a 0.85× whole-reel slow-mo on the Turkish→Hindi reel — that is what lip-sync fixes, not the default). With `lipsync.enabled` the mouth is re-rendered, so the band widens to **0.88–1.12×** (`timing.lipsync_min_video_speed` / `lipsync_max_video_speed`).
- **Hardware tiers — one plan per card:** `hardware.stage_plan()` buckets the machine into `cpu | 6g | 8g | 12g | 16g | 24g` by VRAM (Apple unified memory counts) and `duborchestra doctor` / the log line now print `tier=…`. ASR is faster-whisper large-v3-turbo (int8 on CPU, fp16 from 4 GB); the translator is Hy-MT3-1.8B/7B Q4/Q8 (30B-A3B on 24 GB) with partial llama.cpp offload; TTS is VoxCPM2 on ≥ 7.5 GB, **Chatterbox Multilingual** (MIT, 0.5B, ~2–4 GB) on 5–7.5 GB cards, VoxCPM2 in system RAM on small GPUs with ≥ 12 GB RAM, Edge draft last; the music bed is Demucs on CPU; lip-sync is opt-in and auto-wired (MuseTalk 1.5 on 6–16 GB, LatentSync 1.5 on 8–16 GB, LatentSync 1.6 on 24 GB). One model in VRAM at a time — stages free GPU memory in between.
- **Chatterbox low-VRAM clone:** `tts.backend: chatterbox` (auto-selected on 6 GB cards), 23 languages incl. Hindi, zero-shot from the same reference clip, `tts.exaggeration` / `tts.cfg_weight` style knobs, auto-installed via `chatterbox-tts`.
- **Lip-sync engines are wired (`lipsync.enabled: true`, `lipsync.backend: auto`):** DubOrchestra builds the exact MuseTalk 1.5 / LatentSync 1.5–1.6 command line for the checkout you cloned, writes its inference config, picks the engine from the GPU's VRAM, and re-muxes the raw engine video with the dub audio mix — see "Lip-sync — face/mouth sync on real GPU cards" below. `lipsync.command` (argv template with `{video} {audio} {out} {workdir} {plan}`) still works for any other tool and wins when set. The orchestrator runs it on the muxed video before subtitles are burned in; a missing tool, missing weights, non-zero exit or missing output keeps the plain video and is reported in QA — it never fails the job. Off by default because lip-sync models are 4–18 GB downloads that need a real GPU.

## Plug and play

```bash
duborchestra            # no command = opens the web UI at http://127.0.0.1:7860
```

(installed by the one-liner — running the one-liner again does the same thing)

A person just runs it. **Before every job** (every `run`, every UI job, because each UI job is its own
`duborchestra run` process) the system automatically:

1. **Updates itself** if a safe update exists — git fast-forward only, clean tree only, self-check +
   rollback, then it restarts on the new code (see "Auto-update" below). If nothing is safe it skips
   and starts the job anyway.
2. **Installs missing dependencies** with pip into the project venv (never system Python, never admin,
   never drivers): missing stage packages and, when the GPU is worth it (≥ 3 GB VRAM), the matching
   PyTorch wheel (`cu126`/`cu128`/`ROCm`/`XPU`). Opt out with `DUBORCHESTRA_NO_INSTALL=1` or
   `deps.auto_install: false`.
3. **Plans the hardware per stage** (next section) and logs one `[auto] ...` line.
4. **Takes a job lock** — while the job runs, no update can happen (status `busy`); updates only ever
   happen before a new job.

And **the UI shows up wherever you start it** — local browser, Colab tab, or a public HTTPS link on
Kaggle (see "The UI auto-opens everywhere" below). No flag, no extra cell, no manual tunnel.

Model weights (~12 GB) download automatically on the first job — nothing to do. To pre-fetch them now:
`~/.duborchestra/venv/bin/python ~/.duborchestra/app/scripts/download_models.py` (Windows:
`%USERPROFILE%\.duborchestra\venv\Scripts\python.exe %USERPROFILE%\.duborchestra\app\scripts\download_models.py`;
on Kaggle / Colab: `python /kaggle/working/duborchestra/scripts/download_models.py`).
GPU **drivers** are never installed automatically — `duborchestra doctor` tells you if one is missing.

**Free GPU on Kaggle / Colab is a notebook setting, not a flag:** a running kernel cannot switch its own
accelerator, so if the session was started without a GPU the setup log and a banner in the web UI tell you
exactly where to enable it (Kaggle: right sidebar **Session options → Accelerator → GPU T4 x2**; Colab:
**Runtime → Change runtime type → T4 GPU**), then restart and re-run the cell. Whenever a GPU *is* visible,
the plan always prefers it and auto-installs the matching CUDA PyTorch wheel — nothing to configure.

## Quickstart per setup

| Setup | How | Notes |
|---|---|---|
| **Any PC (plug and play)** | the one-liner above → `duborchestra` | opens the web UI; auto-update + auto-install + per-stage hardware plan run before each job |
| **PC with NVIDIA GPU (≥8 GB VRAM)** | `duborchestra run -i ep.mp4` | full clone stack (VoxCPM2 + Hy-MT3-7B) auto-selected |
| **Old / small NVIDIA (2–6 GB)** | `duborchestra run -i ep.mp4` | GPU ASR + diarize, **partial** translator offload (e.g. 24/28 blocks on 6 GB, 13/28 on 4 GB); **6 GB: Chatterbox clone on the GPU**; 4/2 GB: VoxCPM2 clone on the CPU in system RAM (slow, needs ≥ 12 GB RAM), else Edge draft |
| **AMD / Intel / Apple GPU** | `duborchestra run -i ep.mp4` | llama.cpp on Vulkan/Metal, PyTorch stages on ROCm/XPU/MPS where installed; ASR stays CPU (CTranslate2 limit) |
| **PC, CPU only (draft)** | `duborchestra run -i ep.mp4` | auto-falls back to Edge-TTS draft + int8 ASR — nothing to configure |
| **Free Kaggle T4** | open `notebooks/kaggle_runner.ipynb` | one cell: the quickstart line → public UI link printed (or the `run` line for headless / Commit mode); on the GPU session it also installs the lip-sync engine automatically |
| **Free Colab T4** | open `notebooks/colab_runner.ipynb` | one cell: the quickstart line → the UI opens in a Colab tab; lip-sync engine installed automatically on a GPU runtime |
| **Docker (GPU)** | `docker compose up --build` → http://localhost:7860 | weights cached in the `hf_cache` volume |

## Auto-adapts to your machine (per-stage plan)

Every job starts with `hardware.resolve(cfg)` — it never imports torch (slow); it reads the GPU from
`nvidia-smi` / sysfs / WMI, the torch build from `torch/version.py`, and llama.cpp's backend from
`llama_supports_gpu_offload()`. Each stage gets its **own** backend because the engines differ:
CTranslate2 (ASR) = CUDA or CPU only · PyTorch (diarize, VoxCPM2) = CUDA/ROCm/XPU/MPS/CPU ·
llama.cpp (Hy-MT3) = CUDA/Vulkan/HIP/SYCL/Metal/CPU · ffmpeg = always CPU.
A stage only takes a GPU path the probe confirms — everything else stays on CPU (never crashes).

| Card | `device` | ASR | Diarize | Translate (28 blocks) | TTS |
|---|---|---|---|---|---|
| NVIDIA ≥ 7.5 GB + CUDA torch | cuda | cuda float16 | cuda | all on GPU (`-1`) | VoxCPM2 clone |
| NVIDIA 6 GB (GTX 1660, RTX 2060) | cuda | cuda float16 | cuda | partial ~24/28 | Chatterbox clone (0.5B, ~2–4 GB) on the GPU; VoxCPM2 in RAM if `tts.backend: voxcpm` |
| NVIDIA 4 GB (GTX 1650, RTX 3050 laptop) | cuda | cuda float16 | cuda | partial ~13/28 | VoxCPM2 clone in RAM (CPU) if RAM ≥ 12 GB, else Edge draft |
| NVIDIA 2 GB (MX250) + CUDA torch | cuda | cuda int8_float16 | cpu | 0 (< 4 blocks not worth it) | VoxCPM2 clone in RAM (CPU) if RAM ≥ 12 GB, else Edge draft |
| NVIDIA, CPU-only torch (e.g. MX250 default) | cpu | cpu int8 | cpu | 0 | Edge draft — `doctor --install-gpu` unlocks the row above |
| AMD Linux + ROCm torch, ≥ 7.5 GB | cuda | cpu int8 | cuda | all (ROCm/HIP) | VoxCPM2 clone |
| AMD Windows + CPU torch | cpu | cpu int8 | cpu | all on GPU via Vulkan | Edge draft |
| Intel Arc + XPU torch, ≥ 7.5 GB | xpu | cpu int8 | xpu | all (Vulkan/SYCL) | VoxCPM2 clone |
| Apple M-series, ≥ 16 GB | mps | cpu int8 | mps | all (Metal) | VoxCPM2 clone |
| No GPU / CPU-only | cpu | cpu int8 | cpu | 0 | Edge draft |

- **Partial offload**: `n_gpu_layers = (VRAM − reserve) / block_size`; full `-1` only when all blocks + KV cache fit. On this laptop (MX250 2 GB, CPU torch) the plan is `device=cpu | asr=cpu/int8 | diarize=cpu | translate=cpu layers=0 | tts=edge` — identical to the CPU profile; `duborchestra doctor --install-gpu` installs the cu126 torch build to get the 2 GB row.
- **Clone fallback chain**: VoxCPM2 on the GPU (≥ 7.5 GB) → **Chatterbox on the GPU on 5–7.5 GB cards** → if the clone cannot start there (e.g. OOM), the clone is retried **on the CPU in system RAM** (`tts.cpu_clone: true`) → if that fails too, Edge draft voices (`tts.fallback_to_edge: true`); the job never dies over TTS.
- **Small GPUs still get the cloned voice (RAM path)**: PyTorch cannot spill VRAM into RAM the way llama.cpp splits layers (`n_gpu_layers`) — a CUDA tensor is either in VRAM or you get an OOM, and VoxCPM2 is single-device by design (pre-allocated KV caches on its device). Cards with 5–7.5 GB run the 0.5B **Chatterbox Multilingual** clone on the GPU (MIT, 23 languages incl. Hindi, `tts.backend: chatterbox`, style knobs `tts.exaggeration` / `tts.cfg_weight`). A card below that (4/2 GB) runs VoxCPM2 **on the CPU with the weights in system RAM** when the PC has `hardware.min_ram_clone_gb` (12 GB) or more: same cloned voice, much slower (expect roughly 10–30× realtime → a 20-min video can take hours; the log shows `tts=voxcpm(cpu-ram)`). Set `tts.cpu_clone: false` to get Edge draft instead; CPU-only PCs default to Edge draft and can opt in with `tts.device: cpu`.
- **Student mode (opt-in):** with `models.license: any` the auto chain adds **XTTS-v2** (non-commercial CPML clone, 17 languages incl. Hindi/Turkish/Arabic, ~1.9 GB) on small GPUs (≥ 3 GB) and CPU PCs (RAM ≥ 6 GB), and **MMS-TTS** (CC-BY-NC, CPU, fully local) as the open draft voice for Urdu/Bengali instead of Edge. Permissive choices always stay first (VoxCPM2 ≥ 7.5 GB, Chatterbox 5–7.5 GB, CPU-RAM VoxCPM2 when RAM ≥ 12 GB). See "Student mode" below.
- **VoxCPM build differences**: pip releases of `voxcpm` differ in what `model.generate()` accepts (some forward `**kwargs` to `_generate()`, which has no `seed`, `reference_wav_path` or `prompt_*`). The backend learns rejected keyword arguments once from the `TypeError`, logs `[tts] this VoxCPM build does not accept '<name>' - retrying without it`, and drops them for the rest of the job; a dropped `seed` is replaced by seeding Python/numpy/torch per line. A rejected `prompt_wav_path`/`prompt_text` pair is retried without the prompt. No build-specific pinning needed.
- Thresholds live under `hardware:` (`min_vram_asr_fp16_gb`, `min_vram_diarize_gb`, `min_vram_clone_gb`, `min_ram_clone_gb`, `min_vram_gpu_gb`, `llm_layers/llm_layer_gb/llm_reserve_gb/llm_kv_gb/llm_min_layers`). Any explicit value (`device`, `asr.device`, `asr.compute_type`, `diarize.device`, `tts.backend`, `tts.device`, `tts.cpu_clone`, `translate.n_gpu_layers`) always wins over `auto`.
- `duborchestra doctor` shows vendor, VRAM, compute capability, driver status, torch build, llama.cpp backend, packages, the plan, and the `gpu fix:` line when a PyTorch wheel would unlock the GPU.

## Auto-update (guarded, on by default)

`update.mode: auto` — before every new job DubOrchestra checks the repo for a newer version and applies it only when it is provably safe:

- **never while a job is running**: an active job holds a lock (`<repo>/.job.lock`, status `busy`); the update is deferred to the start of the next job;
- only in a **git checkout** (zip / Docker / Kaggle → `not_git`, nothing happens);
- only if **tracked files are clean** (`dirty` → skipped; your edits are never touched);
- **`--ff-only`** fast-forward only, and never when you have **local commits ahead** (`diverged` → skipped);
- if `pyproject.toml` / `requirements.txt` changed (`needs_manual`) it does **not** pull — run `duborchestra update` yourself, which also reinstalls the package;
- after pulling it runs an **import self-check** in a subprocess; if that fails it **rolls back** (`git reset --hard <previous>`, status `rolled_back`);
- after a successful update the CLI **re-execs itself on the new code** before starting your job (logged as `[update] ... - restarting with the new version`);
- model weights are never touched, and the check is throttled to once per `update.interval_hours` (24 h), cached in `<workdir>/.update_state.json`.

Channels: `stable` (default — latest semver tag via `git ls-remote --tags`, falls back to the branch if no tags exist) or `main` (tip of the branch). Modes: `auto`, `notify` (only tell you), `off`. Kill switch: `DUBORCHESTRA_NO_UPDATE=1`. In the Web UI every job is its own `duborchestra run` subprocess, so the update check runs before each job, never during one; the UI shows a banner when a new version is waiting or was just applied.

```bash
duborchestra update --check   # show local/remote state, change nothing
duborchestra update           # update now (pull + reinstall deps if changed + self-check)
```

For your own repo: push to GitHub and tag releases (`v0.1.0`, `v0.2.0`, …) — users on `stable` get the newest tag automatically; plain pushes to `main` are picked up with `channel: main`.

## Run

```bash
# plug and play: web UI (browser locally, Colab tab on Colab, public HTTPS link on Kaggle)
duborchestra

# force a public https link (cloudflared quick tunnel) or a Gradio share link, or keep it local only
duborchestra ui --tunnel cloudflared
duborchestra ui --tunnel share
duborchestra ui --tunnel off

# full pipeline
duborchestra run --input episode.mp4

# same options the UI uses: languages, background removal, subtitles + SRT-file mode
duborchestra run -i episode.mp4 --source auto --target hi --subtitles english --srt-file
duborchestra run -i episode.mp4 --target bn --remove-bg --subtitles target   # burn dub-language subs

# import a YouTube video first (YouTube links only; on Kaggle upload the file instead)
duborchestra fetch "https://www.youtube.com/watch?v=…"

# only one stage, or a range (artifacts are cached)
duborchestra run -i episode.mp4 --only translate
duborchestra run -i episode.mp4 --from-stage tts --force

# long videos are auto-chunked + stitched; force one pass instead
duborchestra run -i movie.mp4 --no-chunk

# environment, hardware plan, update status
duborchestra --version
duborchestra doctor
duborchestra doctor --install-gpu     # pip-install the PyTorch wheel for this GPU (asks first; --yes to skip)
duborchestra update --check
```

Outputs in `<workdir>/09_render/`: `final.mp4`, `dub_audio.wav`, `dub.srt` (in the chosen subtitle language; dub language by default), `timing_report.json`. For a chunked (long) video `09_render/` holds the stitched `final.mp4`, `dub.srt` and `timing_report.json` (per-piece `dub_audio.wav` and caches stay under `<workdir>/chunks/chunk_XXXX/`; the manifest is `<workdir>/chunks.json`).

## Web UI — auto-opens wherever you run it

`duborchestra` (or `duborchestra ui -c config.yaml`) starts the UI and **exposes it according to where it is
running** (`ui/hostenv.py` decides, `ui/tunnel.py` opens the tunnel):

| Where it runs | What happens automatically |
|---|---|
| Windows / macOS / Linux desktop | opens `http://127.0.0.1:7860` in your default browser (`ui.inbrowser: true`) |
| **Google Colab** | starts the server and opens a **Colab port-proxy tab** (`google.colab.output.serve_kernel_port_as_window`) — private, no tunnel, no public URL |
| **Kaggle notebook** | downloads `cloudflared` once (~40 MB) into `<workdir>/tools/`, opens a **quick tunnel** (free, no account), **verifies that the public URL really opens the UI through Cloudflare** and only then prints the banner with `https://<random-words>.trycloudflare.com` — open it in any browser; the same full UI |
| Headless server / SSH / RunPod | prints the `ssh -L 7860:127.0.0.1:7860 <user>@<host>` command, the RunPod proxy URL if `RUNPOD_POD_ID` is set, and `duborchestra ui --tunnel cloudflared` |
| Docker | same as a desktop inside the container — publish `7860:7860` |

- **Fallbacks on Kaggle/Colab:** if the tunnel cannot be opened (download blocked, timeout) **or the
  `trycloudflare.com` URL stays on Cloudflare "Error 1033 / Argo Tunnel error"** (cloudflared printed a link but
  the connector never registered), DubOrchestra prints the last `cloudflared:` log lines, closes the non-blocking
  server and relaunches with a **Gradio share link**; if that fails too it prints the headless hint. The UI keeps
  running on the host either way.
- **The tunnel is watched while the cell runs:** if cloudflared dies (killed, network drop), DubOrchestra starts
  it again and prints a **new** link banner (up to 3 times), instead of leaving a dead link on screen.
- **Tunnel transport & verification:** cloudflared is started with `--protocol http2` (TCP only, no QUIC/UDP)
  because UDP is throttled/blocked on some hosts (Kaggle) where QUIC never registers the tunnel. The printed
  `*.trycloudflare.com` link is verified end to end before the banner appears: when the container's own DNS
  cannot resolve the fresh hostname, the name is resolved through **public DNS-over-HTTPS** (1.1.1.1 / 8.8.8.8,
  addressed by IP) and fetched from that IP with SNI = hostname. A hostname that public DNS does not know yet
  (the browser would show `DNS_PROBE_FINISHED_NXDOMAIN`), or that answers Cloudflare "Error 1033", is rejected
  — cloudflared's `Registered tunnel connection` log line alone is not trusted — and the UI falls back to the
  Gradio share link instead of printing a dead URL.
- **Keep the cell/terminal running** while you use a tunnel or Colab-proxy UI — the link is a child process and
  dies when you stop it. The quick-tunnel URL is random per run and **public**: anyone with the link can open the
  UI until you stop it.
- **Controls:** `ui.tunnel: auto` (default) `| off | cloudflared | share`; env `DUBORCHESTRA_TUNNEL` overrides
  the config key; `duborchestra ui --tunnel …` overrides both; `ui.share: true` / `--share` = Gradio share link.
  `off` means: browser on a desktop, Colab proxy on Colab, SSH hint elsewhere.

The UI flow is the same as HeyGen dubbing:

1. **Upload video** (drag & drop box) — **or paste a YouTube link** into the "…or paste a YouTube link" field and press **Import link** (YouTube only, see "YouTube link import" below).
2. **Video language** — defaults to **Auto (detect language)**: Whisper detects the source language and the console prints it (e.g. `detected language: tr (98% confidence)`). Pick a language from the dropdown to force one.
3. **Dub language** — any of the 32 dub languages (30 voice-cloned + Bengali and Urdu draft voices), alphabetical.
4. **Remove background sound** toggle — ON keeps only the dubbed voices (`render.bed: none`); OFF (default) keeps the music / sound-effects bed under the dub (`render.bed: separated`: Demucs vocal separation, so the original voices are separated out and never play under the dub; the bed follows every shot's retime).
5. **Subtitles** — `None` (default), `English`, `Original language` or `Dub language`.
   - **SRT file** toggle: **ON** = subtitles come as a separate `dub.srt` file, **not** burned into the video (`subtitles.burn: false`); **OFF** = subtitles are burned into the video Netflix-style (`subtitles.burn: true`) — pick a preset (`Netflix`, `Classic yellow`, `Bold`, `Minimal`) and fine-tune font, text colour, outline colour, outline width, shadow and size (authored at 1080p, auto-scaled to the short side of the video). The default subtitle font is **Arial** (clean, official-looking sans; `subtitles.font: "Arial"`); on a Linux box without Arial (Colab, Kaggle) DubOrchestra burns with the installed metric-compatible **Liberation Sans** instead (then Helvetica / DejaVu Sans / Noto Sans), so the text keeps the same shape. Gotham is a commercial font and is not bundled — if it is installed on your PC you can pick it (or any installed family) in the font box. **Subtitle position** defaults to **3/4 height (reels)** — three-quarters down the frame, clear of the reel/Shorts bottom UI; switch it to Bottom / Middle / Top if you want another spot.
   - `English` subtitles translate to English even when the dub language is not English (a second translation pass into `translation_en`; costs nothing when another subtitle choice is active). If the source is already English it reuses the transcript; if the dub language is English it reuses the dub translation.
   - While **Subtitles = None**, the SRT toggle and all style controls stay visible but are **greyed out / unclickable**.
   - `dub.srt` always matches the chosen subtitle language; with `None` it stays the default dub-language SRT of every line.
6. **Start dubbing** — a terminal-style console streams the pipeline live (`[3/9] run asr`, detected language, speakers auto-detected, background/subtitle lines, …) with a stage status line. Long videos show `[chunk 2/5] …` for each piece, then `[stitch] joining 5 piece(s) …`.
7. When it finishes, the dubbed video, SRT and timing report appear below.

Speaker count is always auto-detected (`diarize.num_speakers: null`); there is no speakers option. Any video length works: long videos are auto-chunked and stitched (see "Any duration" above), short ones run in a single pass. Each job is cached under `work/job_<timestamp>/` and runs as its own `duborchestra run` process (`job_config.yaml` is written there), so the update check + dependency install happen before the job starts, never during it, and the next job always picks up the newest code.

### YouTube link import (YouTube only)

Next to the upload box there is a **"…or paste a YouTube link"** field + **Import link** button.

- **YouTube only:** `youtube.com`, `m.youtube.com`, `music.youtube.com`, `youtu.be`, `youtube-nocookie.com` — watch, shorts, live, embed links. **Facebook, Instagram, TikTok, X, Vimeo and every other site are rejected** before anything is downloaded. One video per link: playlists, channels and live streams are rejected.
- **Engine:** [yt-dlp](https://github.com/yt-dlp/yt-dlp) — open-source, local, no API key. Auto-installed before the first import; if a download fails it is updated (`pip install -U yt-dlp`) and retried once, because sites change.
- **Quality:** the best YouTube serves for that video (`bv*+ba/b`, sorted `res,fps,vcodec:h264,ext:mp4:m4a` = top resolution/fps, H.264 + AAC preferred, merged to mp4 with ffmpeg) — 1080p if that is the top, 1440p/2160p if offered, vertical Shorts stay vertical, fps kept. `import.max_height: 0` = no cap; set e.g. `1080` to cap huge 4K sources.
- **Browser-playable mp4:** the preview in the UI is a browser `<video>`, which only plays H.264/AV1 in mp4. If YouTube serves a format a browser cannot play (VP9-in-mp4, HEVC), `fetch` converts it to H.264/AAC right there in the import subprocess, with progress lines in the console (`[fetch] converting for the preview ... 12s`), instead of letting the UI server re-encode it in-process (which froze the page and dropped the tunnel / Colab tab). A cached import saved before this fix is converted on the next import of the same link.
- **Flow:** the download runs as `duborchestra fetch <url>` in a subprocess, streams into the console, then fills the video preview — pick options and press Start dubbing as usual. Cached at `<workdir>/imports/<video_id>/source.mp4` (re-importing the same link reuses it; `--force` re-downloads). The import subprocess installs **yt-dlp only** — no GPU probing, no torch/CUDA/llama.cpp installs into the environment of the running UI.
- **On Kaggle, do not use the YouTube link — upload the video file instead (mostly advised).** YouTube often refuses datacenter IPs with *"Sign in to confirm you're not a bot"*; the UI shows that warning on Kaggle and the file-upload route is the reliable one. On a home PC the link works. Same advice for Colab.
- Errors are translated into plain words in the UI: bot check, private video, age-restricted, members-only, live stream, geo-blocked, unavailable, network error.

```bash
duborchestra fetch "https://www.youtube.com/watch?v=…" --config config.yaml   # CLI equivalent
```

### Output keeps the input's shape

No stage scales, crops or pads the picture — whatever geometry goes in comes out:

| Input | Dubbed output |
|---|---|
| Vertical 1080×1920 (Shorts / Reels / phone) | **1080×1920**, 9:16 |
| Horizontal 1920×1080 | **1920×1080**, 16:9 |
| Phone clip stored landscape with rotation metadata | **upright**, rotation applied, dimensions swapped |
| 1280×720 / 720×1280 | **1280×720** / **720×1280** |
| 30 / 29.97 / 60 fps | same fps (`render.fps: null` = keep source) |

- `probe()` reads the display matrix, so the reported size and the subtitle canvas are the real upright frame; subtitle sizes scale with the **short side** (`min(w, h) / 1080`), so a vertical video gets the same text proportion as a horizontal one.
- Odd widths/heights are rounded down 1 px to an even number (H.264 requirement); anamorphic pixel aspect ratios are kept.
- Container is always `.mp4` (H.264 yuv420p + AAC 48 kHz mono) — geometry is preserved, the codec is normalised for compatibility.
- HDR / 10-bit sources are converted to 8-bit SDR without tone mapping — colours may look slightly flatter.
- 4K sources stay 4K: correct, but slow to re-encode (hours for a long video on 4 vCPUs) — `import.max_height` caps imports if needed.

### Quick draft without a GPU

```yaml
tts:
  backend: edge            # CPU, free, no voice cloning (hi-IN-SwaraNeural / hi-IN-MadhurNeural)
```

## Maya 2 Native — permissive Hindi / Bengali voice clone (`tts.backend: maya`)

The strongest open voice model for Hindi and Bengali is also **permissive** (Apache-2.0, weights and
inference code): **Maya 2 Native** (2.5B, 24 kHz, Oct 2026, 12 languages: Assamese, Bengali, English,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu). It has **20 built-in
voices** and **zero-shot cloning** from a reference clip + transcript (cross-lingual), streams, and
carries **no audio watermark**. Maya is the only clone-capable model for Bengali. It does **not**
cover Urdu or Turkish. Needs Linux + NVIDIA GPU (~7.7 GB steady / 9.2 GB peak, 12 GB+ card — fits
Kaggle T4 16 GB); the `maya3` package is installed from GitHub on first use.

```yaml
tts:
  backend: auto        # auto: Maya for bn/as/gu/kn/ml/mr/or/pa/ta/te on 12 GB+ NVIDIA, VoxCPM2 for its 30 languages
  # backend: maya      # force Maya for Hindi too (A/B against VoxCPM2); explicit maya is always honoured
  maya_voice: null     # null = clone each speaker from its reference clip; or a built-in voice, e.g. "Ahana", "Abhay", "Nivedita"
```

On a 12 GB+ NVIDIA GPU (e.g. Kaggle T4 16 GB) `auto` picks Maya for the 10 Maya-only languages
(Bengali, Assamese, Gujarati, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu) — a cloned
voice where there was only an Edge draft before. Hindi stays VoxCPM2 by default; run the same job once
with `voxcpm` and once with `maya` to compare — everything else (translation, timing, bed, loudness,
lip-sync) is identical, so the voice is the only variable. If Maya cannot start (no NVIDIA / OOM) the
job falls back to Edge draft (`tts.fallback_to_edge`). Assamese, Odia and Punjabi have no Edge voice:
without Maya (or MMS in student mode) the TTS stage fails with a clear message instead of speaking
the wrong language.

## Translation — meaning + feel, not word-for-word (dubbing style)

`translate.style: natural` (default) translates in **two passes** with the local Hy-MT3 model:

1. **Draft** — a faithful translation that fits each line's time slot, written for speech (numbers as
   words, no symbols), told to translate the *meaning, feeling and intent* — idioms to the closest
   target-language equivalent, everyday spoken language of podcasts/reels, not textbook phrasing.
2. **Dubbing adaptation** — a native-scriptwriter pass: every draft is rewritten with its source line,
   neighbouring context and speaker info in the prompt, so it sounds like the speaker originally said
   it in the dub language while keeping the exact meaning, tone, humour and emphasis (no added or
   dropped facts). Over-budget lines then get one "say it shorter" pass.

`translate.style: literal` skips pass 2 (old single-pass behaviour). Shape the tone with:

```yaml
translate:
  style: natural
  brief: "tech podcast, two friends, casual Hinglish, funny and fast; audience: Indian students"
  speaker_style:
    S0: "female host, warm and playful, uses 'yaar' and 'toh'"
    S1: "male guest, polite, uses 'aap'"
  speaker_genders: {S0: female, S1: male}   # correct verb/adjective gender per speaker
  glossary: {"Beşiktaş": "बेसिक्टाश"}       # names/terms kept exact in both passes
```

The UI has a **Translation style** dropdown and a **Story / tone brief** box for the same keys.
English subtitles (`subtitles.language: english`) still use their own plain pass and are not adapted.

## Lip-sync — face/mouth sync on real GPU cards (6 / 8 / 12 / 16 / 24 GB)

`lipsync.enabled: true` (UI switch **Lip-sync (re-render the mouth)**, CLI `--lipsync`, or config) turns on
mouth re-rendering. With `lipsync.backend: auto` (default) DubOrchestra picks the engine from the GPU's
VRAM and the checkout it finds — you never hand-write an engine command line:

| GPU / VRAM tier | Engine picked by `auto` | Notes |
|---|---|---|
| **6 GB** (RTX 2060, RTX 3060 Laptop, RTX 4050…) | **MuseTalk 1.5** fp16, batch 4 | official min 4 GB, measured peak ~6.8–7.5 GB fp16 → close other GPU apps; the only engine that fits 6 GB |
| **8 GB** (RTX 3060 Ti / 4060, RTX 3070 Laptop…) | **MuseTalk 1.5** fp16, batch 8 | or force `lipsync.backend: latentsync` (1.5 + `--enable_deepcache`, 8 GB min, ~6.5 GB measured) |
| **12 GB** (RTX 3060, RTX 4070, RTX A4000…) | **MuseTalk 1.5** (preferred) | LatentSync 1.5 fits too (`backend: latentsync`) — sharper 256 px, slower |
| **16 GB** (Tesla T4, V100 16 GB, RTX 4060 Ti 16 GB…) | **MuseTalk 1.5** | LatentSync 1.6 needs ~18 GB → use 1.5, or stay on MuseTalk |
| **24 GB** (L4, A10, RTX 3090 / 4090, A5000…) | **LatentSync 1.6** (512 px) | falls back to MuseTalk when only MuseTalk is installed |
| CPU / Apple Silicon / 2–4 GB cards | none — `auto` logs/QA-records exactly why | both engines are CUDA-only; `lipsync.command` can still force any tool |

### One command: `duborchestra lipsync-setup`

```bash
duborchestra lipsync-setup                    # MuseTalk 1.5 into <home>/engines/MuseTalk (its own Python 3.10 venv)
duborchestra lipsync-setup --dir /kaggle/temp/engines   # on Kaggle: keep the ~12 GB off the 20 GB working quota
duborchestra lipsync-setup --check            # verify an existing install (weights + venv + imports), no downloads
```

It clones MuseTalk, creates an isolated venv with `uv` (or a local `python3.10`), installs
torch 2.0.1+cu118 + the inference packages + the OpenMMLab pose stack (`mmengine`, `mmcv 2.0.1`,
`mmdet 3.1.0`, `mmpose 1.1.0`) **into that venv only** (DubOrchestra's own environment is untouched),
downloads the weights from Hugging Face / pytorch.org / Google Drive (skipping what is already there),
checks the imports, and writes `lipsync.repo_dir` + `lipsync.python` into `config.yaml`. Every step is
resumable.

**The one-line setup runs it for you.** On every `ui` / `run` launch — on Kaggle, Colab and any local
machine with a CUDA GPU — the quickstart line checks whether the engine the GPU plan picked (MuseTalk 1.5
on 6–16 GB cards) is ready, and if not runs `lipsync-setup` by itself before the UI opens: into
`/kaggle/temp/engines` on Kaggle (keeps the ~12 GB off the 20 GB working quota), `/content/engines` on
Colab, `<home>/engines` locally, then saves `lipsync.repo_dir` + `lipsync.python`. There is no second
notebook cell to run — tick **Lip-sync (re-render the mouth)** and it works. A failed install is logged
and never stops the launch (the dub keeps the plain video and the QA warning says why). Turn it off with
`lipsync.auto_setup: false` in `config.yaml` or `DUBORCHESTRA_AUTO_LIPSYNC=0` (e.g.
`%env DUBORCHESTRA_AUTO_LIPSYNC=0` in a notebook before the cell). `/kaggle/temp` (and `/content`) is
wiped when a session restarts, so on notebook hosts the engine is set up again each new session
(~3–5 min); on a local machine it is one-time. A custom `lipsync.command`, `lipsync.backend: off` or
`latentsync`, or no CUDA GPU, skip the automatic install.

If lip-sync was ticked but no engine is installed, the job keeps the plain video and the QA warning
says exactly what is missing (e.g. `no lip-sync engine installed - run duborchestra lipsync-setup …`).

Manual install (equivalent; each engine keeps its own venv; point `lipsync.python` at that venv's python):

```bash
# MuseTalk 1.5 (MIT, 6–16 GB cards; Python 3.10, torch 2.0.1+cu118, ~5 GB weights)
git clone https://github.com/TMElyralab/MuseTalk && cd MuseTalk
pip install -r requirements.txt && sh download_weights.sh

# LatentSync (Apache-2.0 code; 1.5 = 8 GB with DeepCache, 1.6 = 18 GB)
git clone https://github.com/bytedance/LatentSync && cd LatentSync
source setup_env.sh          # Python 3.10.13 venv + checkpoints/latentsync_unet.pt + whisper/tiny.pt
```

```yaml
lipsync:
  enabled: true
  backend: auto              # auto | musetalk | latentsync | off
  repo_dir: /path/to/MuseTalk   # the checkout (or a folder holding MuseTalk/ and LatentSync/)
  python: /path/to/MuseTalk/venv/bin/python   # "" = the interpreter running DubOrchestra
  # model: auto              # MuseTalk: v15 / v1 · LatentSync: 1.5 / 1.6 (auto: 1.6 only at >= 18 GB)
  # batch_size: 0            # MuseTalk: 0 = auto (4 below 8 GB, 8 above)
  # deepcache: true          # LatentSync --enable_deepcache (needed for 8 GB)
  # steps: 20, guidance_scale: 1.5   # LatentSync quality knobs
```

What happens in a job: `render` runs lip-sync on the muxed video **before** subtitles are burned in;
for the built-in engines DubOrchestra writes `lipsync_plan.json` + the engine's inference YAML, runs
`python -m scripts.inference ...` with the checkout as working directory, then re-muxes the engine's raw
video with the **dub audio mix** (so the delivered mp4 always carries the exact dub track, even if the
engine's own muxing dropped or trimmed audio). Any failure — repo not found, weights missing, engine exit
code, no output file (MuseTalk catches per-task errors and exits 0), remux error — keeps the plain video
and records the reason in QA (`lipsync.reason` + warning). `duborchestra doctor` prints the chosen engine
and why; `lipsync.model`, `batch_size`, `parsing_mode` (jaw|face), `extra_margin`, `steps`,
`guidance_scale`, `deepcache` are the engine knobs.

Honest notes: MuseTalk weights are MIT and the project's Commercial Use FAQ allows commercial use;
LatentSync code is Apache-2.0 but the authors do not state commercial terms for the weights — for paid
client work prefer MuseTalk (or check with the authors). MuseTalk outputs a 256 px face crop at the
source fps and is real-time on a T4/L4-class card; LatentSync 1.6 is sharper (512 px) but slow (20
diffusion steps per chunk) — on a 24 GB cloud card expect several minutes per reel. Both engines handle
one visible face per shot well; multi-face scenes still need the `{plan}` hand-off / a custom tool.

## Student mode (`models.license: any`)

By default DubOrchestra only uses **permissive** weights (MIT / Apache-2.0 / OpenMDW-1.1). Students and
hobbyists can flip one switch to also use open weights that carry **non-commercial** terms:

```yaml
models:
  license: any        # "permissive" (default) | "any" (student mode)
```

```bash
duborchestra models   # the whole registry: stage, license, role, languages, VRAM, notes; (!) marks non-commercial
```

What student mode turns on (each one still falls back cleanly if the package is not installed):

- **XTTS-v2 clone** (`tts.backend: xtts`, CPML, 17 languages incl. Hindi/Turkish/Arabic + Czech/Hungarian, 24 kHz, ~1.9 GB):
  auto-selected on GPUs with ≥ 3 GB VRAM and on CPU PCs with ≥ 6 GB RAM when the permissive clones do not
  fit — and for `cs` / `hu`, which only XTTS clones. Zero-shot from the same clean reference clips; first
  run needs the Coqui TOS consent (`COQUI_TOS_AGREED=1`). Install: `coqui-tts`.
- **MMS-TTS open draft voice** (`tts.backend: mms`, CC-BY-NC, VITS on CPU, no cloning): local draft voice
  for Urdu (`facebook/mms-tts-urd-script_arabic`) and the whole Indian fleet — `as` (`mms-tts-asm`), `bn`
  (`mms-tts-ben`), `gu`, `kn`, `ml`, `mr`, `or` (`mms-tts-ory`), `pa` (`mms-tts-pan`), `ta`, `te`, `hi`,
  `tr`. Auto-selected for Urdu, and for Assamese / Odia / Punjabi when Maya does not fit (Edge has no
  voices for those three). Keeps the job 100 % local — no Microsoft Edge cloud call. Single voice,
  robotic compared to Edge, meant as a draft.
- **DeepFilterNet3 reference denoise** (`tts.denoise_refs: auto | true | off`, MIT, CPU): cleans the
  voice-reference clips before cloning (`auto` = when `deepfilternet` is installed, `true` = auto-install).
- **Mel-Band RoFormer separator** (`render.bed_separator: roformer | auto`, via `audio-separator`):
  vocals SDR ~12.9 vs ~8.4 Demucs → cleaner music bed and cleaner clone references; any failure falls
  back to Demucs. `auto` uses it when `audio-separator` is installed.
- **Translation context + speaker gender** (always on): `translate.context_lines: 1` passes the
  neighbouring source lines to the prompt as meaning-only context; `translate.speaker_genders: {S0: female,
  S1: male}` makes the translator use the right grammatical gender per speaker.
- **Lip-sync plan file** (always on): `lipsync.command` gets a new `{plan}` placeholder → path of
  `lipsync_plan.json` (shots with orig/new times + speed, dub lines with speaker and new times), so a
  tool like MuseTalk/LatentSync/InfiniteTalk can crop the active speaker per shot.

> **License note:** XTTS-v2 (CPML) and MMS-TTS (CC-BY-NC 4.0) are **non-commercial**. Student mode is
> meant for learning, research, demos and personal projects. For paid client work keep
> `license: permissive` (or use student mode only for an internal draft and deliver the permissive chain).
> Registry candidates not wired yet: Maya 2 Native (Apache-2.0 — good next target), OpenAudio S1-mini,
> F5-TTS, Tower+, NLLB, InfiniteTalk, Resemble Enhance. Details in `docs/BLUEPRINT.md` §14.

## Config highlights (`config.example.yaml`)

| Key | Meaning |
|---|---|
| `models.license` | `permissive` (default: MIT / Apache-2.0 / OpenMDW-1.1 only) \| `any` (student mode: also non-commercial open weights — XTTS-v2 clone, MMS-TTS draft voice) |
| `source_lang` / `target_lang` | ISO codes, e.g. `tr` → `hi`; `source_lang: auto` lets Whisper detect the language |
| `device` | `auto` (default) \| `cuda` \| `xpu` \| `mps` \| `cpu` — auto = the PyTorch device the detected GPU build supports, else CPU |
| `hardware.min_vram_asr_fp16_gb` / `min_vram_diarize_gb` / `min_vram_clone_gb` | per-stage memory thresholds: ASR float16 (4.0), diarize on GPU (3.0), VoxCPM2 clone on the card (7.5) |
| `hardware.min_ram_clone_gb` | system RAM needed to run the VoxCPM2 clone on the CPU when the GPU is below `min_vram_clone_gb` (12.0) |
| `hardware.min_vram_gpu_gb` | below this VRAM a GPU is not worth the automatic ~2.5 GB PyTorch download (3.0) |
| `hardware.llm_layers` / `llm_layer_gb` / `llm_reserve_gb` / `llm_kv_gb` / `llm_min_layers` | partial translator offload: 28 blocks × 0.185 GB, 1.5 GB reserve, 1.2 GB KV cache for full fit, min 4 blocks |
| `deps.auto_install` / `auto_gpu_torch` | auto pip-install missing stage packages / the vendor PyTorch wheel before a job (both `true`; opt out with `DUBORCHESTRA_NO_INSTALL=1`) |
| `update.mode` / `channel` / `interval_hours` | guarded auto-update before every job: `auto` (default) \| `notify` \| `off`; `stable` \| `main`; throttle (24 h); never while a job runs |
| `diarize.backend` | `auto` (default) → **NVIDIA Nemotron 3 Diarization** (token-free ONNX, up to 8 speakers) with automatic fallback to **pyannote community-1** when a free HF token is set and then to token-free **sherpa-onnx**; `nemotron` forces Nemotron (installs only token-free packages); `pyannote` forces pyannote (+ sherpa fallback); `sherpa` forces sherpa |
| `diarize.hf_token` | optional token in config (prefer the UI box / `duborchestra token` / `HF_TOKEN` env; the UI never writes it into job files) |
| `diarize.nemotron_model_dir` / `nemotron_threshold` / `nemotron_threads` | default backend: model cache dir (`~/.duborchestra/models/nemotron3`, SHA-256-pinned `model.onnx` + `model.onnx_data`), speech/silence probability threshold 0.5, ONNX Runtime threads 4 |
| `diarize.num_speakers` | always auto-detected (`null`); set 2 or 3 only if auto gets it wrong |
| `diarize.sherpa_embedding` / `sherpa_threshold` | token-free backend: embedding model `nemo_en_titanet_small` (default) or `3dspeaker_eres2net_zh_en`; clustering distance threshold 0.5 (lower → more speakers) |
| `diarize.sherpa_min_duration_on` / `sherpa_min_duration_off` / `sherpa_threads` | speech segment cleanup: drop segments < 0.3 s, merge gaps < 1.0 s (sentence pauses), ONNX threads (4) |
| `diarize.sherpa_model_dir` / `sherpa_seg_model` / `sherpa_embed_model` | model cache dir (`~/.duborchestra/models/sherpa`) and optional local ONNX path overrides |
| `asr.device` / `diarize.device` | `auto` (default) — ASR: `cuda` on NVIDIA CUDA else `cpu`; diarize: the PyTorch device when memory allows else `cpu` |
| `translate.chars_per_sec` | narration pace used for the char budget (15 for Hindi) |
| `translate.glossary` | names/terms to keep exact |
| `translate.context_lines` / `speaker_genders` | `1` = neighbouring source lines given to the prompt as meaning-only context (`0` = off); optional per-speaker gender map, e.g. `{S0: female, S1: male}`, for correct grammatical gender in Hindi/Turkish/Arabic |
| `translate.style` | `natural` (default): faithful draft + dubbing adaptation pass (rewrites the draft so it sounds originally said in the dub language — meaning, feeling, idioms and tone kept, not word-for-word) \| `literal`: draft only |
| `translate.brief` / `speaker_style` | optional dubbing brief (show, hosts, audience, vibe) and per-speaker style notes, e.g. `{S0: "female host, playful, uses 'yaar'", S1: "male guest, polite, uses 'aap'"}` — both passes use them |
| `translate.n_gpu_layers` | `auto` (default) → `-1` if all blocks + KV cache fit, else the number of blocks that fit, else `0` (CPU) |
| `asr.compute_type` | `auto` (default) → `float16` on CUDA, `int8_float16` below 4 GB VRAM, `int8` on CPU |
| `tts.backend` / `fallback_to_edge` | `auto` (default — the **voice fleet** by target language: `voxcpm` clone on the GPU when VRAM ≥ 7.5 GB for its 30 languages → `chatterbox` on 5–7.5 GB cards → `voxcpm` on the CPU in system RAM when RAM ≥ 12 GB → `maya` clone for `bn as gu kn ml mr or pa ta te` on a 12 GB+ NVIDIA GPU → `xtts` on small GPUs / CPU and `mms` for `ur` + Indic in student mode → `edge` draft) \| `voxcpm` \| `chatterbox` \| `maya` \| `xtts` \| `mms` \| `edge`; clone failure on GPU → CPU/RAM retry → edge; a target with no voice on this machine (e.g. `as` without Maya/MMS) fails with a clear message |
| `tts.maya_model` / `maya_voice` | Maya 2 Native (Apache-2.0, 2.5B, 24 kHz, 12 languages incl. Hindi + Bengali; auto for the 10 Maya-only languages on 12 GB+ NVIDIA, explicit for Hindi): repo id `maya-research/maya2-native`; `maya_voice: null` = clone each speaker from its reference clip, or a built-in voice name (`Ahana`, `Abhay`, `Nivedita`, … 20 voices) |
| `tts.chatterbox_model` / `exaggeration` / `cfg_weight` | low-VRAM clone (MIT, 0.5B, 23 languages incl. Hindi, ~2–4 GB): repo id (`ResembleAI/chatterbox`), expressiveness 0.5 (0 = flat, 1 = dramatic), pacing hint 0.5 (lower = slower) |
| `tts.xtts_model` / `mms_model` | student-mode backends: XTTS-v2 model id (`tts_models/multilingual/multi-dataset/xtts_v2`, CPML) and optional MMS-TTS repo override (`null` → `facebook/mms-tts-*` for ur, bn, hi, tr + as, gu, kn, ml, mr, or, pa, ta, te, CC-BY-NC) |
| `tts.denoise_refs` | `auto` (default: DeepFilterNet3-denoise the clean reference clips when `deepfilternet` is installed) \| `true` (auto-install it) \| `off` |
| `tts.trim_silence` / `silence_trim_db` / `silence_pad_head` / `silence_pad_tail` | default `true`: trim leading/trailing silence from every TTS line (threshold −40 dB relative to the clip peak, keeping 0.04 s lead / 0.08 s tail) so the first syllable lands on the line start instead of arriving late |
| `tts.device` / `cpu_clone` | `auto` (GPU for the clone) \| `cpu` (force the clone into system RAM, e.g. CPU-only PC with ≥ 12 GB RAM); `cpu_clone: true` = small-GPU RAM fallback on, `false` = Edge draft instead |
| `tts.edge_voices_by_lang` | optional per-language draft-voice override, e.g. `{ur: ["ur-PK-UzmaNeural", "ur-PK-AsadNeural"]}`; built-in locale voices exist for all 32 dub languages (`tts.edge_voices` is only the fallback) |
| `timing.max_audio_stretch` | default 0.10 (+10% speech speed-up before the picture bends) |
| `timing.min_video_speed` / `max_video_speed` | default 0.94 / 1.08 — natural band without lip-sync; slower/faster shots are flagged in QA (`slow_shots`, `fast_shots`, `needs_rewrite`) instead of silently slowing the reel. The picture is retimed **piecewise at every line start** (a 4 s shot with an overflowing line is split into "normal" + "slowed under that line" segments), so each line's audio starts exactly when its speaker's mouth starts in the retimed video — a single uniform speed per shot used to put later lines late by the full ripple |
| `timing.lipsync_min_video_speed` / `lipsync_max_video_speed` | 0.88 / 1.12 — the wider band used when `lipsync.enabled` is true (the mouth is re-rendered) |
| `render.duck_db` | sidechain ducking of the bed under each dub line, dB (6.0; 0 = off) |
| `render.loudnorm` / `loudness_lufs` / `true_peak_db` | two-pass EBU R128 loudness normalisation of the final mix (on, −14 LUFS, −1.5 dBTP; −16 podcast, −23 broadcast) |
| `lipsync.enabled` / `backend` / `repo_dir` / `python` | optional lip-sync step (off by default). `backend`: `auto` (default — by VRAM: MuseTalk 1.5 on 6–16 GB, LatentSync 1.6 on 24 GB) \| `musetalk` \| `latentsync` \| `off`; `repo_dir`: the MuseTalk / LatentSync checkout (or a folder holding them; `""` = search cwd, project folder, home); `python`: the engine venv's python (`""` = current interpreter). A non-empty `command` always wins |
| `lipsync.auto_setup` | `true` — the one-line setup installs MuseTalk 1.5 automatically when the GPU plan picks it and no engine is ready yet (Kaggle `/kaggle/temp/engines`, Colab `/content/engines`, local `<home>/engines`); `DUBORCHESTRA_AUTO_LIPSYNC=0` (or `false`) skips the ~12 GB install; a custom `lipsync.command`, `backend: off` or `latentsync` also skip it |
| `lipsync.model` / `batch_size` / `float16` / `parsing_mode` / `extra_margin` | MuseTalk knobs: `model`: `auto` \| `v15` (1.5) \| `v1` (1.0); `batch_size`: `0` = auto (4 below 8 GB VRAM, 8 above); `float16: true` (`--use_float16`); `parsing_mode: jaw` (or `face`); `extra_margin: 10` (chin margin px) |
| `lipsync.steps` / `guidance_scale` / `deepcache` | LatentSync knobs: `steps: 20` (20–50), `guidance_scale: 1.5` (1.0–3.0), `deepcache: true` (`--enable_deepcache`, fits 1.5 into 8 GB); `model` `auto` \| `1.5` \| `1.6` |
| `lipsync.command` / `timeout` | custom argv template (wins over `backend` when non-empty) with `{video} {audio} {out} {workdir} {plan}` placeholders; `{plan}` = `lipsync_plan.json` (shots + dub lines with speaker and new timings); the tool writes the lip-synced mp4 to `{out}`; a failure keeps the plain video and is reported in QA (timeout 7200 s) |
| `render.bed` | `separated` (default: Demucs vocal separation — music/SFX only, original speech removed, per-shot retimed), `original` (original track as bed), `demucs` (alias of separated), `none` (voices only — the UI's "Remove background sound") |
| `tts.clean_refs` | default `true` — voice-reference clips for the VoxCPM clone are cut from the Demucs-isolated speech (`vocals_demucs.wav`) instead of the raw mix; any separation problem falls back to the raw audio. The reference transcript only uses the lines of that turn's speaker (no other host's words in the prompt) |
| `render.bed_model` / `bed_device` | `auto` → `htdemucs_ft` on a CUDA GPU, `htdemucs` on CPU; or a Demucs model name; device `auto` \| `cpu` \| `cuda` |
| `render.bed_separator` / `roformer_model` | `demucs` (default) \| `roformer` (Mel-Band RoFormer via `audio-separator`, vocals SDR ~12.9 vs ~8.4) \| `auto` (roformer when installed, else Demucs); model filename default `model_mel_band_roformer_ep_317_sdr_12.9755.ckpt` |
| `render.bed_volume` | bed gain under the dub (0.45) |
| `chunk.enabled` | default `true` — videos longer than `chunk.max_seconds` are cut after sentences (at pauses), dubbed per piece and stitched (`--no-chunk` disables) |
| `chunk.min_seconds` / `max_seconds` | the cut window: **5–6 min** — no cut before 300 s into a piece, a cut is placed by 360 s (at a pause); videos up to 360 s run single pass |
| `chunk.target_seconds` | preferred cut time inside the window (330 s) — breaks ties between pauses of equal length |
| `chunk.hard_max_seconds` / `sentence_pause_seconds` | if the window holds no sentence-length pause (≥ 0.6 s), keep looking for one up to 480 s before falling back |
| `chunk.min_tail_seconds` | a leftover shorter than 45 s is absorbed into the last piece instead of becoming a stub piece |
| `chunk.silence_db` / `silence_seconds` | a pause = quieter than −35 dB for at least 0.35 s (ffmpeg silencedetect) |
| `chunk.cut_crf` | x264 quality of the cut piece files (14) |
| `chunk.speaker_bank` / `speaker_match_threshold` | `true` — same person = same voice across pieces (speaker-embedding cosine ≥ 0.70: pyannote/embedding with a HF token, else the token-free sherpa-onnx TitaNet embedding; TitaNet measured: same voice 0.82–0.93, different voices 0.13–0.26) |
| `import.max_height` | YouTube import resolution cap: `0` (default) = highest YouTube serves, never downscaled; e.g. `1080` caps 4K sources. Orientation / aspect ratio / fps are always kept as-is |
| `ui.port` / `inbrowser` | local UI port (7860) and whether to open the browser tab on a desktop |
| `ui.tunnel` | how the UI is exposed: `auto` (default: browser locally, Colab proxy, cloudflared tunnel on Kaggle, SSH hint on headless) \| `off` \| `cloudflared` \| `share`; env `DUBORCHESTRA_TUNNEL` overrides |
| `ui.share` | `true` = Gradio share link (public) |
| `ui.allowed_paths` | extra folders Gradio may serve result files from (the job workdir is always allowed, so `final.mp4`/`dub.srt` can be returned even when the workdir is outside cwd/tmp, e.g. `/kaggle/temp/work` on Kaggle) |
| `subtitles.language` | `none` (default), `english`, `target` (dub language) or `source` (original language) |
| `subtitles.burn` | `true` (default) = subtitles burned into the video; `false` = delivered as `dub.srt` only, not burned in (the UI's "SRT file" toggle) |
| `subtitles.font` / `font_size` / `primary_color` / `outline_color` / `outline` / `shadow` / `margin_v` | burned-in subtitle style (Netflix-style default: bold white, black outline 3, shadow 2; sizes at 1080p, scaled by the short side) |
| `subtitles.position` | where burned-in subtitles sit: `three_quarter` (default — the text block's bottom edge at **75% of the frame height**, so on vertical reels it sits above the TikTok/Reels/Shorts bottom UI instead of hiding under it), `bottom` (classic bottom-centre, `margin_v` px from the bottom), `middle`, `top` (`margin_v` px from the top), or any fraction of the height from the top (`0.72` / `"72%"`) |

## Project layout

```
duborchestra/
├── duborchestra/
│   ├── config.py        defaults + YAML merge
│   ├── hardware.py      GPU vendor/VRAM/compute-cap + torch/llama probes -> per-stage plan, partial offload, wheel_plan
│   ├── deps.py          auto-install missing stage packages / GPU PyTorch wheel / prebuilt llama.cpp wheel
│   ├── bootstrap.py     one-line setup: cloud secrets, ffmpeg, hardware-aware provisioning, PATH shim, argv mapping
│   ├── preflight.py     import check + clean self-heal of a half-upgraded preinstalled library (notebook hosts)
│   ├── update.py        guarded auto-update (git fast-forward + self-check + rollback) + job lock
│   ├── fetch.py         YouTube-only link import via yt-dlp (URL whitelist, quality pick preferring H.264/AAC, in-fetch VP9/HEVC → H.264 preview conversion with progress lines, plain-word errors)
│   ├── models.py        Word / AsrSegment / DiarTurn / Line
│   ├── languages.py     language coverage (VoxCPM2, XTTS-v2, MMS-TTS, Edge voices, draft-only targets)
│   ├── registry.py      license-tagged model registry: every candidate per stage, permissive vs non-commercial (`duborchestra models`)
│   ├── pipeline.py      stage runner with caching (9 stages)
│   ├── universal.py     UniversalDubber: any duration -> single pass or chunked pieces + speaker bank + stitch
│   ├── chunker.py       pause detection (ffmpeg silencedetect), sentence-aware chunk planning (5-6 min window), piece cutting
│   ├── speakers.py      SpeakerBank: cross-piece speaker identity (pyannote/embedding or token-free TitaNet) + reference clips
│   ├── nemotron_diarize.py  default diarizer: NVIDIA Nemotron 3 Diarization ONNX (token-free, SHA-256-pinned download, numpy mel front-end, streaming speaker cache)
│   ├── sherpa_diarize.py  token-free fallback diarization backend: sherpa-onnx ONNX models auto-download (GitHub releases) + TitaNet embeddings
│   ├── hftoken.py       Hugging Face token handling: lookup order (config -> env -> ~/.duborchestra/hf_token), mask, format check, live validation (whoami + pyannote community-1 terms), save/clear
│   ├── lipsync_setup.py one-command MuseTalk install (`lipsync-setup`): clone + isolated Python 3.10 venv (uv) + weights + config save
│   ├── cli.py           no-arg = UI; run [--no-chunk] / ui / update / doctor [--install-gpu] / lipsync-setup / stages / langs / models
│   ├── stages/          extract, shots, asr, diarize, segments, translate, tts, align, render, lipsync
│   ├── utils/           ffmpeg (incl. stitch_videos), srt, ass (subtitle styling), json, denoise (DeepFilterNet3)
│   └── ui/
│       ├── app.py       Gradio UI (HeyGen-style flow + live terminal console, one subprocess per job)
│       ├── hostenv.py   host detection (local / colab / kaggle / remote) -> exposure plan, SSH/RunPod hint
│       └── tunnel.py    cloudflared quick tunnel: download once, start, parse the public https URL
├── tests/
│   ├── test_core.py     40 unit tests (subtitle font default Arial + resolve_font installed-family fallback (Liberation Sans on Linux), timing solver (flags from translate/tts survive the solver, timing flags are recomputed, never inherited, tight 0.94–1.08× band without lip-sync vs 0.88–1.12× with lip-sync, slow/fast shot counters), translation shrink pass for over-budget lines + over_budget flag just past the budget, segments, prompt, srt, ass subtitles, routing, config defaults, malformed translation items, per-stage GPU memory release, a failed stage never leaves a cached artifact, ASR audio pre-decoded with ffmpeg so faster-whisper never hits PyAV)
│   ├── test_update_hardware.py  74 tests (per-stage hardware plans, torch version.py parsing for old `cuda = '…'` and new `cuda: Optional[str] = '…'` builds, runtime CUDA probe (a CUDA torch that cannot init the GPU falls back to CPU without reinstalling in a loop), CUDA-lib path/preload for the llama.cpp CUDA wheel probe (and CTranslate2/faster-whisper: `nvidia/*/lib` discovery, `libcublasLt` before `libcublas`, two-pass load), wheel plans, deps auto-install, job lock, guarded update, CLI defaults, UI auto-exposure, tunnel (URL parsed, verified through Cloudflare's edge, `--protocol http2`, Cloudflare Error 1033 / dead cloudflared rejected with the log tail, container-DNS failure resolved via public DNS-over-HTTPS + SNI fetch from the resolved IP, NXDOMAIN hostname rejected even when cloudflared logged a registered connection))
│   ├── test_fetch_format.py     28 tests (YouTube-only whitelist, yt-dlp command (`-S res,fps,vcodec:h264,ext:mp4:m4a`) + retry, error mapping, browser-playable mp4 (VP9/HEVC/opus detected, converted in place with libx264/aac, failure keeps the original, never raises, real ffmpeg VP9→H.264), fetch installs yt-dlp only (no hardware probe / torch install), rotation-aware probe, subtitle scale, UI import stream)
│   ├── test_languages_subtitles.py  84 tests (subtitle burn placement: 3/4 line default, bottom/middle/top/fraction, UI position mapping; language fleet: 43 dub languages = 30 VoxCPM2 + 10 Maya Indic + cs/hu + Urdu draft, `clone_capable`/`dub_coverage`, Edge voices per dub language (live-checked) and the 3 without Edge (as/or/pa), MMS repos for all 13, summary counts, alphabetical lists, hardware auto-routing per language (bn/Indic → maya on 12 GB+ NVIDIA, Maya needs NVIDIA, cs/hu → xtts in student mode, as → mms in student mode), TTS fail-closed when no voice exists for a target, Maya/MMS/XTTS guard fallbacks, client pairs es/de/it/fr/pt/pl/no → hi/en (Whisper + Hy-MT3 names + cloned voice on T4/6 GB/CPU), English subtitle second pass, translate robustness (Hy-MT3 plain-text prompt fallback when JSON is ignored, failed dub translation raises instead of dubbing the source text, llama.cpp chat -> plain completion fallback, same-as-source flag), pipeline fail-closed gates (source == target, TTS 0 lines, render without dubbed audio), render QA block (counts same-as-source / translate-failed lines), TTS fail-closed (a line without `translation` is never voiced with the source text; a cached wav is reused only while its text is unchanged; corrupt / partial wavs are rebuilt; reference clips are recut when the input changes; reference clips use the Demucs-isolated speech when available and fall back to the raw mix; the reference transcript only takes the turn speaker's lines; render QA warns when the finished video length differs from the dub timeline), VoxCPM build adaptation (a voxcpm build that rejects `seed` / `reference_wav_path` / `prompt_*` is learned once from TypeError, retried without the kwarg, `seed` becomes per-line RNG seeding; prompt-pair retry on other errors), SRT-file vs burn render modes, UI subtitle options, finished UI jobs copied to Downloads)
│   ├── test_universal.py        37 tests (5-6 min sentence-pause planning: longest pause wins, short breaths skipped, hard max, stub tail absorbed, hard-cut fallback; silence detection; real cut + stitch; SpeakerBank identity + degradation; speaker bank in segments/tts; UniversalDubber chunk/stitch/merged SRT/resume/force/partial-stage run; force or new input re-cuts pieces; --no-chunk)
│   ├── test_quickstart.py       97 tests (fetch-only bootstrap skips provision + heal, one-line setup: quickstart env/app-dir/zip fallback + reuse/venv/install skip/old-python guard, cwd-shadow-proof hand-over; bootstrap argv mapping, ffmpeg bootstrap (Windows zip + Linux tar.xz, exe names and machine follow the requested platform so it passes on Linux CI), cloud secrets, Kaggle/Colab no-GPU tips + UI GPU banner, UI launch passes the job workdir in Gradio allowed_paths so results outside cwd/tmp are servable, results copied to Downloads per host (Kaggle working dir / Colab / ~/Downloads, env override) + browser auto-download JS, persistent cloud cache (Kaggle working dir / Colab Drive, symlink guard, legacy-cache move incl. plain files across filesystems, user env wins, pip-cache cap, prune), provisioning stages, workdir/export per host, shim launcher only in a venv; fresh-interpreter restart whenever pip installed/upgraded a package in-process; import preflight + clean self-heal of a broken numpy/pandas/gradio on notebook hosts + private-venv fallback; prebuilt llama.cpp wheel matrix + fallback, load-probe self-heal of a broken CUDA wheel (logs the real import error), CPU wheel on small GPUs, minimum-version checks for preinstalled packages, cwd-safe child commands; DUBORCHESTRA_WORKDIR precedence)
│   ├── test_sherpa_diarize.py   33 tests (fallback sherpa-onnx diarization: backend resolution auto->nemotron / sherpa / pyannote, dependency specs, model download/extract/cache from GitHub releases with local overrides, diarize turn mapping + config wiring, TitaNet embedding normalisation, nemotron -> pyannote -> sherpa fallback chain in the diarize stage and in SpeakerBank embeddings)
│   ├── test_nemotron_diarize.py 32 tests (default Nemotron 3 backend: golden mel filterbank/logmel values, decode + speaker numbering, speaker cache, chunked inference contract, SHA-256-pinned model download, diarize() wiring, optional real-model test)
│   ├── test_blueprint_tiers.py  12 tests (blueprint hardware tiers: `cpu | 6g | 8g | 12g | 16g | 24g` buckets, a complete per-tier stage plan, plan matches the card (6 GB → Chatterbox, 12 GB → VoxCPM2, 24 GB → Hy-MT3-30B, lip-sync model per tier), `resolve()` reports tier + plan and `describe()` prints `tier=`, CPU tier keeps the RAM clone only when asked; Chatterbox backend with fake torch/chatterbox/soundfile modules: language id + exaggeration/cfg_weight + reference clip forwarded, older builds without style kwargs, positional `from_pretrained` fallback, device fallback without CUDA, `make_backend` dispatch, `chatterbox-tts` dependency specs)
│   ├── test_blueprint_audio.py  23 tests (ducking gain profile: unity in pauses, −6 dB under the line, 40 ms attack / 280 ms release ramps, overlaps take the deepest dip, lines without audio ignored; two-pass EBU R128 loudnorm on real ffmpeg: quiet tone lifted to the target, loud tone brought down under the −1.5 dBTP ceiling, silent / unreadable files untouched; build_audio: bed ducked only under the dub line, ducking off, loudness applied to the final mix and recorded in `info`; lip-sync adapter: placeholder template, disabled, no command, failing / missing tool, no output, successful output; end-to-end `run_render` QA on a 3 s test pattern: slow-motion shot + needs_rewrite warnings, lip-sync requested without a tool warned, lip-sync tool output replaces final.mp4, failure keeps the plain video)
│   ├── test_render_bed.py       22 tests (vocal-separated bed: Demucs separation + cache + fallbacks with fake torch/demucs (the bed is the sum of the non-vocal stems drums/bass/other; a ready-made `no_vocals` stem is used directly when a build provides one; a vocals-only result becomes mix − vocals; the vocals stem is also written for clean clone references; a failed separation drops the bed — the original voices are never mixed under the dub), atempo chains, per-shot bed retiming against a real ffmpeg retime vs the drifting global retime, slowed shot really stretches (ffmpeg `-t` before `-i`) and a sped-up shot really shortens; end-to-end solve -> retime -> mix -> mux: the reel is stretched to the dub timeline, final.mp4 as long as total_new)
│   ├── test_hftoken.py          24 tests (HF token flow: mask/format, save/load/clear in DUBORCHESTRA_HOME, 0600 file permissions, env beats file, live check (whoami + model terms), CLI `duborchestra token`, UI helpers: job env HF_TOKEN injection, status markdown, save_hf_token outcomes)
│   ├── test_student_mode.py     40 tests (student mode `models.license: any`: license-tagged registry + table, policy modes, student hardware plan (permissive unchanged; 4 GB GPU → xtts/cuda, CPU PC → xtts/cpu, 12 GB → voxcpm, 6 GB → chatterbox, 4 GB+16 RAM → voxcpm CPU-RAM, ur/bn → mms/cpu, ja → xtts), XTTS-v2 backend with fake torch/TTS (language code, zh→zh-cn, speaker_wav, device fallback), MMS-TTS backend with fake transformers/soundfile (repo per language, 16 kHz, override, unknown raises), run_tts guards (xtts/mms unsupported → edge), dependency specs, translation context lines + speaker gender prompt, DeepFilterNet3 reference denoise (cache, failure fallback, clean-refs wiring per backend), Mel-Band RoFormer separation (cache, vocals-only → mix−vocals, failure → Demucs, auto/demucs selection), lip-sync `{plan}` placeholder + `lipsync_plan.json` end-to-end in `run_render`)
│   ├── test_translation_dubbing.py  13 tests (dubbing-grade translation: natural style = draft + adaptation pass, literal skips it, draft prompt asks for meaning/feeling/idioms/everyday speech, brief + speaker_style in both passes, adaptation prompt carries source+draft+gender+glossary+context+budget, adaptation failure keeps the draft (batch -> single JSON -> plain line prompt), plain single-line fallback, over-budget adaptation gets one shrink pass and the over_budget flag follows the final text, English subtitles are not adapted, same-as-source flagged once, identity backend ignores style, config.example keys match defaults)
│   ├── test_lipsync_setup.py    27 tests (`duborchestra lipsync-setup`: fresh install = clone + uv venv py3.10 + torch 2.0.1+cu118 + inference requirements (no tensorflow/gradio) + mim mmengine/mmcv 2.0.1/mmdet 3.1.0/mmpose 1.1.0 + HF/pytorch.org weights + gdown face-parse + import check + marker; HF_ENDPOINT respected; resume skips checkout/venv/weights; git missing / clone / pip / mim / gdown / verify failures reported at the right step; no uv + no python3.10 hint; python3.10 venv fallback uses pip inside the venv; --check reports missing weights / venv / ok; config save keeps other keys, creates/replaces broken file; engines_root precedence; find_repo sees <home>/engines/MuseTalk; CLI setup/check/failure paths; parser flags; automatic one-line install: config/env switches, skipped without a CUDA GPU / custom command / backend off / latentsync, saves lipsync.repo_dir + python, Kaggle /kaggle/temp/engines + Colab /content/engines targets, ready engine reused + config completed, failure and crash reported without raising, real installer through auto_setup, bootstrap.main triggers it for ui/run only and survives a crash)
│   ├── test_asr_cuda.py    13 tests (ASR on CUDA: `asr.device: cuda` installs the CUDA 12 wheels when cublas 12 is absent (Colab cu13, a CUDA 13 toolkit on Windows) and preloads cudart / cublasLt / cublas 12 / cudnn 9 RTLD_LOCAL from `torch/lib` + `nvidia/*/lib|bin`, `libcublasLt` before `libcublas`, two passes for dependency order; CPU does not preload; no cublas 12 -> cpu/int8 without trying a CUDA model; a CUDA model-creation failure and a CUDA runtime failure (`Library libcublas.so.12 is not found or cannot be loaded`) both retry on cpu/int8 and keep the transcript; Pascal (compute 6.1, MX250) rejecting float16 / int8_float16 with ValueError -> cuda/int8_float32 on the same card, CPU only if that is rejected too; a CPU failure is not swallowed; `_cuda_lib_dirs` finds every `nvidia/*/lib` dir; preload never raises)
│   ├── test_colab_cuda13.py    15 tests (Colab CUDA 13 torch + a CUDA 13 toolkit on Windows: `cuda12_missing` reports libcublas/libcudart .so.12 missing on a cu13-only layout and satisfied once the cu12 files sit next to them; on Windows it looks for `cublas64_12.dll` / `cudart64_12.dll` in `nvidia/*/bin`, preload registers the DLL dirs (`os.add_dll_directory`) and prepends them to PATH; `install_cuda12_libs` pip-installs nvidia-cublas-cu12 + nvidia-cuda-runtime-cu12 on Linux and Windows, no-op when present or on macOS, reports failure; `ensure()` on a simulated T4 Colab installs the cu12 wheels first and swaps a CPU llama.cpp wheel for the CUDA one (uninstall + reinstall, plan flips to cuda), skips when asr/translate are not selected; VoxCPM2 low-RAM load: on CUDA builds weights on the GPU in bf16 (`optimize=False`, no torch.compile), state restored, retried without `optimize` on TypeError, CPU keeps default device/dtype; trailing-comma JSON repair in `parse_json_array`)
│   ├── test_maya_backend.py     15 tests (Maya 2 Native `tts.backend: maya` (Apache-2.0, permissive): registry entry + corrected non-commercial notes (OpenAudio S1-mini has no Hindi/Turkish, F5-TTS Hindi finetune is CC-BY-4.0 and there is no Urdu finetune), language coverage (12 codes incl. bn, not tr/ur), explicit backend → GPU, auto plan unchanged, stage plan mention, `MayaBackend` with fake maya3 + soundfile (built-in voice, clone per speaker registered once with `lang` fallback tr→en / hi→hi, default voice without ref, normalize=True, 24 kHz float32), `make_backend` dispatch, `run_tts` guards (tr → edge, start failure → edge), deps git spec, clean refs for Bengali)
│   └── smoke_render.py  synthetic end-to-end render with ffmpeg (no models needed; burns subtitles, then SRT-file mode)
├── .github/workflows/tests.yml   GitHub Actions: test suite + smoke render on every push (no GPU, no models)
├── quickstart.py              the one-liner bootstrapper (stdlib only: clone/update, private venv, editable install, hand-over)
├── quickstart.sh              one-line launcher for Linux / macOS / WSL / Kaggle / Colab
├── quickstart.ps1             one-line launcher for Windows PowerShell
├── scripts/download_models.py pre-fetch weights + cache report
├── Dockerfile / docker-compose.yml
├── notebooks/kaggle_runner.ipynb   Kaggle: one cell - the quickstart line (UI tunnel) or `run` headless
├── notebooks/colab_runner.ipynb    Colab: one cell - the quickstart line opens the UI in a Colab tab
├── config.example.yaml
└── LICENSE (MIT)
```

## Tests

```bash
python -m unittest discover -s tests -v     # 657 tests, no GPU
python tests/smoke_render.py                # builds a test video, runs align + render
```

The same two commands run in GitHub Actions on every push (`.github/workflows/tests.yml`, badge at the top).

## Roadmap

- **v0.2** glossary editor + per-speaker voice map persisted in `speakers.json` (reuse across episodes).
- **v0.3** SRT burn-in presets, batch mode (one config, many episodes), Nemotron fp16/int8 ONNX variants.
- **v0.3** Hugging Face Space (Colab runner and UI auto-exposure on Kaggle/Colab/headless are done).
- **v0.4** automatic speaker-gender detection; multi-face lip-sync (active-speaker face crop from `{plan}`); optional F5-TTS Hindi finetune (CC-BY-4.0) backend.

## Ethics & licenses

- Voice cloning needs **written consent** from the speaker; label AI-dubbed content where the platform requires it.
- Code: **MIT**. Models are downloaded separately by the user and keep their own licenses (faster-whisper MIT, NVIDIA Nemotron 3 Diarization OpenMDW-1.1, pyannote MIT, sherpa-onnx Apache-2.0, Hy-MT3-7B Apache-2.0, VoxCPM2 Apache-2.0, Chatterbox MIT, Maya 2 Native Apache-2.0 (codec Mimi CC-BY-4.0), Demucs MIT, DeepFilterNet3 MIT, Mel-Band RoFormer MIT, MuseTalk 1.5 MIT (weights commercial use allowed per the project FAQ), LatentSync code Apache-2.0 — weight commercial terms not stated). No weights are redistributed in this repo.
- **Student mode (`models.license: any`)** adds non-commercial open weights: XTTS-v2 (Coqui Public Model License — non-commercial, model and outputs) and MMS-TTS (CC-BY-NC 4.0). The default `permissive` policy never selects them. Use student mode for learning, research and personal projects; for paid client work keep `license: permissive` or deliver with the permissive chain. `duborchestra models` shows each model's license class.
