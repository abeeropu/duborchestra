# DubOrchestra

**Open, fully local dubbing orchestrator.** Feed it a video in any of 99 languages, get back a dub with cloned voices, matched timing, the original music bed, subtitles — and (roadmap) shot-aware lip-sync. No API keys, no paid services, every model open-source and runnable on a free Kaggle T4.

```
video.mp4
   │
   ├─ 1  extract     probe + 16 kHz wav
   ├─ 2  shots       camera-cut detection (per-speaker shots)
   ├─ 3  asr         faster-whisper large-v3-turbo      (MIT)         99 languages
   ├─ 4  diarize     pyannote.audio community-1          (MIT)         who spoke when
   ├─ 5  segments    speaker-attributed lines + merge
   ├─ 6  translate   Hy-MT3-7B GGUF via llama.cpp        (Apache-2.0)  102 languages, duration-aware
   ├─ 7  tts         VoxCPM2 zero-shot cloning           (Apache-2.0)  30 languages, auto reference clips
   ├─ 8  align       4-layer timing solver               (pure Python) "dynamic duration"
   ├─ 9  render      per-shot retime + mix + mux + SRT   (ffmpeg)
   └─ (10) lipsync   shot-aware lip-sync routing        (experimental, v0.2)
```

## Language coverage

| Stage | Model | Languages |
|---|---|---|
| **Source (ASR)** | faster-whisper large-v3-turbo | **99** |
| **Translation** | Hy-MT3-7B (Apache-2.0) | **102** (includes Turkish + Hindi) |
| **Dub voice (clone)** | VoxCPM2 (Apache-2.0) | **30** + 9 Chinese dialects |
| Draft voice (no clone) | Edge-TTS | 75+ locales |

**Matrix: any of 99 source languages → any of 30 voice-cloned target languages** (every pair inside Hy-MT3's 102-language set).

VoxCPM2 targets: `ar my zh da nl en fi fr de el he hi id it ja km ko lo ms no pl pt ru es sw sv tl th tr vi`

```bash
duborchestra langs     # prints the full list
```

## Design principles

1. **The video bends to the audio, never the other way round.**
   Audio sped up >5% sounds rushed; video retimed 5–10% is invisible on talking heads.
2. **Translate to length, not just meaning.** Every line gets a character budget
   (`seconds × chars_per_sec × 1.08`) so most overflows never happen.
3. **Zero-shot cloning needs no training.** Reference clips are cut automatically from
   each speaker's longest clean diarization turn in the episode itself.
4. **Every stage is cached as JSON.** Re-run one stage without redoing the rest.
5. **Every license is permissive** (MIT / Apache-2.0). Free to publish, free to sell.

## The 4-layer timing solver (`stages/align.py`)

For each line `delta = D_dub − D_original`, absorbed in order:

| Layer | Mechanism | Limit |
|---|---|---|
| 0 | absorb in the pause before the next line | keeps `min_gap` (0.12 s) |
| 1 | speed up the TTS line (pitch-preserving atempo) | **≤ +5%** |
| 2 | retime the shot: `setpts = PTS / (orig_dur / new_dur)` | **0.90× – 1.12×** |
| 3 | flagged `needs_rewrite` for human review | never ship rushed audio |

Lines are never pulled earlier and speech is never slowed, so natural pauses stay.
A line that overflows ripples everything after it; shot boundaries move with the
ripple so video speed is computed against the shot's *new* duration. Each shot gets
its own local timeline, so timing drift never accumulates across an episode.
Output: `09_render/timing_report.json` (per line: layer used, final speed, flags).

## Install (one command)

**Windows (PowerShell)**
```powershell
git clone <your-repo> duborchestra; cd duborchestra
.\install.ps1
```

**Linux / macOS**
```bash
git clone <your-repo> duborchestra && cd duborchestra
./install.sh
```

Both scripts check Python 3.10–3.12 + ffmpeg, create `.venv`, install the extras
(`asr,diarize,translate,tts,draft,shots,ui`), and copy `config.example.yaml` → `config.yaml`.

Then fetch the weights once:

```bash
export HF_TOKEN=hf_xxx     # accept pyannote/speaker-diarization-community-1 terms on HF first
                           # Windows PowerShell: $env:HF_TOKEN = "hf_xxx"
python scripts/download_models.py           # pre-fetch everything (~11 GB)
python scripts/download_models.py --check   # show what is already cached
python scripts/download_models.py --only hy-mt3 voxcpm2
```

Optional GPU build for llama.cpp (otherwise it compiles on first install):
`pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124`

## Quickstart per setup

| Setup | How | Notes |
|---|---|---|
| **PC with NVIDIA GPU (≥8 GB VRAM)** | `duborchestra run -i ep.mp4 -c config.yaml` | full clone stack (VoxCPM2 + Hy-MT3-7B) auto-selected |
| **PC, CPU only (draft)** | `duborchestra run -i ep.mp4 -c config.yaml` | auto-falls back to Edge-TTS draft + int8 ASR — nothing to configure |
| **Free Kaggle T4** | open `notebooks/kaggle_runner.ipynb` | upload the repo as a Kaggle dataset, Run all |
| **Docker (GPU)** | `docker compose up --build` → http://localhost:7860 | weights cached in the `hf_cache` volume |
| **Web UI (any setup)** | `duborchestra ui -c config.yaml --port 7860` | share with a Cloudflare tunnel |

## Auto-adapts to your machine

Every run starts with `hardware.resolve(cfg)` — it never imports torch (slow); it reads the GPU from `nvidia-smi` and the torch build from `torch/version.py`, so detection costs milliseconds. The first console line tells you what was picked, e.g. `[auto] device=cuda [RTX 3060 (12.0 GB VRAM)] | asr=float16 | tts=voxcpm | llm_gpu_layers=-1` (on this laptop: `device=cpu [no CUDA GPU] | asr=int8 | tts=edge | llm_gpu_layers=0`).

| Detected hardware | `device` | ASR `compute_type` | TTS backend | Translator GPU layers |
|---|---|---|---|---|
| NVIDIA + CUDA torch, VRAM ≥ 7.5 GB | `cuda` | `float16` | `voxcpm` (voice clone) | `-1` (full GPU) |
| NVIDIA + CUDA torch, 5.5–7.5 GB | `cuda` | `float16` | `edge` (draft) | `-1` |
| NVIDIA + CUDA torch, < 5.5 GB | `cuda` | `int8_float16` (≥4 GB) / `int8` | `edge` | `0` (CPU) |
| No usable GPU / CPU-only torch / Apple MPS | `cpu` | `int8` | `edge` | `0` |
| `device: cuda` requested but no GPU found | falls back to `cpu` (`... | cuda requested but unavailable -> cpu`) | | | |

Thresholds live under `hardware:` (`min_vram_clone_gb: 7.5`, `min_vram_llm_gb: 5.5`). Any explicit value in `config.yaml` (`device`, `tts.backend`, `asr.compute_type`, `translate.n_gpu_layers`) always wins over `auto`. Run `duborchestra doctor` to see the detected profile, GPU/ffmpeg/libass status and which packages are installed.

## Auto-update (guarded, on by default)

`update.mode: auto` — before every `run` / `ui`, DubOrchestra checks the repo for a newer version and applies it only when it is provably safe:

- only in a **git checkout** (zip / Docker / Kaggle → `not_git`, nothing happens);
- only if **tracked files are clean** (`dirty` → skipped; your edits are never touched);
- **`--ff-only`** fast-forward only, and never when you have **local commits ahead** (`diverged` → skipped);
- if `pyproject.toml` / `requirements.txt` changed (`needs_manual`) it does **not** pull — run `duborchestra update` yourself, which also reinstalls the package;
- after pulling it runs an **import self-check** in a subprocess; if that fails it **rolls back** (`git reset --hard <previous>`, status `rolled_back`);
- after a successful update the CLI **re-execs itself on the new code** before starting your job (logged as `[update] ... - restarting with the new version`);
- model weights are never touched, and the check is throttled to once per `update.interval_hours` (24 h), cached in `<workdir>/.update_state.json`.

Channels: `stable` (default — latest semver tag via `git ls-remote --tags`, falls back to the branch if no tags exist) or `main` (tip of the branch). Modes: `auto`, `notify` (only tell you), `off`. Kill switch: `DUBORCHESTRA_NO_UPDATE=1`. The Web UI shows a banner when a new version is waiting or was just applied.

```bash
duborchestra update --check   # show local/remote state, change nothing
duborchestra update           # update now (pull + reinstall deps if changed + self-check)
```

For your own repo: push to GitHub and tag releases (`v0.1.0`, `v0.2.0`, …) — users on `stable` get the newest tag automatically; plain pushes to `main` are picked up with `channel: main`.

## Run

```bash
# full pipeline
duborchestra run --input episode.mp4 --config config.yaml

# only one stage, or a range (artifacts are cached)
duborchestra run -i episode.mp4 -c config.yaml --only translate
duborchestra run -i episode.mp4 -c config.yaml --from-stage tts --force

# web UI (localhost Gradio) - opens http://127.0.0.1:7860, works behind a Cloudflare tunnel / Kaggle
duborchestra ui -c config.yaml --port 7860

# environment, hardware profile, update status
duborchestra --version
duborchestra doctor
duborchestra update --check
```

Outputs in `<workdir>/09_render/`: `final.mp4`, `dub_audio.wav`, `dub.srt`, `timing_report.json`.

## Web UI (localhost)

`duborchestra ui -c config.yaml` opens http://127.0.0.1:7860 in your browser — the same flow as HeyGen dubbing:

1. **Upload video** (drag & drop box).
2. **Video language** — defaults to **Auto (detect language)**: Whisper detects the source language and the console prints it (e.g. `detected language: tr (98% confidence)`). Pick a language from the dropdown to force one.
3. **Dub language** — any of the 30 voice-cloned target languages.
4. **Remove background sound** toggle — ON keeps only the dubbed voices (`render.bed: none`); OFF keeps the original music bed ducked under the dub (`render.bed: original`).
5. **Subtitles** — `None` (default), `Dub language`, or `Original language`. When enabled, subtitles are burned into the video Netflix-style: pick a preset (`Netflix`, `Classic yellow`, `Bold`, `Minimal`) and fine-tune font, text colour, outline colour, outline width, shadow and size (authored at 1080p, auto-scaled to the video).
6. **Start dubbing** — a terminal-style console streams the pipeline live (`[3/9] run asr`, detected language, speakers auto-detected, background/subtitle lines, …) with a stage status line.
7. When it finishes, the dubbed video, SRT and timing report appear below.

Lip-sync is on by default (no toggle). Speaker count is always auto-detected (`diarize.num_speakers: null`); there is no speakers option. Each job is cached under `work/job_<timestamp>/`.

### Quick draft without a GPU

```yaml
tts:
  backend: edge            # CPU, free, no voice cloning (hi-IN-SwaraNeural / hi-IN-MadhurNeural)
```

## Config highlights (`config.example.yaml`)

| Key | Meaning |
|---|---|
| `source_lang` / `target_lang` | ISO codes, e.g. `tr` → `hi`; `source_lang: auto` lets Whisper detect the language |
| `device` | `auto` (default) \| `cuda` \| `cpu` — auto picks CUDA when `nvidia-smi` finds a GPU **and** torch is a CUDA build, else CPU |
| `hardware.min_vram_clone_gb` / `min_vram_llm_gb` | VRAM thresholds for auto-enabling VoxCPM2 clone (7.5 GB) and GPU offload for the translator (5.5 GB) |
| `update.mode` / `channel` / `interval_hours` | guarded auto-update: `auto` (default) \| `notify` \| `off`; `stable` \| `main`; throttle (24 h) |
| `diarize.num_speakers` | always auto-detected (`null`); set 2 or 3 only if auto gets it wrong |
| `translate.chars_per_sec` | narration pace used for the char budget (15 for Hindi) |
| `translate.glossary` | names/terms to keep exact |
| `translate.n_gpu_layers` | `auto` (default) → `-1` (full GPU offload) with enough VRAM, else `0` (CPU) |
| `asr.compute_type` | `auto` (default) → `float16` on CUDA, `int8_float16` below 4 GB VRAM, `int8` on CPU |
| `tts.backend` | `auto` (default: `voxcpm` clone with enough VRAM, else `edge` draft) \| `voxcpm` \| `edge` |
| `timing.max_audio_stretch` | default 0.05 (+5%) |
| `timing.min_video_speed` / `max_video_speed` | default 0.90 / 1.12 |
| `render.bed` | `original` (duck original track), `demucs` (music-only bed), `none` (voices only — the UI's "Remove background sound") |
| `lipsync.enabled` | default `true` (no UI toggle); v0.1 logs a notice and delivers the timing-matched dub |
| `subtitles.language` | `none` (default), `target` (dub language) or `source` (original language) |
| `subtitles.font` / `font_size` / `primary_color` / `outline_color` / `outline` / `shadow` / `margin_v` | burned-in subtitle style (Netflix-style default: bold white, black outline 3, shadow 2, bottom-centre; sizes at 1080p) |

## Project layout

```
duborchestra/
├── duborchestra/
│   ├── config.py        defaults + YAML merge
│   ├── hardware.py      auto-detect GPU/VRAM → picks device, compute_type, tts backend, offload
│   ├── update.py        guarded auto-update (git fast-forward + self-check + rollback)
│   ├── models.py        Word / AsrSegment / DiarTurn / Line
│   ├── languages.py     language coverage
│   ├── pipeline.py      stage runner with caching
│   ├── cli.py           run / ui / update / doctor / stages / langs
│   ├── stages/          extract, shots, asr, diarize, segments, translate, tts, align, render, lipsync
│   ├── utils/           ffmpeg, srt, ass (subtitle styling), json
│   └── ui/app.py        Gradio UI (HeyGen-style flow + live terminal console)
├── tests/
│   ├── test_core.py     24 unit tests (timing solver, segments, prompt, srt, ass subtitles, routing)
│   ├── test_update_hardware.py  20 tests (hardware profiles, guarded update: dirty/diverged/rollback/throttle)
│   └── smoke_render.py  synthetic end-to-end render with ffmpeg (no models needed)
├── install.sh / install.ps1   one-command setup (venv + deps + config)
├── scripts/download_models.py pre-fetch weights + cache report
├── Dockerfile / docker-compose.yml
├── notebooks/kaggle_runner.ipynb
├── config.example.yaml
└── LICENSE (MIT)
```

## Tests

```bash
python -m unittest discover -s tests -v     # 44 tests, no GPU
python tests/smoke_render.py                # builds a test video, runs align + render
```

## Roadmap

- **v0.2** `lipsync.py` engine: MuseTalk 1.5 per shot + TalkNet-ASD gate + feathered compositing.
- **v0.2** glossary editor + per-speaker voice map persisted in `speakers.json` (reuse across episodes).
- **v0.3** Demucs bed as default, SRT burn-in, batch mode (one config, many episodes).
- **v0.3** Colab runner + Hugging Face Space.

## Ethics & licenses

- Voice cloning needs **written consent** from the speaker; label AI-dubbed content where the platform requires it.
- Code: **MIT**. Models are downloaded separately by the user and keep their own licenses (faster-whisper MIT, pyannote MIT, Hy-MT3-7B Apache-2.0, VoxCPM2 Apache-2.0, Demucs MIT). No weights are redistributed in this repo.
