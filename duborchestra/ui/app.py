"""Gradio UI (localhost): HeyGen-style dubbing flow.

    upload video -> video language (Auto by default) -> dub language
    -> "Remove background sound" toggle
    -> Subtitles (None / English / Original language / Dub language) + "SRT file" toggle + style
    -> Start -> terminal-style live console -> final video + SRT + timing report

Speaker count is always auto-detected, and long videos are split at quiet pauses into pieces,
dubbed piece by piece (resumable) and stitched back into one final video automatically.
Run with:  duborchestra ui -c config.yaml     (opens http://127.0.0.1:7860)
"""

from __future__ import annotations

import copy
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from .. import hftoken, python_cmd, update
from ..languages import dub_choices, dub_label, source_choices
from . import hostenv, tunnel

AUTO_LABEL = "Auto (detect language)"

# Subtitle dropdown label -> cfg value (dropdown order: None, English, original, dub language)
SUB_LANG_MAP = {"None": "none", "English": "english", "Original language": "source", "Dub language": "target"}
SUB_LANG_REVERSE = {v: k for k, v in SUB_LANG_MAP.items()}

# Style presets (Netflix-style = bold white, black outline, soft drop shadow, bottom centre)
SUB_PRESETS: dict[str, dict] = {
    "Netflix": {"color": "#FFFFFF", "outline_color": "#000000", "size": 56, "outline": 3.0, "shadow": 2.0},
    "Classic yellow": {"color": "#FFE600", "outline_color": "#000000", "size": 56, "outline": 3.0, "shadow": 1.5},
    "Bold": {"color": "#FFFFFF", "outline_color": "#000000", "size": 68, "outline": 4.0, "shadow": 0.0},
    "Minimal": {"color": "#FFFFFF", "outline_color": "#000000", "size": 48, "outline": 1.0, "shadow": 0.0},
}
SUB_FONTS = ["Arial", "Helvetica", "Segoe UI", "Roboto", "Noto Sans", "Noto Sans Devanagari", "DejaVu Sans"]

# Subtitle placement dropdown label -> `subtitles.position` value
# Default: 3/4 height (text block bottom edge at 75% of the frame, clear of the TikTok/Reels/Shorts bottom UI)
SUB_POSITIONS = {
    "3/4 height (reels)": "three_quarter",
    "Bottom": "bottom",
    "Middle": "middle",
    "Top": "top",
}
SUB_POSITION_REVERSE = {v: k for k, v in SUB_POSITIONS.items()}

# Translation style dropdown label -> `translate.style` value
TR_STYLES = {
    "Natural dubbing (adapts the draft)": "natural",
    "Literal (draft only)": "literal",
}
TR_STYLE_REVERSE = {v: k for k, v in TR_STYLES.items()}

CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
#hero h1 { font-size: 32px; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 2px; }
#hero p { color: var(--body-text-color-subdued); margin-top: 0; }
#dub-card { gap: 18px; padding: 18px; border-radius: 18px; border: 1px solid var(--border-color-primary);
            background: var(--block-background-fill); align-items: stretch; }
#start-btn { font-size: 16px; font-weight: 700; min-height: 48px; }
#status-line { min-height: 24px; font-weight: 600; }
#link-status { min-height: 0; font-size: 13px; }
#link-status p { margin: 4px 0 0; }
#update-banner { padding: 8px 14px; border-radius: 10px; border: 1px solid var(--border-color-primary);
    background: var(--block-background-fill); font-size: 14px; }
#console-box textarea { background: #0b0f17 !important; color: #c9d1d9 !important;
    font-family: "Cascadia Code", "JetBrains Mono", Consolas, "Courier New", monospace !important;
    font-size: 13px !important; line-height: 1.55 !important; padding: 14px 16px !important;
    border-radius: 12px !important; border: 1px solid #1f2937 !important; white-space: pre; }
.switch input[type="checkbox"] { -webkit-appearance: none; appearance: none; width: 46px; height: 26px;
    border-radius: 13px; background: #94a3b8; position: relative; cursor: pointer; transition: background .2s;
    flex: none; margin: 0; border: none; }
.switch input[type="checkbox"]:checked { background: #16a34a; }
.switch input[type="checkbox"]::after { content: ""; position: absolute; top: 3px; left: 3px; width: 20px;
    height: 20px; border-radius: 50%; background: #fff; transition: left .2s; }
.switch input[type="checkbox"]:checked::after { left: 23px; }
input[type="color"] { border: 1px solid var(--border-color-primary) !important; border-radius: 6px !important; }
"""


def _as_path(video) -> str | None:
    """gr.Video gives a filepath (older versions: tuple / dict). Normalise to a path string."""
    if not video:
        return None
    if isinstance(video, dict):
        video = video.get("video") or video.get("path") or video.get("name")
    elif isinstance(video, (tuple, list)):
        video = video[0]
    return str(video) if video else None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _workdir_path(cfg) -> Path:
    """Absolute workdir - the same folder job_stream() creates `job_*` folders in."""
    wd = Path(str(cfg.get("workdir", "work") or "work")).expanduser()
    if not wd.is_absolute():
        wd = _project_root() / wd
    return wd.resolve()


def _new_job_dir(base: Path) -> Path:
    """Create a fresh job folder `job_YYYYmmdd_HHMMSS` under `base` (never reuses an existing one).

    Two submissions inside the same second would otherwise share the folder (mkdir exist_ok=True),
    overwrite each other's job_config.yaml and read each other's cached stage artifacts.
    """
    stem = f"job_{time.strftime('%Y%m%d_%H%M%S')}"
    n = 1
    while True:
        d = Path(base) / (stem if n == 1 else f"{stem}_{n}")
        try:
            d.mkdir(parents=True, exist_ok=False)
            return d
        except FileExistsError:
            n += 1


def allowed_paths(cfg) -> list[str]:
    """Folders Gradio may serve files from (launch(allowed_paths=...)).

    Gradio only serves files inside its own temp dir, the current working directory, or these paths.
    Jobs write their results to `<workdir>/job_*/09_render/` - on Kaggle that is /kaggle/temp/work,
    which is neither the cwd (/kaggle/working) nor /tmp, so without this Gradio raises
    InvalidPathError when it tries to return final.mp4 / dub.srt. Extra folders can be added with
    `ui.allowed_paths` in the config (string or list).
    """
    paths: list[str] = []

    def add(p) -> None:
        if not p:
            return
        s = str(Path(str(p)).expanduser().resolve())
        if s not in paths:
            paths.append(s)

    add(_workdir_path(cfg))
    extra = cfg.get("ui.allowed_paths", None)
    if isinstance(extra, str):
        extra = [x.strip() for x in extra.split(",") if x.strip()]
    if isinstance(extra, (list, tuple)):
        for item in extra:
            add(item)
    return paths


def launch_kwargs(cfg, gr_major: int = 5, theme=None) -> tuple[dict, dict]:
    """(blocks_kw, launch_kw) for `gr.Blocks(**blocks_kw)` and `demo.launch(**launch_kw)`.

    Gradio 6 moved theme/css from Blocks() to launch() and dropped show_api; both are supported.
    allowed_paths always contains the job workdir so results (final.mp4, dub.srt) can be returned.
    """
    blocks_kw: dict = {"title": "DubOrchestra"}
    launch_kw: dict = {
        "server_name": "0.0.0.0",
        "server_port": int(cfg.get("ui.port", 7860)),
        "share": bool(cfg.get("ui.share", False)),
        "inbrowser": bool(cfg.get("ui.inbrowser", True)),
        "allowed_paths": allowed_paths(cfg),
    }
    if gr_major >= 6:
        launch_kw.update({"theme": theme, "css": CSS})
    else:
        blocks_kw.update({"theme": theme, "css": CSS})
        launch_kw["show_api"] = False
    return blocks_kw, launch_kw


DOWNLOADS_SUBDIR = "DubOrchestra"


def downloads_root(env_kind: str | None = None) -> Path | None:
    """The "Downloads" folder for this host: Kaggle /kaggle/working/Downloads (kept as Output), Colab
    /content/Downloads, everywhere else the user's own ~/Downloads (e.g. C:/Users/<name>/Downloads).
    Env DUBORCHESTRA_DOWNLOADS_DIR overrides the folder on any host."""
    raw = str(os.environ.get("DUBORCHESTRA_DOWNLOADS_DIR", "") or "").strip()
    if raw:
        return Path(raw).expanduser()
    kind = env_kind or hostenv.detect_env()
    if kind == "kaggle":
        return Path("/kaggle/working/Downloads")
    if kind == "colab":
        return Path("/content/Downloads")
    try:
        return Path.home() / "Downloads"
    except RuntimeError:                       # stripped environment: no HOME / USERPROFILE
        return None


def save_to_downloads(job_dir, env_kind: str | None = None,
                      names=("final.mp4", "dub.srt", "timing_report.json")) -> Path | None:
    """Copy a finished job's results to <Downloads>/DubOrchestra/<job>/; returns that folder (best effort)."""
    root = downloads_root(env_kind)
    if root is None:
        return None
    src = Path(job_dir) / "09_render"
    dest = root / DOWNLOADS_SUBDIR / Path(job_dir).name
    try:
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            f = src / name
            if f.is_file():
                shutil.copy2(f, dest / name)
        return dest
    except OSError:
        return None


# On cloud hosts the UI runs in the user's browser but the files live on the server machine: when a job
# finishes, this saves final.mp4 + dub.srt to the browser's Downloads folder on the user's own PC.
AUTO_DOWNLOAD_JS = """
(video, srt) => {
  const urlOf = (x) => {
    if (!x) return null;
    if (typeof x === 'string') return x;
    if (Array.isArray(x)) { for (const it of x) { const u = urlOf(it); if (u) return u; } return null; }
    if (typeof x === 'object') {
      for (const k of ['url', 'video', 'path', 'name', 'value', 'data']) {
        if (x[k]) { const u = urlOf(x[k]); if (u) return u; }
      }
    }
    return null;
  };
  const fix = (u) => (u && u.charAt(0) === '/' && u.indexOf('file=') < 0 ? '/gradio_api/file=' + u : u);
  const dl = (u, name) => {
    try {
      const a = document.createElement('a');
      a.href = fix(u);
      a.download = name;
      a.rel = 'noopener';
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      setTimeout(() => a.remove(), 2000);
    } catch (e) {}
  };
  const v = urlOf(video), s = urlOf(srt);
  if (v) setTimeout(() => dl(v, 'final.mp4'), 800);
  if (s) setTimeout(() => dl(s, 'dub.srt'), 2400);
}
"""


def subtitle_options_enabled(value) -> bool:
    """True unless Subtitles is set to 'None' (then the SRT toggle + style controls are greyed out)."""
    return str(value) != "None"


def _job_command(cfg_path: Path, input_path: str) -> list[str]:
    """Command for one UI job. A fresh `duborchestra run` process updates + installs deps before starting."""
    return python_cmd("run", "--input", str(input_path), "--config", str(cfg_path))


def _job_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # the HF token (if any) travels via env only - never through job_config.yaml
    tok = hftoken.load_token()
    if tok:
        env["HF_TOKEN"] = tok
    return env


def token_markdown(cfg) -> str:
    """One-line speaker-diarization status shown in the UI token box."""
    st = hftoken.status(cfg)
    if st["has_token"]:
        return (f"**Speaker diarization:** default — Nemotron 3 (token-free) · extra fallback unlocked — pyannote "
                f"community-1 · Hugging Face token connected (`{st['masked']}`, from {st['source']})")
    return ("**Speaker diarization:** no Hugging Face token yet — the default diarizer (NVIDIA Nemotron 3, "
            "token-free) works without one. A free token adds pyannote community-1 as the fallback (strongest "
            "above 8 speakers) and pyannote/embedding for cross-chunk voices. Paste it here (or set the "
            "`HF_TOKEN` Kaggle/Colab secret).")


def gpu_banner_markdown(env_kind: str | None = None, profile: str | None = None) -> str:
    """Warning banner for a Kaggle/Colab session that was started without a GPU.

    The accelerator is a host-side notebook setting - a running kernel cannot switch it on itself - so the
    best we can do is detect the CPU-only session and show exactly where to turn the GPU on.
    """
    kind = hostenv.detect_env() if env_kind is None else env_kind
    if kind not in ("kaggle", "colab"):
        return ""
    if profile is None:
        try:
            from .. import hardware
            from ..config import Config

            profile = hardware.describe(hardware.resolve(Config.load(None)))
        except Exception:  # noqa: BLE001 - a banner must never stop the UI from starting
            return ""
    if "no GPU" not in str(profile):
        return ""
    if kind == "kaggle":
        how = ("open the right sidebar **Session options → Accelerator → GPU T4 x2**, restart the session "
               "and run the cell again")
    else:
        how = "open **Runtime → Change runtime type → Hardware accelerator → T4 GPU** and run the cell again"
    return (f"**No GPU in this {kind.capitalize()} session** — it runs on CPU, which is much slower. "
            f"To use the free GPU: {how}.")


def save_hf_token(raw) -> tuple[str, str | None]:
    """Validate + save the token pasted in the UI. Returns (status markdown, textbox value or None=unchanged)."""
    tok = str(raw or "").strip()
    if not tok:
        return token_markdown(None) + "\n\nPaste a token first.", None
    res = hftoken.check_token(tok)
    saved = False
    if res.get("ok") or res.get("unverified"):
        try:
            hftoken.save_token(tok)
            saved = True
        except ValueError as exc:
            return f"**Speaker diarization:** ❌ {exc}", None
    icon = "✅" if res.get("model_ok") else ("⚠️" if res.get("ok") else "❌")
    lines = [f"**Speaker diarization:** {icon} {res.get('message', '')}"]
    if saved:
        lines.append(token_markdown(None))
    elif not res.get("ok"):
        lines.append(token_markdown(None))
    clear = "" if res.get("model_ok") else None
    return "\n\n".join(lines), clear


def _fetch_command(cfg, url: str) -> list[str]:
    """Command for one YouTube import (validated URL only). The child updates + installs yt-dlp."""
    wd = Path(cfg.get("workdir", "work"))
    if not wd.is_absolute():
        wd = _project_root() / wd
    return python_cmd("fetch", str(url), "--workdir", str(wd))


def job_stream(gr, cfg, video, src, tgt, opts: dict | None = None):
    """Generator driving one dubbing job: yields (console, status, video, srt, report, result_row).

    Each job runs in its own `duborchestra run` subprocess: the child checks for updates
    (only here, before the job starts), installs missing dependencies, takes the job lock,
    and exits when finished - so no update can happen mid-job and every new job uses the
    latest code with fresh GPU memory.
    """
    opts = opts or {}
    path = _as_path(video)
    if not path:
        raise gr.Error("Upload a video first.")

    c = copy.deepcopy(cfg)
    c.set("diarize.hf_token", None)              # the token travels via env (HF_TOKEN), never into job_config.yaml
    c.set("source_lang", "auto" if str(src).startswith("Auto") else str(src).split(" ")[0])
    c.set("target_lang", str(tgt).split(" ")[0])
    c.set("diarize.num_speakers", None)          # speakers are always auto-detected
    job_dir = _new_job_dir(_workdir_path(c))
    c.set("workdir", str(job_dir))

    # "Remove background sound": ON -> dubbed voices only (no bed); OFF -> keep the config bed (vocal-separated by default).
    c.set("render.bed", "none" if opts.get("remove_bg") else cfg.get("render.bed", "separated"))
    # "Lip-sync": ON -> re-render the speaker's mouth to the dub (auto engine by VRAM: MuseTalk 1.5 / LatentSync)
    if opts.get("lipsync") is not None:
        c.set("lipsync.enabled", bool(opts["lipsync"]))

    # Subtitles: none (default) | english | source (original language) | target (dub language)
    sub_lang = str(opts.get("subs_lang") or cfg.get("subtitles.language", "none") or "none").lower()
    if sub_lang not in ("none", "english", "target", "source"):
        sub_lang = "none"
    c.set("subtitles.language", sub_lang)
    # "SRT file" toggle: ON -> subtitles delivered as a separate .srt file (not burned in);
    # OFF -> subtitles burned into the video.
    c.set("subtitles.burn", not bool(opts.get("srt_file")))
    # Placement of burned-in subtitles: three_quarter (default, 3/4 of the frame height) | bottom | middle | top
    sub_pos = str(opts.get("subs_position") or cfg.get("subtitles.position", "three_quarter") or "three_quarter").strip().lower()
    if sub_pos not in SUB_POSITION_REVERSE:
        sub_pos = "three_quarter"
    c.set("subtitles.position", sub_pos)
    if opts.get("subs_font"):
        c.set("subtitles.font", str(opts["subs_font"]))
    for key, okey in (("subtitles.primary_color", "subs_color"),
                      ("subtitles.outline_color", "subs_outline_color")):
        if opts.get(okey):
            c.set(key, str(opts[okey]))
    for key, okey in (("subtitles.font_size", "subs_size"), ("subtitles.outline", "subs_outline"),
                      ("subtitles.shadow", "subs_shadow")):
        if opts.get(okey) is not None:
            c.set(key, float(opts[okey]))

    # Translation style + dubbing brief: natural = draft + adaptation pass (sounds native, not like a translation)
    tr_style = str(opts.get("tr_style") or cfg.get("translate.style", "natural") or "natural").strip().lower()
    if tr_style not in TR_STYLE_REVERSE:
        tr_style = "natural"
    c.set("translate.style", tr_style)
    if opts.get("tr_brief") is not None:
        c.set("translate.brief", str(opts["tr_brief"] or "").strip())

    cfg_path = job_dir / "job_config.yaml"
    cfg_path.write_text(yaml.safe_dump(c.data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    q: queue.Queue = queue.Queue()
    box: dict = {}

    def worker() -> None:
        try:
            kw = {}
            if sys.platform == "win32":
                kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                _job_command(cfg_path, path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=_job_env(), cwd=str(_project_root()), **kw,
            )
            box["proc"] = proc
            for line in proc.stdout:
                q.put(line.rstrip("\r\n"))
            try:
                proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            box["rc"] = proc.wait()
        except Exception as exc:  # noqa: BLE001 - surfaced in the console
            box["error"] = f"{type(exc).__name__}: {exc}"
            box["rc"] = -1
        finally:
            q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    lines = [
        f'$ duborchestra run --input "{Path(path).name}" --source {c.get("source_lang")} '
        f'--target {c.get("target_lang")}'
        + (" --remove-bg" if opts.get("remove_bg") else "")
        + (" --lipsync" if c.get("lipsync.enabled") else "")
        + f' --subtitles {c.get("subtitles.language")}'
        + (" --srt-file" if opts.get("srt_file") else ""),
        "",
    ]
    t0 = time.time()

    def screen(tail: str = "") -> str:
        body = "\n".join(lines[-300:])
        return f"{body}\n{tail}" if tail else body

    def status_text() -> str:
        for ln in reversed(lines):
            m = re.match(r"(?:\[chunk (\d+)/(\d+)\] )?\[(\d+)/(\d+)\] run\s+(\w+)", ln)
            if m:
                piece = f"Piece {m.group(1)}/{m.group(2)} · " if m.group(1) else ""
                return f"{piece}Stage {m.group(3)}/{m.group(4)} · **{m.group(5)}** — working…"
            m = re.match(r"\[chunk (\d+)/(\d+)\] (start|cached|done)", ln)
            if m:
                return f"Piece {m.group(1)}/{m.group(2)} — " + {"start": "working…", "cached": "already done (cached)",
                                                                  "done": "done"}[m.group(3)]
            if ln.startswith("[stitch]"):
                return "Stitching the pieces into the final video…"
        return "Starting…"

    idle = (gr.update(), gr.update(), gr.update(), gr.update())
    # a new job clears the previous result (so a failed job never re-downloads / re-shows an old video)
    cleared = (gr.update(value=None), gr.update(value=None), gr.update(value=None), gr.update(visible=False))
    yield (gr.update(visible=True, value=screen("▌")), "Starting…", *cleared)

    last_beat = time.time()
    while True:
        try:
            msg = q.get(timeout=0.2)
        except queue.Empty:
            if not t.is_alive() and q.empty():
                break
            now = time.time()
            if now - last_beat >= 1.0:
                last_beat = now
                yield (gr.update(value=screen(f"… {now - t0:5.1f}s ▌")), status_text(), *idle)
            continue
        if msg is None:
            break
        lines.append(msg)
        last_beat = time.time()
        yield (gr.update(value=screen("▌")), status_text(), *idle)

    elapsed = time.time() - t0
    if "error" in box:
        lines.append("")
        lines.append(f"[error] {box['error']}")
        yield (gr.update(value=screen()), f"Failed after {elapsed:.1f}s — see console.", *idle)
        return
    if box.get("rc", 1) != 0:
        lines.append("")
        lines.append(f"[error] job exited with code {box.get('rc')}")
        why = ""
        for ln in reversed(lines):
            s = ln.strip()
            if s.startswith("[error]") or s.startswith("RuntimeError:") or s.startswith("ValueError:") or "Error:" in s:
                why = s
                break
        tail = f" — `{why[:220]}`" if why else " — see console."
        yield (gr.update(value=screen()), f"Failed after {elapsed:.1f}s{tail}", *idle)
        return

    out_dir = job_dir / "09_render"
    final, srt = out_dir / "final.mp4", out_dir / "dub.srt"
    report = json.loads((out_dir / "timing_report.json").read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    qa = report.get("qa") or {}
    saved = save_to_downloads(job_dir)            # Downloads/DubOrchestra/<job>/ (real Downloads on a PC)
    lines.append("")
    lines.append(f"Done in {elapsed:.1f}s -> {final}")
    if saved is not None:
        lines.append(f"[ui] saved to Downloads: {saved}")
    status = (f"Done in {elapsed:.1f}s — **{summary.get('lines', '?')} lines**, "
              f"{summary.get('needs_review', 0)} flagged for review.")
    if qa:
        status += (f" Dubbed speech: **{qa.get('dubbed_lines', '?')}/{qa.get('lines', '?')} lines**"
                   f" ({qa.get('dubbed_seconds', 0)}s), bed: {qa.get('bed', 'none')}.")
        for w in qa.get("warnings") or []:
            lines.append(f"[qa  ] WARNING: {w}")
        if qa.get("warnings"):
            status += "\n\n⚠️ **" + "; ".join(qa["warnings"]) + "**"
    if saved is not None:
        status += f" Saved to `{saved}`."
    yield (
        gr.update(value=screen("$ ")),
        status,
        str(final),
        str(srt),
        json.dumps({"summary": summary, "qa": qa} if qa else summary, indent=2, ensure_ascii=False),
        gr.update(visible=True),
    )


def import_stream(gr, cfg, url):
    """Generator for the 'Import link' button: yields (console, link_status, video).

    Only YouTube links pass validation (everything else is rejected on the spot); the download
    itself runs in a `duborchestra fetch` subprocess (update check + yt-dlp install happen there)
    whose output streams into the terminal console. On success the video preview is filled with
    the downloaded file, so the normal options + Start dubbing flow continues unchanged.
    """
    from ..fetch import LinkRejected, validate_url

    raw = str(url or "").strip()
    try:
        canon = validate_url(raw)
    except LinkRejected as exc:
        msg = str(exc)
        yield (gr.update(visible=True, value=f'$ duborchestra fetch "{raw}"\n\n[fetch] rejected: {msg}'),
               f"**Rejected:** {msg}", gr.update())
        return

    q: queue.Queue = queue.Queue()
    box: dict = {}

    def worker() -> None:
        try:
            kw = {}
            if sys.platform == "win32":
                kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                _fetch_command(cfg, canon), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=_job_env(), cwd=str(_project_root()), **kw,
            )
            for line in proc.stdout:
                q.put(line.rstrip("\r\n"))
            try:
                proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            box["rc"] = proc.wait()
        except Exception as exc:  # noqa: BLE001 - surfaced in the console
            box["error"] = f"{type(exc).__name__}: {exc}"
            box["rc"] = -1
        finally:
            q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    lines = [f'$ duborchestra fetch "{canon}"', ""]
    t0 = time.time()
    imported = None

    def screen(tail: str = "") -> str:
        body = "\n".join(lines[-300:])
        return f"{body}\n{tail}" if tail else body

    yield (gr.update(visible=True, value=screen("▌")), "Fetching from YouTube…", gr.update())
    last_beat = time.time()
    while True:
        try:
            msg = q.get(timeout=0.2)
        except queue.Empty:
            if not t.is_alive() and q.empty():
                break
            now = time.time()
            if now - last_beat >= 1.0:
                last_beat = now
                yield (gr.update(value=screen(f"… {now - t0:5.1f}s ▌")), "Fetching from YouTube…", gr.update())
            continue
        if msg is None:
            break
        lines.append(msg)
        last_beat = time.time()
        if msg.startswith("IMPORTED "):
            imported = msg[len("IMPORTED "):].strip()
        yield (gr.update(value=screen("▌")), "Fetching from YouTube…", gr.update())

    elapsed = time.time() - t0
    if "error" in box:
        lines += ["", f"[error] {box['error']}"]
        yield (gr.update(value=screen()), f"**Import failed:** {box['error']}", gr.update())
        return
    if box.get("rc", 1) != 0 or not imported:
        lines += ["", f"[error] fetch exited with code {box.get('rc')}"]
        err_line = next((l for l in reversed(lines) if l.startswith("[fetch] error:")), "")
        why = err_line.split("[fetch] error:", 1)[-1].strip() if err_line else ""
        if not why:
            # no plain-language [fetch] error (traceback, missing module, crash): show the last real line
            for l in reversed(lines):
                t = l.strip()
                if t and not t.startswith(("$ ", "[error]", "[setup]", "[fetch] ")):
                    why = t[:200]
                    break
        why = why or "see the console for details"
        yield (gr.update(value=screen()), f"**Import failed:** {why}", gr.update())
        return
    info = ""
    for l in reversed(lines):
        if l.startswith("[fetch] source "):
            info = l[len("[fetch] source "):].strip()
            break
    lines += ["", f"Imported in {elapsed:.1f}s -> {imported}"]
    status = (f"**Imported** — {info}. Pick your options and press Start dubbing." if info
              else "**Imported.** Pick your options and press Start dubbing.")
    yield (gr.update(value=screen("$ ")), status, gr.update(value=imported))


def launch(cfg) -> None:
    import gradio as gr

    # Alphabetical lists; both include Chinese, Bengali and Urdu (source: all 99 Whisper languages,
    # dub: 30 VoxCPM2 clone targets + Bengali and Urdu as draft-voice targets).
    src_choices = [AUTO_LABEL] + source_choices()
    tgt_choices = dub_choices()
    tgt_code = str(cfg.get("target_lang", "hi") or "hi").strip().lower()
    tgt_default = dub_label(tgt_code)
    if tgt_default not in tgt_choices:
        tgt_default = tgt_choices[0]

    def apply_preset(name):
        p = SUB_PRESETS.get(str(name), SUB_PRESETS["Netflix"])
        return (
            gr.update(value=p["color"]),
            gr.update(value=p["outline_color"]),
            gr.update(value=p["size"]),
            gr.update(value=p["outline"]),
            gr.update(value=p["shadow"]),
        )

    def toggle_subs(value):
        # Subtitles = None -> SRT toggle + every subtitle style control stay visible but greyed out
        # and unclickable. Any other subtitle choice enables them.
        enabled = subtitle_options_enabled(value)
        return [gr.update(interactive=enabled) for _ in range(9)]

    def run_job(video, src, tgt, tr_style, tr_brief, remove_bg, lipsync_on, subs, srt_file, sub_position, sub_font,
                sub_color, sub_ocolor, sub_size, sub_outline, sub_shadow):
        opts = {
            "remove_bg": bool(remove_bg),
            "lipsync": bool(lipsync_on),
            "tr_style": TR_STYLES.get(str(tr_style), "natural"),
            "tr_brief": tr_brief,
            "subs_lang": SUB_LANG_MAP.get(str(subs), "none"),
            "srt_file": bool(srt_file),
            "subs_position": SUB_POSITIONS.get(str(sub_position), "three_quarter"),
            "subs_font": sub_font,
            "subs_color": sub_color,
            "subs_outline_color": sub_ocolor,
            "subs_size": sub_size,
            "subs_outline": sub_outline,
            "subs_shadow": sub_shadow,
        }
        yield from job_stream(gr, cfg, video, src, tgt, opts)

    try:
        theme = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")
    except Exception:  # noqa: BLE001 - older gradio themes
        theme = None

    # Gradio 6 moved theme/css from Blocks() to launch() and dropped show_api; stay compatible with both.
    try:
        gr_major = int(str(gr.__version__).split(".")[0])
    except Exception:  # noqa: BLE001
        gr_major = 5
    blocks_kw, launch_kw = launch_kwargs(cfg, gr_major, theme)

    sub_default_lang = SUB_LANG_REVERSE.get(str(cfg.get("subtitles.language", "none") or "none").lower(), "None")
    subs_on = sub_default_lang != "None"          # None -> subtitle options start greyed out / unclickable
    srt_default = not bool(cfg.get("subtitles.burn", True))  # SRT file toggle ON = .srt only (not burned in)
    sub_font_default = str(cfg.get("subtitles.font", "Arial"))
    if sub_font_default not in SUB_FONTS:
        SUB_FONTS.append(sub_font_default)
    sub_pos_default = SUB_POSITION_REVERSE.get(str(cfg.get("subtitles.position", "three_quarter") or "").lower(),
                                                "3/4 height (reels)")

    # update banner (result of the guarded auto-update that ran before the UI started)
    last = update.get_last_result() or {}
    banner_md = ""
    if last.get("applied"):
        banner_md = f"**Updated** — {last.get('message', '')}"
    elif last.get("status") in ("needs_manual", "update_available"):
        banner_md = f"**Update available** — {last.get('message', '')}"
    gpu_banner_md = gpu_banner_markdown()

    # YouTube link import: YouTube only; on Kaggle the file upload is the advised route
    link_info = "YouTube links only - Facebook, Instagram, TikTok and other sites are rejected."
    if hostenv.detect_env() == "kaggle":
        link_info += " On Kaggle, upload the video file instead (mostly advised: YouTube often blocks datacenter IPs)."

    with gr.Blocks(**blocks_kw) as demo:
        with gr.Column(elem_id="hero"):
            gr.Markdown(
                "# DubOrchestra\n"
                "Open-source video dubbing — clones every speaker's voice, bends the video to the audio, no API."
            )
            if banner_md:
                gr.Markdown(banner_md, elem_id="update-banner")
            if gpu_banner_md:
                gr.Markdown(gpu_banner_md, elem_id="gpu-banner")

        with gr.Row(elem_id="dub-card"):
            with gr.Column(scale=6, min_width=320):
                video_in = gr.Video(label="Upload video", sources=["upload"], height=300)
                with gr.Row():
                    link_in = gr.Textbox(label="…or paste a YouTube link", scale=5,
                                         placeholder="https://www.youtube.com/watch?v=…",
                                         info=link_info)
                    link_btn = gr.Button("Import link", scale=1, min_width=110)
                link_status = gr.Markdown("", elem_id="link-status")
            with gr.Column(scale=5, min_width=300):
                src = gr.Dropdown(choices=src_choices, value=AUTO_LABEL, label="Video language",
                                  info="Auto = detected by the model")
                tgt = gr.Dropdown(choices=tgt_choices, value=tgt_default, label="Dub language")
                tr_style_default = TR_STYLE_REVERSE.get(
                    str(cfg.get("translate.style", "natural") or "natural").strip().lower(),
                    "Natural dubbing (adapts the draft)")
                tr_style = gr.Dropdown(
                    choices=list(TR_STYLES), value=tr_style_default, label="Translation style",
                    info="Natural dubbing = faithful draft + a second pass that rewrites it to sound like a "
                         "native speaker (meaning, feeling, idioms kept) · Literal = draft only",
                )
                tr_brief = gr.Textbox(
                    label="Story / tone brief (optional)", value=str(cfg.get("translate.brief", "") or ""),
                    placeholder="e.g. tech podcast, two friends, casual Hinglish, funny and fast; audience: Indian students",
                    info="Tells the translator what the show is about and how it sounds — both passes use it",
                    lines=2,
                )
                remove_bg = gr.Checkbox(
                    value=str(cfg.get("render.bed", "separated")) == "none",
                    label="Remove background sound",
                    info="Keep only the dubbed voices — off: music and sound effects stay under the dub "
                         "(speech is separated out first, so the original voices never play)",
                    elem_classes="switch",
                )
                lipsync_on = gr.Checkbox(
                    value=bool(cfg.get("lipsync.enabled", False)),
                    label="Lip-sync (re-render the mouth)",
                    info="GPU only (>= 5 GB VRAM): MuseTalk 1.5 on 6-16 GB cards, LatentSync 1.6 on 24 GB. "
                         "The one-line setup installs MuseTalk automatically on a CUDA GPU (or run "
                         "`duborchestra lipsync-setup`); without an engine the plain video is kept and the "
                         "reason is shown in the warnings",
                    elem_classes="switch",
                )
                with gr.Accordion("Speaker diarization — optional: pyannote community-1 (free Hugging Face token)", open=False):
                    hf_status = gr.Markdown(token_markdown(cfg), elem_id="hf-status")
                    with gr.Row():
                        hf_token_in = gr.Textbox(
                            label="Hugging Face token", type="password", scale=5, placeholder="hf_…",
                            info="Optional — the default diarizer (NVIDIA Nemotron 3) needs no token. Free token: "
                                 "accept the terms at huggingface.co/pyannote/speaker-diarization-community-1, "
                                 "create a Read token at huggingface.co/settings/tokens, paste it here. Unlocks "
                                 "pyannote community-1 as fallback (best above 8 speakers). "
                                 "Stored only on this machine (never written to job files).",
                        )
                        hf_save = gr.Button("Save token", scale=1, min_width=110)
                subs = gr.Dropdown(
                    choices=list(SUB_LANG_MAP), value=sub_default_lang, label="Subtitles",
                    info="None / English / Original language / Dub language — None by default",
                )
                srt_file = gr.Checkbox(
                    value=srt_default, label="SRT file",
                    info="ON = subtitles come as a separate .srt file (not burned in) · OFF = subtitles burned into the video",
                    elem_classes="switch", interactive=subs_on,
                )
                sub_position = gr.Dropdown(
                    choices=list(SUB_POSITIONS), value=sub_pos_default, label="Subtitle position",
                    info="3/4 height = three-quarters down the frame, clear of the reel / Shorts bottom UI",
                    interactive=subs_on,
                )
                with gr.Group():
                    sub_preset = gr.Dropdown(choices=list(SUB_PRESETS), value="Netflix", label="Subtitle style",
                                             interactive=subs_on)
                    sub_font = gr.Dropdown(choices=SUB_FONTS, value=sub_font_default, label="Font",
                                           interactive=subs_on)
                    with gr.Row():
                        sub_color = gr.ColorPicker(value=str(cfg.get("subtitles.primary_color", "#FFFFFF")),
                                                   label="Text color", interactive=subs_on)
                        sub_ocolor = gr.ColorPicker(value=str(cfg.get("subtitles.outline_color", "#000000")),
                                                    label="Outline color", interactive=subs_on)
                    sub_size = gr.Slider(24, 96, value=float(cfg.get("subtitles.font_size", 56)), step=2,
                                         label="Font size (at 1080p)", interactive=subs_on)
                    with gr.Row():
                        sub_outline = gr.Slider(0, 8, value=float(cfg.get("subtitles.outline", 3)), step=0.5,
                                                label="Outline width", interactive=subs_on)
                        sub_shadow = gr.Slider(0, 8, value=float(cfg.get("subtitles.shadow", 2)), step=0.5,
                                               label="Shadow", interactive=subs_on)
                btn = gr.Button("Start dubbing", variant="primary", elem_id="start-btn")

        status = gr.Markdown("", elem_id="status-line")
        term = gr.Textbox(show_label=False, lines=14, max_lines=14, interactive=False, visible=False,
                          container=False, elem_id="console-box")

        with gr.Row(visible=False) as result_row:
            with gr.Column(scale=6, min_width=320):
                video_out = gr.Video(label="Dubbed video", interactive=False, height=300)
            with gr.Column(scale=5, min_width=300):
                srt_out = gr.File(label="Subtitles (SRT)")
                report_out = gr.Code(label="Timing report", language="json")

        def run_import(url):
            yield from import_stream(gr, cfg, url)

        subs.change(
            toggle_subs, inputs=subs,
            outputs=[srt_file, sub_position, sub_preset, sub_font, sub_color, sub_ocolor, sub_size,
                     sub_outline, sub_shadow],
        )
        hf_save.click(save_hf_token, inputs=hf_token_in, outputs=[hf_status, hf_token_in])
        hf_token_in.submit(save_hf_token, inputs=hf_token_in, outputs=[hf_status, hf_token_in])
        link_btn.click(run_import, inputs=link_in, outputs=[term, link_status, video_in])
        link_in.submit(run_import, inputs=link_in, outputs=[term, link_status, video_in])
        sub_preset.change(apply_preset, inputs=sub_preset,
                          outputs=[sub_color, sub_ocolor, sub_size, sub_outline, sub_shadow])
        job_event = btn.click(
            run_job,
            inputs=[video_in, src, tgt, tr_style, tr_brief, remove_bg, lipsync_on, subs, srt_file, sub_position,
                    sub_font, sub_color, sub_ocolor, sub_size, sub_outline, sub_shadow],
            outputs=[term, status, video_out, srt_out, report_out, result_row],
        )
        if hostenv.detect_env() != "local":
            # cloud/remote UI: files stay on the server machine -> also save them to the user's own
            # Downloads folder through their browser when the job finishes
            try:
                job_event.then(fn=None, inputs=[video_out, srt_out], js=AUTO_DOWNLOAD_JS)
            except Exception:  # noqa: BLE001 - older Gradio without js-only chained events
                pass

    demo.queue()
    _serve(demo, cfg, launch_kw)


# ---------------------------------------------------------------------------
# Auto-exposure: make the UI show up wherever DubOrchestra is started.
#   local   -> open the browser tab (inbrowser)
#   colab   -> Colab port-proxy window (no tunnel, private)
#   kaggle  -> public cloudflared quick tunnel (fallback: Gradio share, then hint)
#   remote  -> SSH-forward / RunPod hint (or tunnel when asked)
# ---------------------------------------------------------------------------

def exposure(cfg) -> tuple[str, str, int]:
    """(env_kind, plan, port). DUBORCHESTRA_TUNNEL env overrides ui.tunnel; ui.share:true = share mode."""
    env_kind = hostenv.detect_env()
    mode = str(os.environ.get("DUBORCHESTRA_TUNNEL") or cfg.get("ui.tunnel", "auto") or "auto").strip().lower()
    if cfg.get("ui.share") and mode == "auto":
        mode = "share"
    return env_kind, hostenv.expose_plan(env_kind, mode), int(cfg.get("ui.port", 7860))


def _banner(lines: list[str]) -> str:
    bar = "=" * 68
    body = "\n".join([bar, *[f"  {ln}" if ln else "" for ln in lines], bar])
    print(body, flush=True)
    return body


def _tunnel_banner(url: str) -> str:
    return _banner([
        "DubOrchestra UI is live - open this in your browser:",
        "",
        f"    {url}",
        "",
        "Public link: anyone who has it can open the UI while this process runs.",
        "The link is random and dies when you stop this cell / terminal.",
    ])


def _keep_alive(note: str = "", watch=None) -> None:
    """Block the current cell/terminal while the UI server thread is running.

    `watch` is called about once a second (used to notice that the tunnel process died).
    """
    if note:
        print(note, flush=True)
    try:
        while True:
            time.sleep(1.0)
            if watch is not None:
                try:
                    watch()
                except Exception:  # noqa: BLE001 - never let a watcher stop the server
                    pass
    except KeyboardInterrupt:
        print("\n[ui] stopped.", flush=True)


TUNNEL_RESTARTS = 3


def _start_tunnel(port: int, workdir, state: dict | None = None) -> str | None:
    print("[ui] starting a public tunnel (cloudflared quick tunnel, no account needed)...", flush=True)
    url, proc = tunnel.start_quick_tunnel(port, workdir, log=print)
    if state is not None:
        state["proc"] = proc
        state["url"] = url
    if url:
        _tunnel_banner(url)
    return url


def _tunnel_watch(port: int, workdir, state: dict, max_restarts: int = TUNNEL_RESTARTS):
    """Keep-alive hook: cloudflared died (killed / network drop) -> open a fresh link and print its banner."""
    def watch() -> None:
        proc = state.get("proc")
        if proc is None or proc.poll() is None:
            return
        used = int(state.get("restarts", 0))
        if used >= max_restarts:
            if not state.get("gave_up"):
                state["gave_up"] = True
                print(f"[ui] the public tunnel stopped for good (code {proc.returncode}); "
                      "restart the cell to get a new link.", flush=True)
            return
        state["restarts"] = used + 1
        print(f"[ui] the tunnel process stopped (code {proc.returncode}) - opening a new public link "
              f"({state['restarts']}/{max_restarts})...", flush=True)
        _start_tunnel(port, workdir, state)
        if state.get("proc") is None:
            print("[ui] could not reopen the tunnel; the UI is still running on this host only.", flush=True)
    return watch


def _share_fallback(demo, launch_kw: dict) -> bool:
    """Tunnel failed: close the non-blocking server and relaunch with a Gradio share link (blocking)."""
    try:
        demo.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        kw = {k: v for k, v in launch_kw.items() if k not in ("inbrowser", "prevent_thread_lock")}
        kw.update({"share": True, "inbrowser": False})
        print("[ui] requesting a Gradio share link (fallback)...", flush=True)
        demo.launch(**kw)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[ui] share link unavailable ({exc})", flush=True)
        return False


def _in_notebook_kernel() -> bool:
    """True only inside a live IPython kernel. Colab's port proxy (serve_kernel_port_as_window) needs the
    kernel process itself - from a subprocess (the one-line launcher, `!` shell) it would do nothing."""
    try:
        from IPython import get_ipython  # type: ignore
        return get_ipython() is not None
    except Exception:  # noqa: BLE001 - IPython not installed (private venv) -> not a kernel
        return False


def _serve(demo, cfg, launch_kw: dict) -> None:
    env_kind, plan, port = exposure(cfg)
    workdir = cfg.get("workdir", "work") or "work"
    local_url = f"http://127.0.0.1:{port}"
    print(f"[ui] host={env_kind}  exposure={plan}  local={local_url}", flush=True)

    if plan == "browser":
        demo.launch(**launch_kw)              # opens the local browser tab (ui.inbrowser)
        return

    if plan == "hint":
        print(hostenv.remote_hint(port), flush=True)
        demo.launch(**dict(launch_kw, inbrowser=False, share=False))
        return

    if plan == "share":
        kw = dict(launch_kw, share=True, prevent_thread_lock=True,
                  inbrowser=(env_kind == "local" and bool(cfg.get("ui.inbrowser", True))))
        demo.launch(**kw)
        url = getattr(demo, "share_url", None)
        if url:
            _tunnel_banner(url)
        else:
            print("[ui] Gradio did not return a share link - see the log above.", flush=True)
        _keep_alive("[ui] keep this cell / terminal running while you use the UI (Ctrl+C to stop).")
        return

    # Non-blocking launch first: the server is up before we spend time on a tunnel.
    kw = dict(launch_kw, inbrowser=False, share=False, prevent_thread_lock=True)
    demo.launch(**kw)

    if plan == "colab-window":
        if not _in_notebook_kernel():
            print("[ui] not inside the notebook kernel - opening a public tunnel link instead", flush=True)
        else:
            try:
                from google.colab import output as colab_output  # type: ignore
                colab_output.serve_kernel_port_as_window(port)
                print(f"[ui] Colab proxy window opened - the UI is in the new browser tab ({local_url}).", flush=True)
                _keep_alive("[ui] keep this cell running while you use the UI (Ctrl+C to stop).")
                return
            except Exception as exc:  # noqa: BLE001
                print(f"[ui] Colab proxy unavailable ({exc}) - trying a public tunnel instead", flush=True)

    tunnel_state: dict = {}
    if _start_tunnel(port, workdir, tunnel_state):
        _keep_alive("[ui] keep this cell / terminal running while you use the UI (Ctrl+C to stop).",
                    watch=_tunnel_watch(port, workdir, tunnel_state))
        return

    print("[ui] tunnel failed - falling back to a Gradio share link...", flush=True)
    if _share_fallback(demo, launch_kw):
        return

    print(hostenv.remote_hint(port), flush=True)
    _keep_alive("[ui] no public link available; the UI is still running on this host (Ctrl+C to stop).")
