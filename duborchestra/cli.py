"""Command line interface for DubOrchestra.

Plug and play:
    duborchestra                 -> launches the localhost web UI (default command)
    duborchestra run -i ep.mp4   -> run the pipeline
    duborchestra fetch <url>     -> import a YouTube video into the workdir (YouTube links only)

Before EVERY job (run / ui / fetch, and each UI job in its own process) DubOrchestra:
    1. checks for an update and applies it if safe (skipped while a job is running),
       then re-executes itself on the new code;
    2. pip-installs missing stage dependencies into this venv (opt-out with
       DUBORCHESTRA_NO_INSTALL=1 or deps.auto_install: false);
    3. resolves the per-stage hardware plan and starts the job under a job lock
       (no update can happen while it runs).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__, deps, hardware, python_cmd, update
from .config import Config
from .languages import DUB_LANGS, WHISPER_LANGS, dub_coverage, summary
from .pipeline import STAGES
from .universal import UniversalDubber


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="duborchestra",
        description="Open, fully local dubbing orchestrator (ASR -> diarize -> translate -> clone TTS -> timing solver -> render). "
                    "With no command it launches the web UI.",
    )
    p.add_argument("--version", action="version", version=f"duborchestra {__version__}")
    sub = p.add_subparsers(dest="cmd", required=False)

    r = sub.add_parser("run", help="run the pipeline on a video")
    r.add_argument("--input", "-i", required=True, help="input video file")
    r.add_argument("--config", "-c", default=None, help="config.yaml (see config.example.yaml)")
    r.add_argument("--workdir", "-w", default=None, help="override workdir")
    r.add_argument("--from-stage", dest="from_stage", choices=STAGES, default=None)
    r.add_argument("--to-stage", dest="to_stage", choices=STAGES, default=None)
    r.add_argument("--only", choices=STAGES, default=None, help="run a single stage")
    r.add_argument("--force", action="store_true", help="ignore cached artifacts")
    r.add_argument("--source", default=None, help="source language code (default: config source_lang, usually auto)")
    r.add_argument("--target", default=None, help="dub language code, e.g. hi, zh, bn, ur (default: config target_lang)")
    r.add_argument("--remove-bg", dest="remove_bg", action="store_true",
                   help="keep only the dubbed voices (render.bed: none)")
    r.add_argument("--subtitles", choices=("none", "english", "source", "target"), default=None,
                   help="subtitle language: none | english | source (original) | target (dub language)")
    r.add_argument("--srt-file", dest="srt_file", action="store_true",
                   help="deliver subtitles as dub.srt only - do not burn them into the video")
    r.add_argument("--no-chunk", dest="no_chunk", action="store_true",
                   help="never split a long video into pieces (single pass, needs more memory/time in one run)")
    r.add_argument("--lipsync", dest="lipsync", action="store_true",
                   help="re-render the speaker's mouth to the dub (lipsync.enabled: true; auto engine by VRAM)")

    u = sub.add_parser("ui", help="launch the Gradio web UI (default when no command is given)")
    u.add_argument("--config", "-c", default=None)
    u.add_argument("--port", type=int, default=None)
    u.add_argument("--share", action="store_true", help="ask Gradio for a public share link")
    u.add_argument("--tunnel", choices=("auto", "off", "cloudflared", "share"), default=None,
                   help="how to expose the UI: auto (browser / Colab proxy / cloudflared on Kaggle / hint), "
                        "off (local only), cloudflared (public HTTPS link), share (Gradio share link)")

    f = sub.add_parser("fetch", help="import a YouTube video into the workdir for dubbing (YouTube links only)")
    f.add_argument("url", help="YouTube video URL (watch / shorts / live / youtu.be)")
    f.add_argument("--config", "-c", default=None)
    f.add_argument("--workdir", "-w", default=None)
    f.add_argument("--force", action="store_true", help="download again even if already imported")

    up = sub.add_parser("update", help="update DubOrchestra from its git remote (pulls + reinstalls deps if needed)")
    up.add_argument("--config", "-c", default=None)
    up.add_argument("--check", action="store_true", help="only report whether an update is available")

    d = sub.add_parser("doctor", help="check this machine: GPU, torch/llama builds, ffmpeg, packages, per-stage plan, update")
    d.add_argument("--config", "-c", default=None)
    d.add_argument("--install-gpu", action="store_true", help="pip-install the PyTorch wheel that matches this GPU")
    d.add_argument("--yes", action="store_true", help="do not ask before the GPU wheel download")

    tk = sub.add_parser("token", help="save / check an optional free Hugging Face token (unlocks pyannote community-1 as a second diarizer; the default Nemotron 3 diarizer needs no token)")
    tk.add_argument("value", nargs="?", default=None, help="the token (hf_...) to save; omit to show the current status")
    tk.add_argument("--clear", action="store_true", help="remove the saved token")

    ls = sub.add_parser("lipsync-setup",
                        help="install the built-in lip-sync engine (MuseTalk 1.5) into its own venv so the "
                             "Lip-sync toggle works on a CUDA GPU (6-16 GB cards; ~12 GB disk, one time)")
    ls.add_argument("--config", "-c", default=None)
    ls.add_argument("--dir", default=None,
                    help="where the MuseTalk checkout goes (default: lipsync.repo_dir or <home>/engines; "
                         "on Kaggle use --dir /kaggle/temp/engines to stay off the 20 GB working quota)")
    ls.add_argument("--check", action="store_true", help="only verify an existing install (no downloads)")
    ls.add_argument("--no-save", dest="no_save", action="store_true",
                    help="do not write lipsync.repo_dir / lipsync.python into config.yaml")

    sub.add_parser("stages", help="list pipeline stages")
    sub.add_parser("langs", help="show language coverage")
    sub.add_parser("models", help="list the model registry with licenses (permissive vs non-commercial / student mode)")
    return p


def _cfg_file_sets(path, key: str) -> bool:
    """True when the YAML config file explicitly defines the top-level `key`."""
    if not path:
        return False
    try:
        return bool(re.search(rf"^{key}\s*:", Path(path).read_text(encoding="utf-8", errors="ignore"), flags=re.M))
    except OSError:
        return False


def _load_cfg(args) -> Config:
    path = getattr(args, "config", None)
    if not path:
        for cand in (Path("config.yaml"), update.project_root() / "config.yaml"):
            if cand.exists():
                path = str(cand)
                break
    cfg = Config.load(path)
    if getattr(args, "workdir", None):
        cfg.set("workdir", args.workdir)
    elif os.environ.get("DUBORCHESTRA_WORKDIR") and not _cfg_file_sets(path, "workdir"):
        # default workdir set by the one-line bootstrap (e.g. ~/.duborchestra/work, /kaggle/temp/work)
        cfg.set("workdir", os.environ["DUBORCHESTRA_WORKDIR"])
    if path:
        cfg.resolve_paths(Path(path).resolve().parent)
    return cfg


def _apply_run_overrides(cfg, args) -> None:
    """Apply the `run` CLI flags that mirror the UI options (language, background, subtitles, SRT file)."""
    if getattr(args, "source", None):
        cfg.set("source_lang", args.source)
    if getattr(args, "target", None):
        cfg.set("target_lang", args.target)
    if getattr(args, "remove_bg", False):
        cfg.set("render.bed", "none")
    if getattr(args, "subtitles", None):
        cfg.set("subtitles.language", args.subtitles)
    if getattr(args, "srt_file", False):
        cfg.set("subtitles.burn", False)
    if getattr(args, "no_chunk", False):
        cfg.set("chunk.enabled", False)
    if getattr(args, "lipsync", False):
        cfg.set("lipsync.enabled", True)


def _selected_stages(args) -> list[str]:
    names = list(STAGES)
    if getattr(args, "only", None):
        return [args.only]
    if getattr(args, "from_stage", None):
        names = names[names.index(args.from_stage):]
    if getattr(args, "to_stage", None):
        names = names[: names.index(args.to_stage) + 1]
    return names


def doctor(cfg, install_gpu: bool = False, yes: bool = False) -> int:
    if install_gpu:
        res = deps.ensure_gpu(cfg, yes=yes)
        print(f"[deps] {res.get('status')}: {res.get('message', '')}")
        if res.get("status") not in ("installed", "noop", "cancelled", "needs_yes"):
            return 1
    info = hardware.detect()
    prof = hardware.resolve(copy.deepcopy(cfg), info)
    g, ti, ll = info["gpu"], info["torch"], info["llama"]
    print(f"DubOrchestra {__version__} - doctor")
    print(f"python : {platform.python_version()}  ({sys.executable})")
    print(f"system : {info['os']} {info['machine']}  |  {info['cpu_count']} CPU cores  |  {info['ram_gb']} GB RAM")
    if g["vendor"] == "none":
        print("gpu    : none detected")
    else:
        drv = "driver ok" if g.get("driver_ok") else "NO working driver (install it from the vendor / Windows Update)"
        cc = f"  compute {g['compute_cap']}" if g.get("compute_cap") else ""
        print(f"gpu    : {g['vendor']}  {g['name']}  {g['vram_gb']} GB{cc}  [{drv}]")
    if ti.get("installed"):
        print(f"torch  : {ti.get('version')}  build={ti.get('build')}  (cuda={ti.get('cuda')} hip={ti.get('hip')} "
              f"xpu={ti.get('xpu')})  -> device={ti.get('device')}")
    else:
        print("torch  : not installed")
    print(f"llama  : installed={ll.get('installed')}  gpu_offload={ll.get('gpu_offload')}  backend={ll.get('backend')}")
    ff = shutil.which("ffmpeg")
    if ff:
        try:
            ver = subprocess.run([ff, "-version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
            fl = subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10).stdout
            print(f"ffmpeg : {ver.split('Copyright')[0].strip()}  |  libass subtitle burn-in: {'yes' if ' ass ' in fl else 'NO'}")
        except Exception as exc:  # noqa: BLE001
            print(f"ffmpeg : found but failed to run ({exc})")
    else:
        print("ffmpeg : NOT FOUND - install ffmpeg and put it on PATH")
    print("packages:")
    for mod, role in (("faster_whisper", "asr"), ("onnxruntime", "diarize (Nemotron 3, token-free default)"),
                      ("pyannote.audio", "diarize (pyannote community-1, optional HF token)"),
                      ("sherpa_onnx", "diarize (token-free)"), ("llama_cpp", "translate (GGUF)"),
                      ("voxcpm", "tts voice clone"), ("edge_tts", "tts draft"), ("scenedetect", "shot detection"),
                      ("gradio", "web ui"), ("huggingface_hub", "model downloads")):
        print(f"  [{'x' if deps.is_installed(mod) else ' '}] {mod:<16} {role}")
    print(f"profile: {hardware.describe(prof)}")
    try:
        from .stages import lipsync as lip
        eng, why = lip.choose_engine(cfg, info=info)
        if eng in ("musetalk", "latentsync"):
            print(f"lipsync: {eng} ({lip.find_repo(cfg, eng)})  enabled={cfg.get('lipsync.enabled')}")
        elif eng == "command":
            print(f"lipsync: custom lipsync.command  enabled={cfg.get('lipsync.enabled')}")
        else:
            print(f"lipsync: none - {why}  enabled={cfg.get('lipsync.enabled')}")
    except Exception as exc:  # noqa: BLE001 - doctor never dies on one check
        print(f"lipsync: check failed ({exc})")
    plan = hardware.wheel_plan(info, cfg)
    if plan:
        print(f"gpu fix: {plan['reason']}  ->  duborchestra doctor --install-gpu")
    try:
        res = update.check(update.project_root(), cfg, do_fetch=True)
        print(f"update : {res.get('status')} - {res.get('message', '')}  "
              f"(mode={cfg.get('update.mode')}, channel={cfg.get('update.channel')})")
    except Exception as exc:  # noqa: BLE001
        print(f"update : check failed ({exc})")
    return 0


def _before_job(cfg, raw_argv: list[str], stages: list[str], log=print) -> dict:
    """Everything that must happen BEFORE a job starts: guarded update, then dependency install."""
    # 1) guarded auto-update (never while a job is running)
    if not os.environ.get("DUBORCHESTRA_NO_UPDATE"):
        try:
            res = update.auto_update(cfg)
        except Exception as exc:  # noqa: BLE001
            log(f"[update] skipped ({exc})")
            res = {}
        if res.get("applied") and not os.environ.get("DUBORCHESTRA_REEXEC"):
            log(f"[update] {res.get('message', 'updated')} - restarting with the new version")
            sys.stdout.flush()
            os.environ["DUBORCHESTRA_REEXEC"] = "1"
            os.execv(sys.executable, python_cmd(*raw_argv))
        elif res.get("status") in ("needs_manual", "update_available", "diverged", "rolled_back", "dirty", "error", "busy"):
            log(f"[update] {res.get('message', res.get('status'))}")
        # the loop guard is only for the re-exec right after an update; never leak it into child jobs
        # (a UI server that updated once would otherwise stop its later jobs from re-exec'ing on updates)
        os.environ.pop("DUBORCHESTRA_REEXEC", None)
    # 2) auto-install missing dependencies into this venv (never system Python, never drivers)
    try:
        out = deps.ensure(cfg, stages, log=log)
    except Exception as exc:  # noqa: BLE001
        log(f"[deps] skipped ({exc})")
        out = {}
    if out.get("installed"):
        log(f"[deps] installed: {', '.join(out['installed'])}")
        if not os.environ.get("DUBORCHESTRA_DEPS_REEXEC"):
            # pip may have replaced a library this process already imported (numpy, torch, ...):
            # old compiled core + new .py files -> never continue the job in this process
            log("[deps] restarting in a fresh interpreter (packages were installed)")
            sys.stdout.flush()
            os.environ["DUBORCHESTRA_DEPS_REEXEC"] = "1"
            os.execv(sys.executable, python_cmd(*raw_argv))
    os.environ.pop("DUBORCHESTRA_DEPS_REEXEC", None)      # never leaks into child jobs
    if out.get("failed"):
        log(f"[deps] could not install: {', '.join(out['failed'])}")
    return out


def _token_cmd(args) -> int:
    """`duborchestra token [hf_...] [--clear]`: save/verify the optional free HF token (pyannote community-1 fallback)."""
    from . import hftoken

    if getattr(args, "clear", False):
        removed = hftoken.clear_token()
        print("[token] saved token removed" if removed else "[token] no saved token to remove")
        return 0
    tok = (getattr(args, "value", None) or "").strip()
    if tok:
        res = hftoken.check_token(tok)
        if res.get("ok") or res.get("unverified"):
            try:
                path = hftoken.save_token(tok)
            except ValueError as exc:
                print(f"[token] {exc}")
                return 1
            print(f"[token] saved to {path}")
        print(f"[token] {res['message']}")
        return 0 if (res.get("ok") or res.get("unverified")) else 1
    st = hftoken.status()
    if not st["has_token"]:
        print("[token] no Hugging Face token set - the default diarizer (NVIDIA Nemotron 3, token-free) works without one")
        print("[token] optional: a free token unlocks pyannote community-1 as a second diarizer (best above 8 speakers): accept "
              "https://huggingface.co/pyannote/speaker-diarization-community-1, create a Read token at "
              "https://huggingface.co/settings/tokens, then run: duborchestra token hf_...")
        return 0
    res = hftoken.check_token(hftoken.load_token())
    print(f"[token] source: {st['source']} ({st['masked']})")
    print(f"[token] {res['message']}")
    return 0 if res.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = build_parser().parse_args(raw_argv)
    if args.cmd is None:                    # plug and play: `duborchestra` -> web UI
        args.cmd = "ui"
        args.config, args.port, args.share, args.tunnel = None, None, False, None

    if args.cmd == "stages":
        for i, s in enumerate(STAGES, start=1):
            print(f"{i}. {s}")
        return 0

    if args.cmd == "langs":
        print(summary())
        print("dub languages and the voice models that cover them (clone first, then draft):")
        for code in sorted(DUB_LANGS, key=lambda c: DUB_LANGS[c].lower()):
            print(f"  {code} - {DUB_LANGS[code]}: {', '.join(dub_coverage(code))}")
        print(f"whisper source languages ({len(WHISPER_LANGS)}):", " ".join(WHISPER_LANGS))
        return 0

    if args.cmd == "models":
        from .registry import table
        for line in table(Config()):
            print(line)
        print("set models.license: any in config.yaml (student mode) to allow the non-commercial entries")
        return 0

    cfg = _load_cfg(args)

    if args.cmd == "token":
        return _token_cmd(args)

    if args.cmd == "doctor":
        return doctor(cfg, install_gpu=bool(getattr(args, "install_gpu", False)), yes=bool(getattr(args, "yes", False)))

    if args.cmd == "lipsync-setup":
        from . import lipsync_setup
        return lipsync_setup.cli(args, cfg)

    if args.cmd == "update":
        res = update.check(update.project_root(), cfg) if args.check else update.manual_update(cfg)
        print(f"[update] {res.get('status')}: {res.get('message', '')}")
        if res.get("status") == "updated":
            print("Restart any running DubOrchestra command to pick up the new code.")
        return 0

    if args.cmd == "fetch":
        from . import fetch as fetch_mod
        _before_job(cfg, raw_argv, ["fetch"])
        wd = Path(cfg.get("workdir", "work"))
        if not wd.is_absolute():
            wd = update.project_root() / wd
        res = fetch_mod.fetch(args.url, wd, log=print, max_height=int(cfg.get("import.max_height", 0) or 0),
                              force=bool(args.force))
        if res.get("ok"):
            print(f"IMPORTED {res['path']}")
            return 0
        print(f"[fetch] {res.get('error')}")
        return 1

    if args.cmd == "run":
        _apply_run_overrides(cfg, args)
        stages = _selected_stages(args)
        _before_job(cfg, raw_argv, stages)
        hardware.resolve(cfg)
        try:
            with update.job_lock():
                dub = UniversalDubber(cfg, args.input, force=args.force)
                out = dub.run(only=args.only, from_stage=args.from_stage, to_stage=args.to_stage)
        except Exception as exc:  # noqa: BLE001 - one clean line, then the traceback for the log
            print(f"[error] {type(exc).__name__}: {exc}", flush=True)
            raise
        print(f"\nDone -> {out.get('final') if isinstance(out, dict) else out}")
        return 0

    if args.cmd == "ui":
        _before_job(cfg, raw_argv, ["ui"])
        if args.port:
            cfg.set("ui.port", args.port)
        if args.share:
            cfg.set("ui.share", True)
        if getattr(args, "tunnel", None):
            cfg.set("ui.tunnel", args.tunnel)
        from .ui.app import launch

        launch(cfg)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
