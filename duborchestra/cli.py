"""Command line interface for DubOrchestra."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__, hardware, update
from .config import Config
from .languages import VOXCPM2_LANGS, WHISPER_LANGS, summary
from .pipeline import STAGES, Pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="duborchestra",
        description="Open, fully local dubbing orchestrator (ASR -> diarize -> translate -> clone TTS -> timing solver -> render).",
    )
    p.add_argument("--version", action="version", version=f"duborchestra {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline on a video")
    r.add_argument("--input", "-i", required=True, help="input video file")
    r.add_argument("--config", "-c", default=None, help="config.yaml (see config.example.yaml)")
    r.add_argument("--workdir", "-w", default=None, help="override workdir")
    r.add_argument("--from-stage", dest="from_stage", choices=STAGES, default=None)
    r.add_argument("--to-stage", dest="to_stage", choices=STAGES, default=None)
    r.add_argument("--only", choices=STAGES, default=None, help="run a single stage")
    r.add_argument("--force", action="store_true", help="ignore cached artifacts")

    u = sub.add_parser("ui", help="launch the Gradio web UI")
    u.add_argument("--config", "-c", default=None)
    u.add_argument("--port", type=int, default=None)
    u.add_argument("--share", action="store_true", help="ask Gradio for a public share link")

    up = sub.add_parser("update", help="update DubOrchestra from its git remote (pulls + reinstalls deps if needed)")
    up.add_argument("--config", "-c", default=None)
    up.add_argument("--check", action="store_true", help="only report whether an update is available")

    d = sub.add_parser("doctor", help="check this machine: GPU, ffmpeg, packages, auto profile, update status")
    d.add_argument("--config", "-c", default=None)

    sub.add_parser("stages", help="list pipeline stages")
    sub.add_parser("langs", help="show language coverage")
    return p


def _load_cfg(args) -> Config:
    cfg = Config.load(getattr(args, "config", None))
    if getattr(args, "workdir", None):
        cfg.set("workdir", args.workdir)
    if getattr(args, "config", None):
        cfg.resolve_paths(Path(args.config).resolve().parent)
    return cfg


def doctor(cfg) -> int:
    info = hardware.detect()
    prof = hardware.resolve(copy.deepcopy(cfg), info)
    g = info["gpu"]
    print(f"DubOrchestra {__version__} - doctor")
    print(f"python : {platform.python_version()}  ({sys.executable})")
    print(f"system : {info['os']} {info['machine']}  |  {info['cpu_count']} CPU cores  |  {info['ram_gb']} GB RAM")
    if g["kind"] == "cuda":
        print(f"gpu    : {g['name']}  {g['vram_gb']} GB VRAM  (torch {g.get('torch') or '?'}, CUDA {g.get('torch_cuda') or '?'})")
    elif g["kind"] == "mps":
        print("gpu    : Apple Silicon GPU (MPS) - the pipeline runs in CPU mode")
    else:
        extra = f"  (nvidia-smi sees {g['nvidia_smi']}, but torch has no CUDA build)" if g.get("nvidia_smi") else ""
        print(f"gpu    : none{extra}")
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
    for mod, role in (("faster_whisper", "asr"), ("pyannote.audio", "diarize"), ("llama_cpp", "translate (GGUF)"),
                      ("voxcpm", "tts voice clone"), ("edge_tts", "tts draft"), ("scenedetect", "shot detection"),
                      ("gradio", "web ui"), ("huggingface_hub", "model downloads")):
        try:
            ok = importlib.util.find_spec(mod) is not None
        except Exception:  # noqa: BLE001
            ok = False
        print(f"  [{'x' if ok else ' '}] {mod:<16} {role}")
    print(f"profile: {hardware.describe(prof)}")
    try:
        res = update.check(update.project_root(), cfg, do_fetch=True)
        print(f"update : {res.get('status')} - {res.get('message', '')}  "
              f"(mode={cfg.get('update.mode')}, channel={cfg.get('update.channel')})")
    except Exception as exc:  # noqa: BLE001
        print(f"update : check failed ({exc})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "stages":
        for i, s in enumerate(STAGES, start=1):
            print(f"{i}. {s}")
        return 0

    if args.cmd == "langs":
        print(summary())
        print("voice-cloned targets:", ", ".join(f"{k}={v}" for k, v in VOXCPM2_LANGS.items()))
        print(f"whisper source languages ({len(WHISPER_LANGS)}):", " ".join(WHISPER_LANGS))
        return 0

    cfg = _load_cfg(args)

    if args.cmd == "doctor":
        return doctor(cfg)

    if args.cmd == "update":
        res = update.check(update.project_root(), cfg) if args.check else update.manual_update(cfg)
        print(f"[update] {res.get('status')}: {res.get('message', '')}")
        if res.get("status") == "updated":
            print("Restart any running DubOrchestra command to pick up the new code.")
        return 0

    # guarded auto-update BEFORE any work starts (never blocks a job if it fails)
    if args.cmd in ("run", "ui") and not os.environ.get("DUBORCHESTRA_NO_UPDATE"):
        try:
            res = update.auto_update(cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"[update] skipped ({exc})")
            res = {}
        if res.get("applied"):
            print(f"[update] {res.get('message', 'updated')} - restarting with the new version")
            sys.stdout.flush()
            if not os.environ.get("DUBORCHESTRA_REEXEC"):
                os.environ["DUBORCHESTRA_REEXEC"] = "1"
                argv2 = list(argv) if argv is not None else sys.argv[1:]
                os.execv(sys.executable, [sys.executable, "-m", "duborchestra", *argv2])
        elif res.get("status") in ("needs_manual", "update_available", "diverged", "rolled_back", "dirty", "error"):
            print(f"[update] {res.get('message', res.get('status'))}")

    if args.cmd == "run":
        pipe = Pipeline(cfg, args.input, force=args.force)
        out = pipe.run(only=args.only, from_stage=args.from_stage, to_stage=args.to_stage)
        print(f"\nDone -> {out}")
        return 0

    if args.cmd == "ui":
        if args.port:
            cfg.set("ui.port", args.port)
        if args.share:
            cfg.set("ui.share", True)
        from .ui.app import launch

        launch(cfg)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
