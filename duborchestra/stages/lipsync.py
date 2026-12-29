"""Lip-sync step: re-render the speaker's mouth to the dubbed audio.

Two ways to run it (config `lipsync`):

  * built-in engines (`lipsync.backend: auto|musetalk|latentsync`): DubOrchestra builds the exact
    command line for the checkout you already cloned and writes its inference config:
      MuseTalk 1.5 (MIT, ~4-7 GB VRAM, 256 px face crop, real-time)  -> 6 / 8 / 12 / 16 GB cards
      LatentSync 1.5 (8 GB with DeepCache) / 1.6 (18 GB, 512 px)     -> 8-16 GB (1.5) / 24 GB (1.6)
    `auto` picks the engine from the detected VRAM (hardware.lipsync_engine) and the checkouts it
    finds (`lipsync.repo_dir`, the current folder, the project folder, home).
  * `lipsync.command` - any other local tool through an argv template with {video} {audio} {out}
    {workdir} {plan} placeholders (always wins over `backend` when non-empty).

For the built-in engines the raw engine video is re-muxed with the dub audio mix (the same wav that
was muxed into final.mp4), so the delivered mouth-synced video always carries the exact dub track.
`{plan}` is the path of lipsync_plan.json (written next to the video): the shots (orig/new
start/end, speed) and every dub line (id, speaker, new_start, new_end), so a tool can crop the
active speaker per shot instead of re-rendering every face. This step never fails the job: a missing
tool, missing weights, a non-zero exit or a missing output keeps the non-lip-synced video and
records why in the render report / QA warnings.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .. import hardware
from ..utils import bin_path, save_json

ENGINE_HINTS = {
    "musetalk": ("run `duborchestra lipsync-setup` (clones MuseTalk, downloads the weights, builds its own "
                 "venv) - or clone https://github.com/TMElyralab/MuseTalk, run `sh download_weights.sh`, then "
                 "set lipsync.repo_dir (and lipsync.python if the engine lives in its own venv)"),
    "latentsync": ("clone https://github.com/bytedance/LatentSync, run `source setup_env.sh`, then set "
                   "lipsync.repo_dir (and lipsync.python if the engine lives in its own venv)"),
}
ENGINE_DIRS = {
    "musetalk": ("MuseTalk", "musetalk", "MuseTalk-1.5", "MuseTalk1.5"),
    "latentsync": ("LatentSync", "latentsync", "LatentSync-1.5", "LatentSync-1.6"),
}
ENGINE_MIN_VRAM = {"musetalk": 4.5, "latentsync": 8.0}     # GB; LatentSync 1.6 needs 18 GB (picked at 24g tier)
ENGINE_ORDER = {"musetalk": ("musetalk", "latentsync"), "latentsync": ("latentsync", "musetalk")}


def _engine_hint(engine: str) -> str:
    return ENGINE_HINTS.get(engine, "set lipsync.repo_dir to a MuseTalk / LatentSync checkout")


def _num(cfg, key: str, default: float) -> float:
    v = cfg.get(key, default)
    try:
        return float(default if v is None or v == "" else v)
    except (TypeError, ValueError):
        return float(default)


def _vram_of(info: dict | None) -> tuple[float, str]:
    gpu = (info or {}).get("gpu") or {}
    try:
        vram = float(gpu.get("vram_gb") or 0.0)
    except (TypeError, ValueError):
        vram = 0.0
    return vram, str(gpu.get("vendor", "none") or "none")


# ------------------------------------------------------------------ engine discovery
def repo_roots(cfg) -> list[Path]:
    """Folders searched for a MuseTalk / LatentSync checkout: lipsync.repo_dir, the current folder,
    the project folder (and its parent), home."""
    roots: list[Path] = []
    rd = str(cfg.get("lipsync.repo_dir", "") or "").strip()
    if rd:
        roots.append(Path(rd).expanduser())
    proj = Path(__file__).resolve().parents[2]
    roots += [Path.cwd(), proj, proj.parent, Path.home()]
    try:                                      # `duborchestra lipsync-setup` installs into <home>/engines
        from ..bootstrap import home_dir
        roots += [home_dir() / "engines", home_dir().parent / "engines"]
    except Exception:  # noqa: BLE001 - path discovery must never break engine lookup
        pass
    out: list[Path] = []
    for r in roots:
        try:
            r = r.resolve()
        except OSError:
            continue
        if r not in out:
            out.append(r)
    return out


def _is_repo(path: Path, engine: str) -> bool:
    """True when `path` is a MuseTalk (scripts/inference.py + musetalk/) or LatentSync (scripts/inference.py
    + latentsync/) checkout. The package folder tells them apart: MuseTalk has a configs/ folder too."""
    try:
        return (path / "scripts" / "inference.py").is_file() and (path / engine).is_dir()
    except OSError:
        return False


def find_repo(cfg, engine: str) -> Path | None:
    """The MuseTalk / LatentSync checkout for `engine` (lipsync.repo_dir may be the repo or its parent)."""
    names = ENGINE_DIRS.get(engine, ())
    for root in repo_roots(cfg):
        for cand in (root, *(root / n for n in names)):
            if _is_repo(cand, engine):
                return cand
    return None


def choose_engine(cfg, info: dict | None = None) -> tuple[str, str]:
    """(engine, reason): 'command' | 'musetalk' | 'latentsync' | '' and why nothing can run ('' = ok)."""
    cmd = cfg.get("lipsync.command") or []
    if isinstance(cmd, str):
        cmd = [cmd]
    if [x for x in cmd if str(x).strip()]:
        return "command", ""
    backend = str(cfg.get("lipsync.backend", "auto") or "auto").strip().lower()
    if backend in ("off", "none", "disabled", "false", "no", "0"):
        return "", "lipsync.backend is off"
    explicit = ""
    if backend.startswith("muse"):
        explicit = "musetalk"
    elif backend.startswith("latent"):
        explicit = "latentsync"
    if explicit:
        if find_repo(cfg, explicit) is None:
            return "", f"{explicit} repo not found - {_engine_hint(explicit)}"
        return explicit, ""
    # auto: pick from the VRAM tier, then the first engine that is actually installed
    if info is None:
        info = hardware.detect()
    vram, vendor = _vram_of(info)
    pref = hardware.lipsync_engine(vram, vendor)
    if not pref:
        return "", (f"auto lip-sync needs a CUDA GPU with >= {ENGINE_MIN_VRAM['musetalk']:.1f} GB VRAM "
                    f"(detected {vendor} {vram:.1f} GB) - set lipsync.command or lipsync.backend to force one")
    for eng in ENGINE_ORDER[pref]:
        if vram < ENGINE_MIN_VRAM[eng]:
            continue
        if find_repo(cfg, eng) is not None:
            return eng, ""
    installed = [e for e in ("musetalk", "latentsync") if find_repo(cfg, e) is not None]
    if installed:
        return "", (f"the installed lip-sync engine(s) {', '.join(installed)} do not fit {vram:.1f} GB VRAM - "
                    f"{_engine_hint(pref)}")
    return "", f"no lip-sync engine installed - {_engine_hint(pref)}"


def musetalk_version(repo: Path, cfg) -> str:
    """'v15' (MuseTalk 1.5, default) or 'v1' (MuseTalk 1.0)."""
    m = str(cfg.get("lipsync.model", "auto") or "auto").strip().lower()
    m = m.lstrip("v").replace(".", "").replace("_", "").replace("-", "")
    if m in ("1", "10"):
        return "v1"
    if m in ("15",):
        return "v15"
    if (repo / "models" / "musetalkV15" / "unet.pth").is_file():
        return "v15"
    if (repo / "models" / "musetalk" / "pytorch_model.bin").is_file():
        return "v1"
    return "v15"


def latentsync_version(repo: Path, cfg, vram_gb: float = 0.0) -> str:
    """'1.6' (512 px, needs ~18 GB) or '1.5' (256 px, 8 GB with DeepCache)."""
    m = str(cfg.get("lipsync.model", "auto") or "auto").strip().lower()
    m = m.replace("latentsync", "").lstrip("v-").replace(".", "").replace("_", "").replace("-", "")
    if m == "15":
        return "1.5"
    if m == "16":
        return "1.6"
    if vram_gb >= 18.0 and (repo / "configs" / "unet" / "stage2_512.yaml").is_file():
        return "1.6"
    return "1.5"


def _ffmpeg_dir() -> str:
    p = bin_path("ffmpeg")
    try:
        return str(Path(p).resolve().parent) if Path(p).is_absolute() else ""
    except OSError:
        return ""


def _engine_env() -> dict:
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def engine_invocation(cfg, engine: str, video, audio, out, workdir, plan_path=None,
                      info: dict | None = None) -> dict:
    """Build the argv for a built-in engine (cwd = its repo) or return {'reason': ...}.

    Returns {"cmd", "cwd", "env", "backend", "raw": Path | None, "result_dir": Path | None, "reason": ""}.
    `raw` is the engine's own video (LatentSync writes it directly); MuseTalk's result is picked from
    `result_dir` after the run. `out` is filled by the caller after re-muxing the dub audio.
    """
    video = Path(video).resolve()
    audio = Path(audio).resolve()
    out = Path(out).resolve()
    workdir = Path(workdir).resolve()
    repo = find_repo(cfg, engine)
    if repo is None:
        return {"reason": f"{engine} repo not found - {_engine_hint(engine)}"}
    vram, _vendor = _vram_of(info if info is not None else hardware.detect())
    py = str(cfg.get("lipsync.python", "") or "").strip() or sys.executable
    work = workdir / "lipsync"
    work.mkdir(parents=True, exist_ok=True)
    if engine == "musetalk":
        return _musetalk_invocation(cfg, repo, py, video, audio, work, vram)
    if engine == "latentsync":
        return _latentsync_invocation(cfg, repo, py, video, audio, work, vram)
    return {"reason": f"unknown lip-sync engine '{engine}'"}


def _musetalk_invocation(cfg, repo: Path, py: str, video: Path, audio: Path, work: Path, vram: float) -> dict:
    version = musetalk_version(repo, cfg)
    if version == "v15":
        unet = repo / "models" / "musetalkV15" / "unet.pth"
        unet_cfg = repo / "models" / "musetalkV15" / "musetalk.json"
    else:
        unet = repo / "models" / "musetalk" / "pytorch_model.bin"
        unet_cfg = repo / "models" / "musetalk" / "musetalk.json"
    if not unet.is_file() or not unet_cfg.is_file():
        missing = unet if not unet.is_file() else unet_cfg
        return {"reason": f"MuseTalk weights missing: {missing.relative_to(repo).as_posix()} "
                          f"(run `sh download_weights.sh` in {repo})"}
    result_dir = work / "musetalk_out"
    if result_dir.exists():
        shutil.rmtree(result_dir, ignore_errors=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work / "musetalk_inference.yaml"
    # MuseTalk reads one task per yaml entry; result_name is used verbatim as the output file name
    # under <result_dir>/<version>/ (so it needs the .mp4 extension).
    cfg_path.write_text(
        "task_0:\n"
        f"  video_path: {json.dumps(video.as_posix())}\n"
        f"  audio_path: {json.dumps(audio.as_posix())}\n"
        "  result_name: \"lipsync_raw.mp4\"\n",
        encoding="utf-8",
    )
    batch = int(_num(cfg, "lipsync.batch_size", 0))
    if batch <= 0:
        batch = 4 if vram < 8.0 else 8      # 6 GB cards: batch 4 keeps MuseTalk inside VRAM
    try:
        src = (repo / "scripts" / "inference.py").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        src = ""
    modern = "--parsing_mode" in src and "--version" in src     # MuseTalk 1.5 CLI
    cmd = [
        py, "-m", "scripts.inference",
        "--inference_config", str(cfg_path),
        "--result_dir", str(result_dir),
        "--unet_model_path", str(unet),
        "--unet_config", str(unet_cfg),
        "--batch_size", str(batch),
    ]
    if bool(cfg.get("lipsync.float16", True)):
        cmd.append("--use_float16")
    ffdir = _ffmpeg_dir()
    if ffdir:
        cmd += ["--ffmpeg_path", ffdir]
    if modern:
        cmd += [
            "--version", version,             # MuseTalk 1.5 expects "v15" / "v1"
            "--parsing_mode", str(cfg.get("lipsync.parsing_mode", "jaw") or "jaw"),
            "--extra_margin", str(int(_num(cfg, "lipsync.extra_margin", 10))),
        ]
    return {
        "cmd": cmd, "cwd": str(repo), "env": _engine_env(),
        "backend": f"musetalk-{'1.5' if version == 'v15' else '1.0'}",
        "raw": None, "result_dir": result_dir, "reason": "",
    }


def _latentsync_invocation(cfg, repo: Path, py: str, video: Path, audio: Path, work: Path, vram: float) -> dict:
    version = latentsync_version(repo, cfg, vram)
    cfg_rel = "configs/unet/stage2_512.yaml" if version == "1.6" else "configs/unet/stage2.yaml"
    cfg_path = repo / cfg_rel
    ckpt = repo / "checkpoints" / "latentsync_unet.pt"
    if not cfg_path.is_file():
        return {"reason": f"LatentSync {version} config missing: {cfg_rel} "
                          f"(set lipsync.model: 1.5 or update the LatentSync checkout)"}
    if not ckpt.is_file():
        return {"reason": f"LatentSync weights missing: checkpoints/latentsync_unet.pt "
                          f"(run `source setup_env.sh` in {repo})"}
    whisper = repo / "checkpoints" / "whisper"
    if not whisper.is_dir() or not any(whisper.glob("*.pt")):
        return {"reason": f"LatentSync whisper checkpoint missing: checkpoints/whisper/*.pt "
                          f"(run `source setup_env.sh` in {repo})"}
    raw = work / "latentsync_raw.mp4"
    if raw.exists():
        try:
            raw.unlink()
        except OSError:
            pass
    cmd = [
        py, "-m", "scripts.inference",
        "--unet_config_path", str(cfg_path),
        "--inference_ckpt_path", str(ckpt),
        "--inference_steps", str(int(_num(cfg, "lipsync.steps", 20))),
        "--guidance_scale", str(_num(cfg, "lipsync.guidance_scale", 1.5)),
        "--video_path", str(video),
        "--audio_path", str(audio),
        "--video_out_path", str(raw),
        "--temp_dir", str(work / "latentsync_temp"),
    ]
    if bool(cfg.get("lipsync.deepcache", True)):
        cmd.append("--enable_deepcache")      # fits LatentSync 1.5 into 8 GB
    return {
        "cmd": cmd, "cwd": str(repo), "env": _engine_env(), "backend": f"latentsync-{version}",
        "raw": raw, "result_dir": None, "reason": "",
    }


# ------------------------------------------------------------------ custom command template
def lipsync_command(cfg, video, audio, out, workdir, plan_path=None) -> list[str] | None:
    """argv for the configured lip-sync tool with placeholders filled in; None when nothing is configured."""
    cmd = cfg.get("lipsync.command") or []
    if isinstance(cmd, str):
        cmd = [cmd]
    cmd = [str(x).strip() for x in cmd if str(x).strip()]
    if not cmd:
        return None
    subs = {"{video}": str(video), "{audio}": str(audio), "{out}": str(out), "{workdir}": str(workdir),
            "{plan}": str(plan_path or "")}
    filled: list[str] = []
    for part in cmd:
        for key, val in subs.items():
            part = part.replace(key, val)
        filled.append(part)
    return filled


# ------------------------------------------------------------------ execution
def _newest_mp4(directory: Path) -> Path | None:
    try:
        files = [p for p in directory.rglob("*.mp4") if p.is_file() and p.stat().st_size > 1000]
    except OSError:
        return None
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _failure_tail(*texts: str) -> str:
    lines = [ln.strip() for t in texts for ln in (t or "").splitlines() if ln.strip()]
    errs = [ln for ln in lines if ln.startswith("Error occurred") or "Error:" in ln or ln.startswith("Traceback")]
    return (errs[-1] if errs else (lines[-1] if lines else ""))[:300]


def _remux(raw: Path, audio: Path, out: Path) -> None:
    """Put the dub audio mix under the engine's video (video stream copied, no -shortest so the dub
    track is never cut when the engine output is a frame or two short)."""
    cmd = [bin_path("ffmpeg"), "-y", "-v", "error", "-i", str(raw), "-i", str(audio),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-q:a", "2",
           "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not out.exists() or out.stat().st_size <= 1000:
        tail = _failure_tail(r.stderr, r.stdout) or f"ffmpeg exit {r.returncode}"
        raise RuntimeError(tail[:200])


def run_lipsync(video: str | Path, audio: str | Path, out_dir: str | Path, workdir: str | Path,
                cfg, plan: dict | None = None, log=print, info: dict | None = None) -> dict:
    """Run lip-sync on (video, audio). Returns
    {"applied": bool, "video": Path, "backend": str, "reason": str}.

    `plan` (optional) is written to <out_dir>/lipsync_plan.json and its path is passed as {plan}.
    `info` (optional) overrides the hardware probe used to pick the engine (tests).
    """
    video = Path(video)
    if not bool(cfg.get("lipsync.enabled", False)):
        return {"applied": False, "video": video, "backend": "", "reason": "disabled"}
    out_dir = Path(out_dir)
    out = out_dir / "final_lipsync.mp4"
    plan_path = None
    if plan is not None:
        try:
            plan_path = out_dir / "lipsync_plan.json"
            save_json(plan_path, plan)
        except Exception:  # noqa: BLE001 - the plan is a convenience for the tool
            plan_path = None
    engine, why = choose_engine(cfg, info=info)
    if not engine:
        log(f"[lipsync] enabled but {why} - keeping the video without lip-sync")
        return {"applied": False, "video": video, "backend": "", "reason": why}
    timeout = float(cfg.get("lipsync.timeout", 7200))
    raw: Path | None = None
    result_dir: Path | None = None
    if engine == "command":
        cmd = lipsync_command(cfg, video.resolve(), Path(audio).resolve(), out.resolve(),
                              Path(workdir).resolve(), plan_path)
        if not cmd:
            log("[lipsync] enabled but lipsync.command is empty - skipping")
            return {"applied": False, "video": video, "backend": "", "reason": "no command configured"}
        cwd, env = None, None
        backend = Path(cmd[0]).name
    else:
        inv = engine_invocation(cfg, engine, video, audio, out, workdir, plan_path, info=info)
        if inv.get("reason"):
            log(f"[lipsync] enabled but {inv['reason']} - keeping the video without lip-sync")
            return {"applied": False, "video": video, "backend": engine, "reason": inv["reason"]}
        cmd, cwd, env = inv["cmd"], inv["cwd"], inv["env"]
        raw, result_dir, backend = inv.get("raw"), inv.get("result_dir"), inv["backend"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    except Exception as exc:  # noqa: BLE001 - lip-sync is an enhancement, never a job failure
        log(f"[lipsync] failed ({type(exc).__name__}: {exc}) - keeping the video without lip-sync")
        return {"applied": False, "video": video, "backend": backend, "reason": f"{type(exc).__name__}: {exc}"}
    if engine != "command":
        # built-in engine: its own video is re-muxed with the dub audio mix into final_lipsync.mp4
        if r.returncode == 0 and raw is None and result_dir is not None:
            raw = _newest_mp4(Path(result_dir))
        if r.returncode != 0 or raw is None or not Path(raw).is_file() or Path(raw).stat().st_size <= 1000:
            tail = _failure_tail(r.stderr, r.stdout) or "no output"
            log(f"[lipsync] {backend} exited {r.returncode} ({tail}) - keeping the video without lip-sync")
            return {"applied": False, "video": video, "backend": backend,
                    "reason": f"exit {r.returncode}: {tail}"}
        try:
            _remux(Path(raw), Path(audio).resolve(), out.resolve())
        except Exception as exc:  # noqa: BLE001
            log(f"[lipsync] {backend} wrote a video but adding the dub audio failed ({exc}) - "
                "keeping the video without lip-sync")
            return {"applied": False, "video": video, "backend": backend, "reason": f"remux failed: {exc}"}
        log(f"[lipsync] mouth re-rendered by {backend} -> {out.name}")
        return {"applied": True, "video": out, "backend": backend, "reason": ""}
    if r.returncode != 0 or not out.exists() or out.stat().st_size <= 1000:
        tail = ((r.stderr or r.stdout or "").strip().splitlines() or [""])[-1][:300]
        log(f"[lipsync] tool exited {r.returncode} ({tail or 'no output'}) - keeping the video without lip-sync")
        return {"applied": False, "video": video, "backend": backend,
                "reason": f"exit {r.returncode}: {tail or 'no output'}"}
    log(f"[lipsync] mouth re-rendered -> {out.name}")
    return {"applied": True, "video": out, "backend": backend, "reason": ""}
