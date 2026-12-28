"""Optional lip-sync step: re-render the speaker's mouth to the dubbed audio.

The orchestrator does not bundle a lip-sync model (they are 4-18 GB downloads and need a real GPU);
it runs whatever local tool is configured through an argv template (`lipsync.command`), so any
open-source model plugs in:

  MuseTalk 1.5 (MIT, ~4-7 GB, real-time, 256 px face crop)   -> 8 / 12 / 16 GB cards
  LatentSync 1.5 (Apache-2.0, 8 GB) / 1.6 (Apache-2.0, 18 GB) -> 8 GB / 24 GB cards

Placeholders in the template: {video} {audio} {out} {workdir}. The tool must write the lip-synced
video to {out}. This step never fails the job: a missing tool, a non-zero exit or a missing output
keeps the non-lip-synced video and records why in the render report / QA warnings.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def lipsync_command(cfg, video, audio, out, workdir) -> list[str] | None:
    """argv for the configured lip-sync tool with placeholders filled in; None when nothing is configured."""
    cmd = cfg.get("lipsync.command") or []
    if isinstance(cmd, str):
        cmd = [cmd]
    cmd = [str(x).strip() for x in cmd if str(x).strip()]
    if not cmd:
        return None
    subs = {"{video}": str(video), "{audio}": str(audio), "{out}": str(out), "{workdir}": str(workdir)}
    filled: list[str] = []
    for part in cmd:
        for key, val in subs.items():
            part = part.replace(key, val)
        filled.append(part)
    return filled


def run_lipsync(video: str | Path, audio: str | Path, out_dir: str | Path, workdir: str | Path,
                cfg, log=print) -> dict:
    """Run the configured lip-sync tool on (video, audio). Returns
    {"applied": bool, "video": Path, "backend": str, "reason": str}."""
    video = Path(video)
    if not bool(cfg.get("lipsync.enabled", False)):
        return {"applied": False, "video": video, "backend": "", "reason": "disabled"}
    out_dir = Path(out_dir)
    out = out_dir / "final_lipsync.mp4"
    cmd = lipsync_command(cfg, video.resolve(), Path(audio).resolve(), out.resolve(), Path(workdir).resolve())
    if not cmd:
        log("[lipsync] enabled but lipsync.command is empty - skipping "
            "(set lipsync.command to a MuseTalk / LatentSync argv template)")
        return {"applied": False, "video": video, "backend": "", "reason": "no command configured"}
    backend = Path(cmd[0]).name
    timeout = float(cfg.get("lipsync.timeout", 3600))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - lip-sync is an enhancement, never a job failure
        log(f"[lipsync] failed ({type(exc).__name__}: {exc}) - keeping the video without lip-sync")
        return {"applied": False, "video": video, "backend": backend, "reason": f"{type(exc).__name__}: {exc}"}
    if r.returncode != 0 or not out.exists() or out.stat().st_size <= 1000:
        tail = ((r.stderr or r.stdout or "").strip().splitlines() or [""])[-1][:300]
        log(f"[lipsync] tool exited {r.returncode} ({tail or 'no output'}) - keeping the video without lip-sync")
        return {"applied": False, "video": video, "backend": backend,
                "reason": f"exit {r.returncode}: {tail or 'no output'}"}
    log(f"[lipsync] mouth re-rendered -> {out.name}")
    return {"applied": True, "video": out, "backend": backend, "reason": ""}
