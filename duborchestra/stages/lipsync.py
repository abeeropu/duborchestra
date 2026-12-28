"""Optional lip-sync step: re-render the speaker's mouth to the dubbed audio.

The orchestrator does not bundle a lip-sync model (they are 4-18 GB downloads and need a real GPU);
it runs whatever local tool is configured through an argv template (`lipsync.command`), so any
open-source model plugs in:

  MuseTalk 1.5 (MIT, ~4-7 GB, real-time, 256 px face crop)   -> 8 / 12 / 16 GB cards
  LatentSync 1.5 (Apache-2.0, 8 GB) / 1.6 (Apache-2.0, 18 GB) -> 8 GB / 24 GB cards

Placeholders in the template: {video} {audio} {out} {workdir} {plan}. The tool must write the
lip-synced video to {out}. `{plan}` is the path of lipsync_plan.json (written next to the video):
the shots (orig/new start/end, speed) and every dub line (id, speaker, new_start, new_end), so a
tool can crop the active speaker per shot instead of re-rendering every face. This step never fails
the job: a missing tool, a non-zero exit or a missing output keeps the non-lip-synced video and
records why in the render report / QA warnings.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..utils import save_json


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


def run_lipsync(video: str | Path, audio: str | Path, out_dir: str | Path, workdir: str | Path,
                cfg, plan: dict | None = None, log=print) -> dict:
    """Run the configured lip-sync tool on (video, audio). Returns
    {"applied": bool, "video": Path, "backend": str, "reason": str}.

    `plan` (optional) is written to <out_dir>/lipsync_plan.json and its path is passed as {plan}.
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
    cmd = lipsync_command(cfg, video.resolve(), Path(audio).resolve(), out.resolve(), Path(workdir).resolve(), plan_path)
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
