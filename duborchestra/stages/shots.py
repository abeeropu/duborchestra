"""Stage: shots — detect camera cuts so the video can be retimed per shot and speakers routed per shot."""

from __future__ import annotations

from pathlib import Path

from ..utils import load_json, save_json


def detect_shots(input_path: str | Path, duration: float, cfg) -> list[dict]:
    """Return [{start, end}] covering [0, duration]. Falls back to one shot on failure."""
    min_len = float(cfg.get("shots.min_shot_seconds", 0.6))
    if not cfg.get("shots.detect", True):
        return [{"start": 0.0, "end": float(duration)}]
    try:
        from scenedetect import ContentDetector, detect

        scenes = detect(str(input_path), ContentDetector(threshold=float(cfg.get("shots.threshold", 27.0))))
        raw = [(float(a.get_seconds()), float(b.get_seconds())) for a, b in scenes]
    except Exception as exc:  # noqa: BLE001 - optional dependency / decode hiccup
        print(f"[shots] scene detection unavailable ({exc}); using a single shot")
        return [{"start": 0.0, "end": float(duration)}]

    # normalise: cover [0, duration], merge shots shorter than min_len into the previous one
    fixed: list[list[float]] = []
    for s, e in raw:
        s = max(0.0, s)
        e = min(float(duration), e)
        if e - s <= 1e-3:
            continue
        if fixed and (e - s) < min_len:
            fixed[-1][1] = e
        elif fixed and s - fixed[-1][1] < 0.05:
            fixed[-1][1] = e
        else:
            fixed.append([s, e])
    if not fixed:
        return [{"start": 0.0, "end": float(duration)}]
    fixed[0][0] = 0.0
    fixed[-1][1] = float(duration)
    return [{"start": round(s, 3), "end": round(e, 3)} for s, e in fixed]


def run_shots(extract_data: dict, cfg, workdir: str | Path) -> list[dict]:
    workdir = Path(workdir)
    shots = detect_shots(extract_data["input"], float(extract_data["meta"]["duration"]), cfg)
    save_json(workdir / "02_shots.json", {"shots": shots})
    return shots


def load_or_default_shots(workdir: str | Path, duration: float) -> list[dict]:
    data = load_json(Path(workdir) / "02_shots.json")
    if data and data.get("shots"):
        return data["shots"]
    return [{"start": 0.0, "end": float(duration)}]
