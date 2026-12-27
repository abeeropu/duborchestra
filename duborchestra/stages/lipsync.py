"""Stage 9: lipsync (experimental) — shot-aware lip-sync routing.

The idea: a podcast is cut per speaker, so every shot contains one talking face.
For each shot we

    1. find the dominant speaker inside the shot window (diarization),
    2. gate on active-speaker detection so cutaways / reaction shots are skipped,
    3. track the face box across the shot,
    4. run MuseTalk 1.5 (or LatentSync 1.5) on that shot with the Hindi audio slice
       that belongs to it,
    5. feather the synced mouth region back into the frame and concat the shots.

Only the pure routing helpers are implemented here today; the model call is the
integration point for the next milestone (see run_lipsync).
"""

from __future__ import annotations

from collections import defaultdict


def shot_speaker_map(shots: list[dict], turns: list[dict]) -> list[dict]:
    """For every shot: dominant speaker + share of the shot they talk over."""
    out = []
    for s in shots:
        s0, s1 = float(s["orig_start"]), float(s["orig_end"])
        dur = max(1e-6, s1 - s0)
        per: dict[str, float] = defaultdict(float)
        for t in turns:
            ov = max(0.0, min(s1, t["end"]) - max(s0, t["start"]))
            per[t["speaker"]] += ov
        speaker, talk = (max(per.items(), key=lambda kv: kv[1]) if per else (None, 0.0))
        out.append({
            "index": s.get("index", len(out)),
            "start": s0, "end": s1,
            "speaker": speaker,
            "talk_ratio": round(talk / dur, 3),
        })
    return out


def is_talking_shot(shot_info: dict, min_ratio: float = 0.3) -> bool:
    """True when the on-screen speaker actually talks during this shot (ASD gate proxy)."""
    return bool(shot_info.get("speaker")) and float(shot_info.get("talk_ratio", 0.0)) >= min_ratio


def run_lipsync(*_args, **_kwargs):
    raise RuntimeError(
        "lipsync is experimental in v0.1: routing helpers are ready, the MuseTalk/LatentSync "
        "engine call lands in v0.2. Keep lipsync.enabled=false for the audio-only pipeline."
    )
