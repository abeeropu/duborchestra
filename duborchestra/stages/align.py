"""Stage 7: align — the 4-layer timing solver ("dynamic duration").

Rule: the audio never bends to the video, the video bends to the audio.

    Layer 0  PAUSES        overflow is absorbed by the gap before the next line
    Layer 1  AUDIO MICRO   TTS audio may be sped up by at most `max_audio_stretch` (+5%)
    Layer 2  VIDEO RETIME  each shot's playback rate = orig_dur / new_dur, clamped to
                           [min_video_speed, max_video_speed]
    Layer 3  REWRITE       done earlier at translation time (char budget); anything that
                           still overflows is flagged `needs_rewrite` for human review

Lines are never pulled earlier and speech is never slowed down, so natural pauses stay.
A line that does not fit pushes everything after it (ripple); shot boundaries move with
the ripple, so video speed is computed against the shot's *new* duration.
"""

from __future__ import annotations

import bisect

# flags owned by this stage (recomputed on every solve; never inherited from an input line)
TIMING_FLAGS = frozenset({"pushed", "pushed_after_stretch", "stretched", "needs_rewrite", "no_audio"})


def _shot_index(shot_starts: list[float], t: float) -> int:
    k = bisect.bisect_right(shot_starts, t) - 1
    return max(0, min(k, len(shot_starts) - 1))


def solve_timeline(lines: list[dict], shots: list[dict], timing: dict, lipsync: bool = False) -> dict:
    min_gap = float(timing.get("min_gap", 0.12))
    max_stretch = float(timing.get("max_audio_stretch", 0.10))
    # The video bends to the voice, but a talking face only bends a little before its lips visibly
    # disagree with the speech: without lip-sync the shot rate stays within ~[0.94, 1.08]; with
    # lip-sync enabled the mouth is re-rendered, so the reel may stretch further (0.88 .. 1.12).
    if lipsync:
        max_vspeed = float(timing.get("lipsync_max_video_speed", 1.12))
        min_vspeed = float(timing.get("lipsync_min_video_speed", 0.88))
    else:
        max_vspeed = float(timing.get("max_video_speed", 1.08))
        min_vspeed = float(timing.get("min_video_speed", 0.94))
    eps = 1e-6

    lines = sorted((dict(ln) for ln in lines), key=lambda ln: (float(ln["start"]), int(ln.get("id", 0))))
    shots = sorted((dict(s) for s in shots), key=lambda s: float(s["start"]))
    if not shots:
        total = max([float(ln["end"]) for ln in lines] + [0.0])
        shots = [{"start": 0.0, "end": total}]

    shot_starts = [float(s["start"]) for s in shots]

    # next boundary (in original time) that a line is allowed to fill
    next_bound: list[float] = []
    for i, ln in enumerate(lines):
        k = _shot_index(shot_starts, float(ln["start"]))
        nb = float(shots[k]["end"])
        if i + 1 < len(lines):
            nb = min(nb, float(lines[i + 1]["start"]))
        next_bound.append(nb)

    # walk shot boundaries and lines together in original-time order
    events = []
    for k, s in enumerate(shots):
        events.append((float(s["start"]), 0, "shot_start", k))
        events.append((float(s["end"]), 0, "shot_end", k))
    for i, ln in enumerate(lines):
        events.append((float(ln["start"]), 1, "line", i))
    events.sort(key=lambda e: (e[0], e[1], e[3]))

    delta = 0.0            # cumulative ripple: new_time = orig_time + delta
    cursor = -1e18         # end of the previous line in the new timeline
    shot_pos = {k: [float(s["start"]), float(s["end"])] for k, s in enumerate(shots)}
    anchors: dict[float, float] = {}     # orig time -> new time of the retime map (shared by shots + lines)
    out_lines: list[dict] = []

    def _pin(ot: float, nt: float) -> None:
        key = round(float(ot), 3)
        if key not in anchors or nt > anchors[key]:
            anchors[key] = float(nt)

    for t, _pri, kind, idx in events:
        if kind == "shot_start":
            shot_pos[idx][0] = t + delta
            _pin(t, t + delta)
            continue
        if kind == "shot_end":
            shot_pos[idx][1] = t + delta
            _pin(t, t + delta)
            continue

        ln = lines[idx]
        # keep the flags from translate/tts (over_budget, same_as_source, translate_failed, tts_failed,
        # empty_text...) - the render QA block counts them. Timing flags are always recomputed here,
        # so a timing flag inherited from an earlier timeline is dropped first.
        flags: list[str] = [str(f) for f in (ln.get("flags") or []) if str(f) not in TIMING_FLAGS]
        new_start = t + delta

        # ripple: keep at least min_gap after the previous line
        if new_start < cursor + min_gap - eps:
            push = cursor + min_gap - new_start
            new_start += push
            delta += push
            flags.append("pushed")

        # pin the retime map at the line's start: the video shows this line's mouth starting exactly
        # when its dub audio starts (see the piecewise shot retime below)
        _pin(t, new_start)

        dur = float(ln.get("audio_dur") or 0.0)
        speed = 1.0
        if dur > 0:
            allowed = max(0.0, (next_bound[idx] + delta - min_gap) - new_start)
            if dur > allowed + eps:
                required = dur / allowed if allowed > eps else 1.0 + max_stretch
                speed = min(1.0 + max_stretch, max(1.0, required))
                new_dur = dur / speed
                if new_dur > allowed + eps:
                    push = new_dur - allowed
                    delta += push
                    flags.append("pushed_after_stretch")
                if required > 1.0 + max_stretch + eps:
                    flags.append("needs_rewrite")
                flags.append("stretched")
            else:
                new_dur = dur
        else:
            new_dur = 0.0
            flags.append("no_audio")

        new_end = new_start + new_dur
        cursor = new_end
        item = dict(ln)
        item.update({
            "new_start": round(new_start, 3),
            "new_end": round(new_end, 3),
            "audio_speed": round(speed, 4),
            "flags": list(dict.fromkeys(flags)),
        })
        out_lines.append(item)

    # Retime the video PIECEWISE at every line start: the mapping orig -> new is pinned at each line's
    # start (and at shot boundaries), so a line's audio starts when its mouth starts in the retimed
    # picture. A single uniform speed per shot put mid-shot lines late by the full ripple (e.g. 0.65 s
    # in a 4 s shot after a 1.3 s overflow) while the picture only stretched proportionally.
    out_shots: list[dict] = []
    min_seg = 0.08          # never split the picture into a sub-80 ms sliver (ffmpeg needs >= 1 frame)
    for k, s in enumerate(shots):
        os_, oe_ = round(float(s["start"]), 3), round(float(s["end"]), 3)
        inner = sorted((ot, nt) for ot, nt in anchors.items() if os_ + eps < ot < oe_ - eps)
        chain = [(os_, anchors.get(os_, shot_pos[k][0]))]
        for ot, nt in inner:
            if ot - chain[-1][0] < min_seg or oe_ - ot < min_seg:
                continue                     # too close to the previous cut / the shot end: keep the map smooth
            chain.append((ot, nt))
        chain.append((oe_, anchors.get(oe_, shot_pos[k][1])))
        for (a, na), (b, nb) in zip(chain, chain[1:]):
            orig_dur = b - a
            if orig_dur <= eps:
                continue
            new_dur = max(nb - na, eps)
            speed = orig_dur / new_dur
            # merge neighbouring segments of this shot that play at the same speed (no needless cuts)
            if (out_shots and abs(out_shots[-1]["speed"] - speed) < 1e-4
                    and abs(out_shots[-1]["new_end"] - na) < 1e-4
                    and abs(out_shots[-1]["orig_end"] - a) < 1e-4
                    and out_shots[-1].get("_shot") == k):
                out_shots[-1]["orig_end"] = b
                out_shots[-1]["new_end"] = nb
                out_shots[-1]["speed"] = (out_shots[-1]["orig_end"] - out_shots[-1]["orig_start"]) / max(
                    out_shots[-1]["new_end"] - out_shots[-1]["new_start"], eps)
            else:
                out_shots.append({"orig_start": a, "orig_end": b, "new_start": na, "new_end": nb,
                                  "speed": speed, "_shot": k})

    final_shots: list[dict] = []
    for seg in out_shots:
        speed = float(seg["speed"])
        sflags: list[str] = []
        if speed > max_vspeed + eps:
            sflags.append("video_too_fast")
        if speed < min_vspeed - eps:
            sflags.append("video_too_slow")
        if abs(speed - 1.0) > 1e-4:
            sflags.append("retimed")
        final_shots.append({
            "orig_start": round(float(seg["orig_start"]), 3),
            "orig_end": round(float(seg["orig_end"]), 3),
            "new_start": round(float(seg["new_start"]), 3),
            "new_end": round(float(seg["new_end"]), 3),
            "speed": round(speed, 5),      # playback rate for ffmpeg setpts=PTS/speed
            "flags": sflags,
        })

    total_orig = float(shots[-1]["end"])
    total_new = float(final_shots[-1]["new_end"])
    slow_shots = sum(1 for s in final_shots if "video_too_slow" in s["flags"])
    fast_shots = sum(1 for s in final_shots if "video_too_fast" in s["flags"])
    summary = {
        "lines": len(out_lines),
        "pushed": sum(1 for x in out_lines if "pushed" in x["flags"]),
        "stretched": sum(1 for x in out_lines if "stretched" in x["flags"]),
        "needs_review": sum(1 for x in out_lines if "needs_rewrite" in x["flags"]) + slow_shots + fast_shots,
        "shots_retimed": sum(1 for s in final_shots if "retimed" in s["flags"]),
        "slow_shots": slow_shots,
        "fast_shots": fast_shots,
    }
    return {
        "lines": out_lines,
        "shots": final_shots,
        "total_orig": round(total_orig, 3),
        "total_new": round(total_new, 3),
        "summary": summary,
    }
