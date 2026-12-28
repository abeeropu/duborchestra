"""Universal dubbing orchestrator: any video, any length.

Short videos (duration <= chunk.max_seconds) run the normal 9-stage Pipeline in one pass.
Long videos are split after sentences (at quiet pauses, chunk.min_seconds..chunk.max_seconds pieces,
5-6 min by default); every piece is dubbed
by the full pipeline in its own sub-workdir (so a finished piece is cached and a crashed /
interrupted session resumes where it stopped), the same speakers keep the same voice across
pieces through the SpeakerBank, and the pieces are stitched back into ONE final.mp4, ONE dub.srt
and ONE timing_report.json at the usual <workdir>/09_render/ paths (so the UI and CLI just work).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

from . import hardware
from .chunker import cut_chunk, detect_silences, plan_chunks
from .config import Config
from .pipeline import Pipeline
from .speakers import SpeakerBank
from .stages.asr import resolve_language
from .utils import extract_wav, load_json, probe, save_json, stitch_videos, subtitle_lines, write_srt
from .utils.ffmpeg import bin_path  # noqa: F401 - kept for monkeypatching in tests

FINAL_DIR = "09_render"


def _hms(seconds: float) -> str:
    s = max(0, int(round(float(seconds))))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


class UniversalDubber:
    def __init__(self, cfg, input_path: str | Path, force: bool = False, log=print):
        self.cfg = cfg
        self.input = str(Path(input_path).resolve())
        self.force = force
        self.log = log
        self.workdir = Path(cfg.get("workdir", "work"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.out_dir = self.workdir / FINAL_DIR
        self.manifest_path = self.workdir / "chunks.json"
        self.profile = hardware.resolve(cfg)
        self.meta: dict = {}
        self.plan: list[dict] = []
        self._reset = False                 # manifest / cached pieces belong to another input or --force
        self.manifest: dict = {"input": self.input, "duration": 0.0, "language": None, "chunks": []}

    # ------------------------------------------------------------------ plan
    def prepare(self) -> None:
        self.meta = probe(self.input)
        dur = float(self.meta.get("duration") or 0.0)
        if not self.meta.get("has_video"):
            raise ValueError("input has no video stream")
        if not self.meta.get("has_audio"):
            raise ValueError("input has no audio stream - there is nothing to dub")
        if dur <= 0:
            raise ValueError("could not read the input duration")
        self.meta["duration"] = dur

        old: dict = {}
        if self.manifest_path.exists():
            try:
                old = load_json(self.manifest_path, {}) or {}
            except Exception:  # noqa: BLE001
                old = {}
        same = (old.get("input") == self.input and abs(float(old.get("duration") or 0.0) - dur) <= 0.5)
        self._reset = (not same) or self.force
        if self._reset:
            old = {"input": self.input, "duration": round(dur, 3), "language": None, "chunks": []}

        enabled = bool(self.cfg.get("chunk.enabled", True))
        max_s = float(self.cfg.get("chunk.max_seconds", 360))
        if enabled and dur > max_s:
            wav = self.workdir / "source_16k.wav"
            fresh = (wav.exists() and not self._reset
                     and wav.stat().st_mtime >= Path(self.input).stat().st_mtime)
            if not fresh:                       # new input / --force / re-downloaded file -> never reuse old audio
                extract_wav(self.input, wav)
            sil = detect_silences(wav, float(self.cfg.get("chunk.silence_db", -35.0)),
                                  float(self.cfg.get("chunk.silence_seconds", 0.35)), duration=dur)
            plan = plan_chunks(dur, sil, self.cfg)
        else:
            plan = [{"index": 0, "start": 0.0, "end": round(dur, 3), "duration": round(dur, 3)}]
        self.plan = plan

        prev = {int(c.get("index", -1)): c for c in (old.get("chunks") or []) if isinstance(c, dict)}
        recs = []
        for c in plan:
            rec = {"index": c["index"], "start": c["start"], "end": c["end"], "status": "pending"}
            p = prev.get(c["index"])
            if p and abs(float(p.get("start", -1)) - c["start"]) < 0.01 and abs(float(p.get("end", -1)) - c["end"]) < 0.01:
                rec.update({k: p[k] for k in ("status", "out_duration", "chunk_dir") if k in p})
            recs.append(rec)
        old["chunks"] = recs
        old["plan"] = [{"index": c["index"], "start": c["start"], "end": c["end"]} for c in plan]
        self.manifest = old
        save_json(self.manifest_path, self.manifest)

        if len(plan) > 1:
            lo = float(self.cfg.get("chunk.min_seconds", 300)) / 60.0
            hi = float(self.cfg.get("chunk.max_seconds", 360)) / 60.0
            self.log(f"[plan] {_hms(dur)} ({dur:.1f}s) -> {len(plan)} piece(s), cut after sentences ({lo:.1f}-{hi:.1f} min each)")
        else:
            self.log(f"[plan] {_hms(dur)} ({dur:.1f}s) -> single pass")

    # ------------------------------------------------------------------ run
    def run(self, only: str | None = None, from_stage: str | None = None, to_stage: str | None = None) -> dict:
        self.prepare()
        if len(self.plan) == 1:
            pipe = Pipeline(self.cfg, self.input, force=self.force, log=self.log)
            pipe.run(only=only, from_stage=from_stage, to_stage=to_stage)
            return {
                "final": str(self.out_dir / "final.mp4"),
                "srt": str(self.out_dir / "dub.srt"),
                "report": load_json(self.out_dir / "timing_report.json", {}) or {},
                "chunks": 1,
            }
        return self._run_chunked(only=only, from_stage=from_stage, to_stage=to_stage)

    def _chunk_cfg(self, cdir: Path, rec: dict) -> Config:
        c = copy.deepcopy(self.cfg)
        c.set("workdir", str(cdir))
        c.set("_chunk_index", int(rec["index"]))
        if self.manifest.get("language") and resolve_language(self.cfg) is None:
            c.set("source_lang", self.manifest["language"])       # detected once on the first piece, then locked
        return c

    def _run_chunked(self, only=None, from_stage=None, to_stage=None) -> dict:
        n = len(self.plan)
        bank = None
        if bool(self.cfg.get("chunk.speaker_bank", True)):
            bank = SpeakerBank(self.workdir / "speakers", self.cfg, log=self.log)
            if self.force:
                bank.reset()
                bank.data["input"] = self.input
                bank.save()
            else:
                bank.reset_if_changed(self.input)
        src_dir = self.workdir / "chunks" / "src"
        src_dir.mkdir(parents=True, exist_ok=True)

        for rec in self.manifest["chunks"]:
            i = int(rec["index"])
            tag = f"[chunk {i + 1}/{n}]"
            cdir = self.workdir / "chunks" / f"chunk_{i:04d}"
            final = cdir / FINAL_DIR / "final.mp4"
            if (rec.get("status") == "done" and final.exists() and final.stat().st_size > 0
                    and not self.force and only is None and from_stage is None and to_stage is None):
                self.log(f"{tag} cached ({float(rec.get('out_duration') or 0.0):.1f}s) - skipping")
                continue
            t0 = time.time()
            self.log(f"{tag} start {_hms(rec['start'])} -> {_hms(rec['end'])} ({rec['end'] - rec['start']:.1f}s)")
            chunk_file = src_dir / f"chunk_{i:04d}.mp4"
            if self._reset or self.force or not chunk_file.exists() or chunk_file.stat().st_size == 0:
                cut_chunk(self.input, float(rec["start"]), float(rec["end"]), chunk_file,
                          crf=int(self.cfg.get("chunk.cut_crf", 14)))
            pipe = Pipeline(self._chunk_cfg(cdir, rec), chunk_file, force=self.force,
                            log=lambda m, _t=tag: self.log(f"{_t} {m}"))
            pipe.speaker_bank = bank
            pipe.run(only=only, from_stage=from_stage, to_stage=to_stage)

            # lock the ASR-detected source language so later pieces do not re-detect (and possibly flip)
            if self.manifest.get("language") is None and resolve_language(self.cfg) is None:
                lang = (load_json(cdir / "03_asr.json", {}) or {}).get("language")
                if lang:
                    self.manifest["language"] = lang
                    self.log(f"{tag} source language detected: {lang} (locked for all pieces)")
            rec["status"] = "done"
            rec["chunk_dir"] = str(cdir)
            if final.exists() and final.stat().st_size > 0:
                rec["out_duration"] = round(float(probe(final).get("duration") or 0.0), 3)
            elif only is not None or from_stage is not None or to_stage is not None:
                rec.setdefault("out_duration", 0.0)             # partial stage run: this piece has no video yet
            else:
                rec["out_duration"] = 0.0
            if bank is not None:
                bank.save()
            save_json(self.manifest_path, self.manifest)
            tail = f" -> {rec['out_duration']:.2f}s" if final.exists() else " (no final video yet)"
            self.log(f"{tag} done in {time.time() - t0:.1f}s{tail}")
        partial = only is not None or from_stage is not None or to_stage is not None
        ready = all(r.get("chunk_dir") and (Path(r["chunk_dir"]) / FINAL_DIR / "final.mp4").exists()
                    for r in self.manifest["chunks"])
        if partial and not ready:
            self.log("[stitch] skipped (partial stage run - no final video yet)")
            return {"final": str(self.out_dir / "final.mp4"), "srt": str(self.out_dir / "dub.srt"),
                    "report": {}, "chunks": n}
        return self._stitch()

    # ------------------------------------------------------------------ stitch
    def _stitch(self) -> dict:
        recs = self.manifest["chunks"]
        n = len(recs)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        finals = [Path(r["chunk_dir"]) / FINAL_DIR / "final.mp4" for r in recs]
        missing = [str(p) for p in finals if not p.exists()]
        if missing:
            raise RuntimeError(f"cannot stitch: missing piece output(s): {missing[:3]}")
        t0 = time.time()
        final_path = self.out_dir / "final.mp4"
        self.log(f"[stitch] joining {n} piece(s) -> {final_path}")
        stitch_videos(finals, final_path, self.workdir)

        sub_lang = str(self.cfg.get("subtitles.language", "none") or "none").strip().lower()
        if sub_lang in ("off", ""):
            sub_lang = "none"
        burn = bool(self.cfg.get("subtitles.burn", True))
        rows: list[dict] = []
        offset = 0.0
        total_new = 0.0
        total_orig = 0.0
        subs_total = 0
        summary = {"lines": 0, "pushed": 0, "stretched": 0, "needs_review": 0, "shots_retimed": 0}
        pieces: list[dict] = []
        qa_acc = {"lines": 0, "dubbed_lines": 0, "silent_lines": 0, "translate_failed": 0,
                  "same_as_source": 0, "tts_failed": 0, "no_audio": 0, "dubbed_seconds": 0.0}
        qa_warnings: list[str] = []
        qa_beds: list[str] = []
        qa_req: list[str] = []
        qa_pieces = 0
        for r in recs:
            cdir = Path(r["chunk_dir"])
            tl = load_json(cdir / "08_timeline.json", {}) or {}
            lines = tl.get("lines", []) or []
            out_d = float(r.get("out_duration") or 0.0) or float(tl.get("total_new") or 0.0)
            subs = subtitle_lines(lines, sub_lang) if sub_lang != "none" else []
            if subs:
                subs_total += len(subs)
                rows += [{"new_start": offset + s["start"], "new_end": offset + s["end"], "text": s["text"]} for s in subs]
            else:                                   # default SRT = dub language, every line
                rows += [{"new_start": offset + float(ln.get("new_start", ln["start"])),
                          "new_end": offset + float(ln.get("new_end", ln["end"])),
                          "text": str(ln.get("translation") or "")} for ln in lines]
            for k in summary:
                summary[k] += int((tl.get("summary") or {}).get(k, 0) or 0)
            total_new += out_d
            total_orig += float(tl.get("total_orig") or 0.0)
            rep = load_json(cdir / FINAL_DIR / "timing_report.json", {}) or {}
            q = rep.get("qa") or {}
            if q:                                   # aggregate the per-piece QA so a long video reports like a short one
                qa_pieces += 1
                for k in qa_acc:
                    qa_acc[k] += float(q.get(k) or 0.0) if k == "dubbed_seconds" else int(q.get(k) or 0)
                qa_beds.append(str(q.get("bed", "none")))
                qa_req.append(str(q.get("bed_requested", "")))
                for w in q.get("warnings") or []:
                    qa_warnings.append(f"piece {int(r['index']) + 1}: {w}")
            pieces.append({"index": r["index"], "start": r["start"], "end": r["end"],
                           "out_start": round(offset, 3), "out_duration": round(out_d, 3),
                           "subtitles": (rep.get("subtitles") or {}).get("mode", "off")})
            offset += out_d
        srt_path = self.out_dir / "dub.srt"
        write_srt(rows, srt_path, text_key="text")

        fin = probe(final_path)
        if sub_lang == "none":
            sub_info = {"language": "none", "burned": False, "mode": "off", "lines": 0}
        else:
            sub_info = {"language": sub_lang, "burned": burn, "mode": "burn" if burn else "file", "lines": subs_total}
        report = {
            "summary": summary,
            "total_orig": round(total_orig, 3),
            "total_new": round(total_new, 3),
            "final_duration": fin.get("duration"),
            "width": fin.get("width"),
            "height": fin.get("height"),
            "fps": fin.get("fps"),
            "chunked": True,
            "pieces": pieces,
            "subtitles": sub_info,
        }
        if qa_pieces:
            qa_acc["dubbed_seconds"] = round(qa_acc["dubbed_seconds"], 2)
            report["qa"] = {
                "ok": not qa_warnings,
                **qa_acc,
                "bed": qa_beds[0] if len(set(qa_beds)) == 1 else "mixed",
                "bed_requested": qa_req[0] if len(set(qa_req)) == 1 else "mixed",
                "warnings": qa_warnings,
            }
        save_json(self.out_dir / "timing_report.json", report)
        self.log(f"[stitch] done in {time.time() - t0:.1f}s: {fin.get('duration')}s {fin.get('width')}x{fin.get('height')} "
                 f"| {n} piece(s), {len(rows)} subtitle line(s)")
        return {"final": str(final_path), "srt": str(srt_path), "report": report, "chunks": n}
