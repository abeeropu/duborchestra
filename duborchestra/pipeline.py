"""Pipeline: runs the stages in order, caching every artifact in `workdir`.

    extract -> shots -> asr -> diarize -> segments -> translate -> tts -> align -> render

Re-running skips any stage whose artifact already exists (use force=True to redo).
"""

from __future__ import annotations

import copy
import gc
import sys
import time
from pathlib import Path

from . import hardware
from .config import Config
from .stages import align, asr, diarize, extract, render, segments, shots as shots_stage, translate, tts
from .utils import load_json, save_json

STAGES = ["extract", "shots", "asr", "diarize", "segments", "translate", "tts", "align", "render"]


def release_gpu_memory() -> None:
    """Hand freed GPU memory back to the driver between stages.

    Stages run strictly one after another and each stage's model is a local variable that is released
    when the stage returns, so two stage models are never on the GPU at the same time. PyTorch's caching
    allocator would however keep those freed blocks reserved for the process; collecting and calling
    empty_cache() returns them to the driver so the next stage starts from a clean card (same for the
    next piece of a chunked long video). No-op when torch was never imported (extract/shots/...).
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        gc.collect()                       # break reference cycles first so the tensors are really gone
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - cache cleanup must never fail a job
        pass

ARTIFACTS = {
    "extract": "01_extract.json",
    "shots": "02_shots.json",
    "asr": "03_asr.json",
    "diarize": "04_diarize.json",
    "segments": "05_lines.json",
    "translate": "06_translate.json",
    "tts": "07_tts.json",
    "align": "08_timeline.json",
    "render": "09_render/final.mp4",
}


class Pipeline:
    def __init__(self, cfg: Config, input_path: str | Path, force: bool = False, log=print):
        self.cfg = cfg
        self.input = str(Path(input_path).resolve())
        self.force = force
        self.log = log
        self.workdir = Path(cfg.get("workdir", "work"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        # resolve every "auto" hardware setting (device, compute type, tts backend, llm offload)
        self.profile = hardware.resolve(cfg)
        # optional SpeakerBank (set by UniversalDubber for chunked jobs): one voice per person across pieces
        self.speaker_bank = None

    # ------------------------------------------------------------------ helpers
    def art(self, name: str) -> Path:
        return self.workdir / ARTIFACTS[name]

    def _cached(self, name: str) -> bool:
        p = self.art(name)
        return p.exists() and p.stat().st_size > 0 and not self.force

    def run(self, only: str | None = None, from_stage: str | None = None, to_stage: str | None = None) -> Path:
        self.log(f"[auto] {hardware.describe(self.profile)}")
        names = list(STAGES)
        if only:
            if only not in names:
                raise ValueError(f"unknown stage: {only}")
            names = [only]
        else:
            if from_stage:
                names = names[names.index(from_stage):]
            if to_stage:
                names = names[: names.index(to_stage) + 1]
        for name in names:
            self.run_stage(name)
        return self.art("render")

    def run_stage(self, name: str) -> None:
        idx = STAGES.index(name) + 1
        tag = f"[{idx}/{len(STAGES)}]"
        if self._cached(name):
            self.log(f"{tag} skip {name} (cached)")
            return
        self.log(f"{tag} run  {name}")
        t0 = time.time()
        try:
            getattr(self, f"_stage_{name}")()
        except Exception:
            # A stage that failed must not leave its artifact behind: several stages save their JSON
            # before their fail-closed gate raises (run_tts saves 07_tts.json, then the 0/N gate aborts),
            # and a cached artifact of a failed stage makes the next run log "skip <stage> (cached)" and
            # die later in a different stage. Drop it so the next run retries this stage.
            self._drop_artifact(name)
            raise
        release_gpu_memory()               # one model at a time: give this stage's VRAM back before the next
        self.log(f"{tag} done {name} ({time.time() - t0:.1f}s)")

    def _drop_artifact(self, name: str) -> None:
        p = self.art(name)
        try:
            if p.is_file():
                p.unlink()
        except OSError as exc:
            self.log(f"[warn] could not remove the failed {name} artifact {p.name}: {exc}")

    # ------------------------------------------------------------------- stages
    def _stage_extract(self) -> None:
        data = extract.run_extract(self.input, self.workdir)
        meta = data.get("meta", {})
        dur = float(meta.get("duration") or 0.0)
        self.log(f"[extract] {dur:.1f}s  {meta.get('width')}x{meta.get('height')}  {meta.get('fps', '?')} fps")

    def _stage_shots(self) -> None:
        shots = shots_stage.run_shots(load_json(self.art("extract")), self.cfg, self.workdir)
        self.log(f"[shots] {len(shots)} camera shot(s)")

    def _stage_asr(self) -> None:
        data = asr.run_asr(load_json(self.art("extract"))["source_wav"], self.cfg, self.art("asr"))
        lang = data.get("language")
        prob = float(data.get("language_probability") or 0.0)
        if data.get("requested_language") is None and lang:
            self.log(f"[asr] detected language: {lang} ({prob:.0%} confidence)")
        elif lang:
            self.log(f"[asr] language: {lang} (fixed by config)")
        self.log(f"[asr] {len(data.get('segments', []))} segment(s)")

    def _stage_diarize(self) -> None:
        data = diarize.run_diarize(load_json(self.art("extract"))["source_wav"], self.cfg, self.art("diarize"))
        speakers = sorted({t["speaker"] for t in data.get("turns", [])})
        self.log(f"[diarize] {len(speakers)} speaker(s) auto-detected: {', '.join(speakers) or '-'}")

    def _stage_segments(self) -> None:
        lines = segments.run_segments(load_json(self.art("asr")), load_json(self.art("diarize")), self.cfg, self.art("segments"))
        if self.speaker_bank is not None:
            from . import speakers as speakers_mod

            ex = load_json(self.art("extract"))
            diar = load_json(self.art("diarize"))
            chunk_index = int(self.cfg.get("_chunk_index", 0) or 0)
            mapping = speakers_mod.assign_chunk(self.speaker_bank, self.cfg, ex["input"], self.workdir,
                                                diar.get("turns", []), lines, chunk_index)
            save_json(self.art("segments"), lines)              # relabelled to global speaker ids (G0, G1...)
            save_json(self.workdir / "05b_speakers.json", {"chunk": chunk_index, "mapping": mapping})
            self.log(f"[segments] speaker bank: {len(mapping)} local speaker(s) -> "
                     f"{len(set(mapping.values()))} global voice(s): {', '.join(f'{k}->{v}' for k, v in sorted(mapping.items()))}")
        self.log(f"[segments] {len(lines)} speaker-attributed line(s)")

    def _stage_translate(self) -> None:
        cfg = self.cfg
        if asr.resolve_language(self.cfg) is None:
            detected = load_json(self.art("asr")).get("language")
            if detected:
                cfg = copy.deepcopy(self.cfg)
                cfg.set("source_lang", detected)
                self.log(f"[translate] using ASR-detected source language: {detected}")
        src = str(cfg.get("source_lang", "") or "").strip().lower()
        tgt = str(cfg.get("target_lang", "") or "").strip().lower()
        if src and tgt and src == tgt:
            raise RuntimeError(
                f"source language and dub language are both '{tgt}' - there is nothing to translate. "
                "Pick the real video language (or Auto) and a different dub language."
            )
        out = translate.run_translate(load_json(self.art("segments")), cfg, self.art("translate"))
        flagged = sum(1 for ln in out if ln.get("flags"))
        self.log(f"[translate] {len(out)} line(s) -> {cfg.get('target_lang')}  ({flagged} flagged)")
        if flagged:
            for ln in out[:5]:
                if ln.get("flags"):
                    self.log(f"[translate] line {ln.get('id')} flags: {', '.join(ln['flags'])}")

    def _stage_tts(self) -> None:
        ex = load_json(self.art("extract"))
        lines = load_json(self.art("translate"))
        diar = load_json(self.art("diarize"))
        if self.speaker_bank is not None:
            refs = self.speaker_bank.refs_for(lines)
            missing = sorted({str(ln.get("speaker")) for ln in lines} - set(refs))
            if missing:
                self.log(f"[tts] no bank reference for {', '.join(missing)} (too little clean audio) - those lines use the fallback")
            self.log(f"[tts] {len(refs)} bank reference clip(s) [{self.cfg.get('tts.backend')}]: {', '.join(sorted(refs)) or '-'}")
        else:
            refs = tts.build_refs(diar["turns"], lines, self.cfg, self.workdir, ex["input"])
            self.log(f"[tts] {len(refs)} auto reference clip(s) [{self.cfg.get('tts.backend')}]: {', '.join(sorted(refs)) or '-'}")
        # build_refs ran the vocal separator (Demucs) on the GPU: hand its VRAM back before the clone
        # model loads (on a 15 GB T4 the separator + VoxCPM2 would otherwise share the card)
        release_gpu_memory()
        out = tts.run_tts(lines, refs, self.cfg, self.workdir, self.art("tts"))
        done = sum(1 for ln in out if ln.get("audio_path"))
        self.log(f"[tts] synthesized {done}/{len(out)} line(s)")
        if out and done == 0:
            raise RuntimeError(
                f"[tts] no speech was synthesized (0/{len(out)} line(s)) - see the [tts] errors above; "
                "refusing to continue to an undubbed video"
            )
        if done < len(out):
            self.log(f"[tts] WARNING: {len(out) - done} line(s) have no audio and will be silent in the dub")

    def _stage_align(self) -> None:
        ex = load_json(self.art("extract"))
        lines = load_json(self.art("tts"))
        shots = shots_stage.load_or_default_shots(self.workdir, float(ex["meta"]["duration"]))
        timeline = align.solve_timeline(lines, shots, self.cfg.get("timing"),
                                        lipsync=bool(self.cfg.get("lipsync.enabled", False)))
        save_json(self.art("align"), timeline)
        s = timeline.get("summary", {})
        self.log(
            f"[align] {s.get('lines', '?')} lines  pushed={s.get('pushed', 0)}  "
            f"stretched={s.get('stretched', 0)}  needs_review={s.get('needs_review', 0)}  "
            f"shots_retimed={s.get('shots_retimed', 0)}"
        )
        self.log(f"[align] duration {float(timeline.get('total_orig', 0.0)):.2f}s -> {float(timeline.get('total_new', 0.0)):.2f}s")

    def _stage_render(self) -> None:
        ex = load_json(self.art("extract"))
        timeline = load_json(self.art("align"))
        out = render.run_render(ex["input"], ex["meta"], timeline, self.cfg, self.workdir / "09_render", self.workdir)
        self.log(f"[out ] {out['final']}")
        bed = str(self.cfg.get("render.bed", "separated"))
        vol = float(self.cfg.get("render.bed_volume", 0.45))
        if bed == "none":
            self.log("[render] background sound: removed (dubbed voices only)")
        elif bed in ("separated", "demucs"):
            self.log(f"[render] background sound: vocal-separated bed (music/SFX only, Demucs) @ {vol:.0%}")
        else:
            self.log(f"[render] background sound: kept ({bed} bed @ {vol:.0%})")
        sub = out.get("report", {}).get("subtitles", {})
        if sub.get("burned"):
            self.log(f"[render] subtitles burned in: {sub.get('language')} ({sub.get('lines', 0)} lines)")
        elif sub.get("mode") == "file":
            self.log(f"[render] subtitles as SRT file (not burned in): {sub.get('language')} "
                     f"({sub.get('lines', 0)} lines) -> {out.get('srt')}")
        else:
            self.log("[render] subtitles: off")
        summary = timeline.get("summary", {})
        self.log(
            "[qa  ] lines={lines} pushed={pushed} stretched={stretched} needs_review={needs_review} "
            "shots_retimed={shots_retimed}".format(**summary)
        )
        qa = out.get("report", {}).get("qa") or {}
        if qa:
            self.log(
                "[qa  ] dubbed={dubbed_lines}/{lines} silent={silent_lines} "
                "translate_failed={translate_failed} tts_failed={tts_failed} bed={bed}".format(**qa)
            )
            for w in qa.get("warnings") or []:
                self.log(f"[qa  ] WARNING: {w}")
