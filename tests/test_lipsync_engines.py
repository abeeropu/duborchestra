"""Tests for the built-in lip-sync engines (MuseTalk 1.5 / LatentSync 1.5-1.6).

No GPU and no downloads: fake MuseTalk / LatentSync checkouts are created in a temp folder and their
`scripts/inference.py` is a tiny python script that records its argv/cwd and writes a real (silent)
mp4 with ffmpeg, so the whole path - engine choice by VRAM, argv + inference yaml, running the
engine, re-muxing the dub audio - is exercised end to end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra.config import Config  # noqa: E402
from duborchestra.stages import lipsync  # noqa: E402
from duborchestra.utils import bin_path, probe  # noqa: E402


def _info(vendor="nvidia", vram=12.0):
    return {"gpu": {"vendor": vendor, "vram_gb": vram}}


FAKE_MUSETALK = r'''
import json, os, re, shutil, sys
from pathlib import Path
repo = Path(__file__).resolve().parents[1]
argv = sys.argv[1:]
def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default
Path(repo / "engine_call.json").write_text(json.dumps({"argv": argv, "cwd": os.getcwd()}))
mode = os.environ.get("FAKE_ENGINE_FAIL", "")
if mode == "exit3":
    sys.exit(3)
if mode == "silent":
    print("Error occurred during processing: boom")
    sys.exit(0)
result_dir = Path(opt("--result_dir"))
text = Path(opt("--inference_config")).read_text()
name = re.search(r'result_name:\s*"([^"]+)"', text).group(1)
out = result_dir / opt("--version", "v1") / name
out.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(repo / "fake_out.mp4", out)
'''

FAKE_LATENTSYNC = r'''
import json, os, shutil, sys
from pathlib import Path
repo = Path(__file__).resolve().parents[1]
argv = sys.argv[1:]
def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default
Path(repo / "engine_call.json").write_text(json.dumps({"argv": argv, "cwd": os.getcwd()}))
if os.environ.get("FAKE_ENGINE_FAIL", "") == "exit3":
    sys.exit(3)
out = Path(opt("--video_out_path"))
out.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(repo / "fake_out.mp4", out)
'''


class _EngineCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.video = self.dir / "final.mp4"
        self.audio = self.dir / "dub_audio.wav"
        subprocess.run([bin_path("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc=size=160x120:rate=25:duration=1.2", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(self.video)], check=True, capture_output=True)
        subprocess.run([bin_path("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
                        "-i", "sine=frequency=440:duration=1.2", "-ar", "48000", "-ac", "1",
                        str(self.audio)], check=True, capture_output=True)
        self.out = self.dir / "render"
        self.out.mkdir()
        self.work = self.dir / "work"
        self.work.mkdir()
        # only look for engine checkouts inside the temp folder (ignore any real checkout on this machine)
        real_roots = lipsync.repo_roots
        tmp_root = self.dir.resolve()

        def _roots(cfg):
            out = []
            for r in real_roots(cfg):
                try:
                    r = Path(r).resolve()
                except OSError:
                    continue
                if r == tmp_root or tmp_root in r.parents:
                    out.append(r)
            return out

        patcher = mock.patch.object(lipsync, "repo_roots", _roots)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    # -- fake checkouts -------------------------------------------------------
    def _musetalk_repo(self, name="MuseTalk", version="v15", modern=True, weights=True):
        repo = self.dir / name
        (repo / "scripts").mkdir(parents=True)
        (repo / "scripts" / "__init__.py").write_text("")
        (repo / "musetalk").mkdir()
        src = FAKE_MUSETALK + ('\n# --parsing_mode --version\n' if modern else "\n")
        (repo / "scripts" / "inference.py").write_text(src, encoding="utf-8")
        if weights:
            if version == "v15":
                wdir = repo / "models" / "musetalkV15"
                wdir.mkdir(parents=True)
                (wdir / "unet.pth").write_bytes(b"w" * 16)
                (wdir / "musetalk.json").write_text("{}")
            else:
                wdir = repo / "models" / "musetalk"
                wdir.mkdir(parents=True)
                (wdir / "pytorch_model.bin").write_bytes(b"w" * 16)
                (wdir / "musetalk.json").write_text("{}")
        (repo / "fake_out.mp4").write_bytes(self.video.read_bytes())
        return repo

    def _latentsync_repo(self, name="LatentSync", configs=("stage2.yaml", "stage2_512.yaml"),
                         weights=True, whisper=True):
        repo = self.dir / name
        (repo / "scripts").mkdir(parents=True)
        (repo / "scripts" / "__init__.py").write_text("")
        (repo / "latentsync").mkdir()
        (repo / "scripts" / "inference.py").write_text(FAKE_LATENTSYNC, encoding="utf-8")
        (repo / "configs" / "unet").mkdir(parents=True)
        for c in configs:
            (repo / "configs" / "unet" / c).write_text("model: {}\n")
        if weights:
            (repo / "checkpoints").mkdir(parents=True)
            (repo / "checkpoints" / "latentsync_unet.pt").write_bytes(b"w" * 16)
        if whisper:
            (repo / "checkpoints" / "whisper").mkdir(parents=True, exist_ok=True)
            (repo / "checkpoints" / "whisper" / "tiny.pt").write_bytes(b"w" * 16)
        (repo / "fake_out.mp4").write_bytes(self.video.read_bytes())
        return repo

    def _cfg(self, repo, **extra):
        lip = {"enabled": True, "backend": "auto", "repo_dir": str(repo), "python": sys.executable}
        lip.update(extra)
        return Config({"lipsync": lip})


class TestEngineSelection(_EngineCase):
    def test_auto_picks_the_engine_by_vram_tier(self):
        mt = self._musetalk_repo()
        ls = self._latentsync_repo()
        cfg = Config({"lipsync": {"repo_dir": str(self.dir), "command": []}})
        for vram in (6.0, 8.0, 12.0, 16.0):
            self.assertEqual(lipsync.choose_engine(cfg, info=_info(vram=vram)), ("musetalk", ""), vram)
        self.assertEqual(lipsync.choose_engine(cfg, info=_info(vram=24.0)), ("latentsync", ""))
        self.assertTrue(mt.is_dir() and ls.is_dir())

    def test_auto_without_gpu_explains_why(self):
        self._musetalk_repo()
        cfg = Config({"lipsync": {"repo_dir": str(self.dir), "command": []}})
        eng, why = lipsync.choose_engine(cfg, info=_info(vendor="none", vram=0.0))
        self.assertEqual(eng, "")
        self.assertIn("needs a CUDA GPU", why)
        eng, why = lipsync.choose_engine(cfg, info=_info(vendor="nvidia", vram=2.0))
        self.assertEqual(eng, "")
        self.assertIn("2.0 GB", why)

    def test_auto_falls_back_to_the_installed_engine(self):
        ls = self._latentsync_repo()
        cfg = Config({"lipsync": {"repo_dir": str(ls), "command": []}})
        self.assertEqual(lipsync.choose_engine(cfg, info=_info(vram=12.0)), ("latentsync", ""))
        eng, why = lipsync.choose_engine(cfg, info=_info(vram=6.0))
        self.assertEqual(eng, "")
        self.assertIn("do not fit", why)
        self.assertIn("MuseTalk", why)

    def test_auto_with_nothing_installed_names_the_install_hint(self):
        empty = self.dir / "empty"
        empty.mkdir()
        cfg = Config({"lipsync": {"repo_dir": str(empty), "command": []}})
        with mock.patch.object(lipsync, "repo_roots", lambda c: [empty.resolve()]):
            eng, why = lipsync.choose_engine(cfg, info=_info(vram=12.0))
        self.assertEqual(eng, "")
        self.assertIn("no lip-sync engine installed", why)
        self.assertIn("MuseTalk", why)

    def test_explicit_backend_and_command_wins(self):
        ls = self._latentsync_repo()
        cfg = Config({"lipsync": {"repo_dir": str(ls), "backend": "musetalk", "command": []}})
        eng, why = lipsync.choose_engine(cfg, info=_info(vram=24.0))
        self.assertEqual(eng, "")
        self.assertIn("musetalk repo not found", why)
        cfg = Config({"lipsync": {"repo_dir": str(ls), "backend": "musetalk",
                                  "command": ["tool", "--out", "{out}"]}})
        self.assertEqual(lipsync.choose_engine(cfg, info=_info(vram=24.0)), ("command", ""))
        cfg = Config({"lipsync": {"repo_dir": str(ls), "backend": "latentsync", "command": []}})
        self.assertEqual(lipsync.choose_engine(cfg, info=_info(vram=6.0)), ("latentsync", ""))  # forced wins

    def test_repo_dir_can_be_the_parent_folder(self):
        mt = self._musetalk_repo(name="MuseTalk")
        cfg = Config({"lipsync": {"repo_dir": str(self.dir), "command": []}})
        with mock.patch.object(lipsync, "repo_roots", lambda c: [self.dir.resolve()]):
            self.assertEqual(lipsync.find_repo(cfg, "musetalk"), mt.resolve())
            self.assertIsNone(lipsync.find_repo(cfg, "latentsync"))   # MuseTalk's configs/ is not LatentSync


class TestMusetalkInvocation(_EngineCase):
    def test_command_uses_the_1_5_cli_and_writes_the_inference_yaml(self):
        repo = self._musetalk_repo()
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "musetalk", self.video, self.audio,
                                        self.out / "final_lipsync.mp4", self.work, info=_info(vram=12.0))
        self.assertEqual(inv["reason"], "")
        self.assertEqual(inv["backend"], "musetalk-1.5")
        self.assertEqual(inv["cwd"], str(repo.resolve()))
        cmd = inv["cmd"]
        self.assertEqual(cmd[:3], [sys.executable, "-m", "scripts.inference"])
        self.assertEqual(cmd[cmd.index("--version") + 1], "v15")
        unet = Path(cmd[cmd.index("--unet_model_path") + 1])
        self.assertEqual((unet.parent.name, unet.name), ("musetalkV15", "unet.pth"))
        self.assertTrue(cmd[cmd.index("--unet_config") + 1].endswith("musetalk.json"))
        self.assertIn("--use_float16", cmd)
        self.assertEqual(cmd[cmd.index("--batch_size") + 1], "8")       # 12 GB card: batch 8
        self.assertEqual(cmd[cmd.index("--parsing_mode") + 1], "jaw")
        self.assertEqual(cmd[cmd.index("--extra_margin") + 1], "10")
        yaml_path = Path(cmd[cmd.index("--inference_config") + 1])
        text = yaml_path.read_text(encoding="utf-8")
        self.assertIn("task_0:", text)
        self.assertIn(self.video.resolve().as_posix(), text)
        self.assertIn(self.audio.resolve().as_posix(), text)
        self.assertIn('result_name: "lipsync_raw.mp4"', text)

    def test_six_gb_card_gets_a_small_batch_and_no_float16_when_disabled(self):
        repo = self._musetalk_repo()
        cfg = self._cfg(repo, float16=False, batch_size=0)
        inv = lipsync.engine_invocation(cfg, "musetalk", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=6.0))
        cmd = inv["cmd"]
        self.assertEqual(cmd[cmd.index("--batch_size") + 1], "4")
        self.assertNotIn("--use_float16", cmd)
        cfg = self._cfg(repo, batch_size=2)
        inv = lipsync.engine_invocation(cfg, "musetalk", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=12.0))
        self.assertEqual(inv["cmd"][inv["cmd"].index("--batch_size") + 1], "2")

    def test_missing_weights_are_reported_with_the_download_hint(self):
        repo = self._musetalk_repo(weights=False)
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "musetalk", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=12.0))
        self.assertIn("weights missing", inv["reason"])
        self.assertIn("unet.pth", inv["reason"])
        self.assertIn("download_weights.sh", inv["reason"])
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg,
                                log=lambda *a: None, info=_info(vram=12.0))
        self.assertFalse(r["applied"])
        self.assertIn("weights missing", r["reason"])

    def test_musetalk_1_0_checkout_and_weights(self):
        repo = self._musetalk_repo(version="v1", modern=False)
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "musetalk", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=12.0))
        self.assertEqual(inv["backend"], "musetalk-1.0")
        cmd = inv["cmd"]
        self.assertTrue(cmd[cmd.index("--unet_model_path") + 1].endswith("pytorch_model.bin"))
        self.assertNotIn("--version", cmd)          # old CLI does not know --version
        self.assertNotIn("--parsing_mode", cmd)
        self.assertNotIn("--extra_margin", cmd)

    def test_auto_version_prefers_v15_weights(self):
        repo = self._musetalk_repo(version="v15")
        self.assertEqual(lipsync.musetalk_version(repo, Config()), "v15")
        self.assertEqual(lipsync.musetalk_version(repo, Config({"lipsync": {"model": "v1"}})), "v1")
        repo2 = self._musetalk_repo(name="MuseTalkOld", version="v1")
        self.assertEqual(lipsync.musetalk_version(repo2, Config()), "v1")


class TestLatentsyncInvocation(_EngineCase):
    def test_1_5_command_uses_deepcache(self):
        repo = self._latentsync_repo()
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "latentsync", self.video, self.audio,
                                        self.out / "final_lipsync.mp4", self.work, info=_info(vram=12.0))
        self.assertEqual(inv["reason"], "")
        self.assertEqual(inv["backend"], "latentsync-1.5")
        self.assertEqual(inv["cwd"], str(repo.resolve()))
        cmd = inv["cmd"]
        self.assertEqual(cmd[:3], [sys.executable, "-m", "scripts.inference"])
        self.assertTrue(cmd[cmd.index("--unet_config_path") + 1].endswith("stage2.yaml"))
        self.assertTrue(cmd[cmd.index("--inference_ckpt_path") + 1].endswith("latentsync_unet.pt"))
        self.assertEqual(cmd[cmd.index("--inference_steps") + 1], "20")
        self.assertEqual(cmd[cmd.index("--guidance_scale") + 1], "1.5")
        self.assertIn("--enable_deepcache", cmd)
        self.assertEqual(cmd[cmd.index("--video_path") + 1], str(self.video.resolve()))
        self.assertEqual(cmd[cmd.index("--audio_path") + 1], str(self.audio.resolve()))
        self.assertTrue(Path(inv["raw"]).is_absolute())

    def test_24gb_picks_1_6_and_deepcache_can_be_disabled(self):
        repo = self._latentsync_repo()
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "latentsync", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=24.0))
        self.assertEqual(inv["backend"], "latentsync-1.6")
        cmd = inv["cmd"]
        self.assertTrue(cmd[cmd.index("--unet_config_path") + 1].endswith("stage2_512.yaml"))
        cfg = self._cfg(repo, deepcache=False, steps=30, guidance_scale=2.0, model="1.5")
        inv = lipsync.engine_invocation(cfg, "latentsync", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=24.0))
        cmd = inv["cmd"]
        self.assertEqual(inv["backend"], "latentsync-1.5")
        self.assertNotIn("--enable_deepcache", cmd)
        self.assertEqual(cmd[cmd.index("--inference_steps") + 1], "30")
        self.assertEqual(cmd[cmd.index("--guidance_scale") + 1], "2.0")

    def test_missing_config_or_weights_is_reported(self):
        repo = self._latentsync_repo(configs=("stage2.yaml",))
        cfg = self._cfg(repo, model="1.6")
        inv = lipsync.engine_invocation(cfg, "latentsync", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=24.0))
        self.assertIn("config missing", inv["reason"])
        self.assertIn("stage2_512.yaml", inv["reason"])
        repo = self._latentsync_repo(name="LatentSyncNoW", weights=False)
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "latentsync", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=12.0))
        self.assertIn("weights missing", inv["reason"])
        self.assertIn("setup_env.sh", inv["reason"])
        repo = self._latentsync_repo(name="LatentSyncNoWhisper", whisper=False)
        cfg = self._cfg(repo)
        inv = lipsync.engine_invocation(cfg, "latentsync", self.video, self.audio,
                                        self.out / "x.mp4", self.work, info=_info(vram=12.0))
        self.assertIn("whisper", inv["reason"])


class TestBuiltinEngineRuns(_EngineCase):
    def test_musetalk_run_is_remuxed_with_the_dub_audio(self):
        repo = self._musetalk_repo()
        cfg = self._cfg(repo)
        logs: list[str] = []
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg,
                                log=logs.append, info=_info(vram=12.0))
        self.assertTrue(r["applied"], r)
        self.assertEqual(r["backend"], "musetalk-1.5")
        out = self.out / "final_lipsync.mp4"
        self.assertEqual(Path(r["video"]), out)
        info = probe(out)
        self.assertTrue(info["has_video"])
        self.assertTrue(info["has_audio"])                 # the fake engine wrote a silent video
        self.assertAlmostEqual(float(info["duration"]), 1.2, delta=0.3)
        call = json.loads((repo / "engine_call.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(call["cwd"]).resolve(), repo.resolve())
        self.assertIn("--use_float16", call["argv"])
        self.assertTrue(any("mouth re-rendered by musetalk-1.5" in ln for ln in logs))

    def test_latentsync_run_is_remuxed_with_the_dub_audio(self):
        repo = self._latentsync_repo()
        cfg = self._cfg(repo)
        logs: list[str] = []
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg,
                                log=logs.append, info=_info(vram=12.0))
        self.assertTrue(r["applied"], r)
        self.assertEqual(r["backend"], "latentsync-1.5")
        out = self.out / "final_lipsync.mp4"
        info = probe(out)
        self.assertTrue(info["has_video"])
        self.assertTrue(info["has_audio"])
        self.assertAlmostEqual(float(info["duration"]), 1.2, delta=0.3)
        call = json.loads((repo / "engine_call.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(call["cwd"]).resolve(), repo.resolve())
        self.assertIn("--enable_deepcache", call["argv"])

    def test_engine_that_exits_0_without_output_is_not_applied(self):
        # MuseTalk catches per-task errors and still exits 0: the missing output must keep the plain video
        repo = self._musetalk_repo()
        cfg = self._cfg(repo)
        logs: list[str] = []
        with mock.patch.dict(os.environ, {"FAKE_ENGINE_FAIL": "silent"}):
            r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg,
                                    log=logs.append, info=_info(vram=12.0))
        self.assertFalse(r["applied"])
        self.assertTrue(r["reason"].startswith("exit 0"))
        self.assertIn("Error occurred during processing", r["reason"])
        self.assertFalse((self.out / "final_lipsync.mp4").exists())
        self.assertTrue(any("keeping the video without lip-sync" in ln for ln in logs))

    def test_engine_nonzero_exit_is_not_applied(self):
        repo = self._latentsync_repo()
        cfg = self._cfg(repo)
        with mock.patch.dict(os.environ, {"FAKE_ENGINE_FAIL": "exit3"}):
            r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg,
                                    log=lambda *a: None, info=_info(vram=12.0))
        self.assertFalse(r["applied"])
        self.assertEqual(r["backend"], "latentsync-1.5")
        self.assertTrue(r["reason"].startswith("exit 3"))
        self.assertFalse((self.out / "final_lipsync.mp4").exists())

    def test_custom_command_still_wins_over_the_auto_engine(self):
        repo = self._musetalk_repo()
        code = "import sys, pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'x' * 2000)"
        cfg = self._cfg(repo, command=[sys.executable, "-c", code, "{out}"])
        r = lipsync.run_lipsync(self.video, self.audio, self.out, self.work, cfg,
                                log=lambda *a: None, info=_info(vram=12.0))
        self.assertTrue(r["applied"])
        self.assertEqual(r["backend"], Path(sys.executable).name)      # not musetalk-1.5
        self.assertFalse((repo / "engine_call.json").exists())


if __name__ == "__main__":
    unittest.main()
