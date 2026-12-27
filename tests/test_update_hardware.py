"""Tests for hardware auto-adaptation and the guarded auto-update (pure Python + git, no GPU/models)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import hardware, update  # noqa: E402
from duborchestra.config import Config  # noqa: E402

GIT = shutil.which("git")


def git(cwd, *args):
    r = subprocess.run([GIT, "-C", str(cwd), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def _info(kind="none", vram=0.0):
    return {"os": "Test", "machine": "x", "python": "3.11", "cpu_count": 8, "ram_gb": 16.0,
            "gpu": {"kind": kind, "name": "Test GPU" if kind == "cuda" else "", "vram_gb": vram,
                    "torch": "2.10.0", "torch_cuda": "12.6" if kind == "cuda" else None, "nvidia_smi": None}}


class TestHardwareProfile(unittest.TestCase):
    def test_auto_big_gpu(self):
        p = hardware.resolve(Config(), _info("cuda", 12.0))
        self.assertEqual((p["device"], p["asr_compute_type"], p["tts_backend"], p["llm_gpu_layers"]),
                         ("cuda", "float16", "voxcpm", -1))

    def test_auto_small_gpu(self):
        p = hardware.resolve(Config(), _info("cuda", 2.0))
        self.assertEqual(p["device"], "cuda")
        self.assertEqual(p["asr_compute_type"], "int8_float16")
        self.assertEqual(p["tts_backend"], "edge")
        self.assertEqual(p["llm_gpu_layers"], 0)

    def test_auto_mid_gpu(self):
        p = hardware.resolve(Config(), _info("cuda", 6.0))
        self.assertEqual(p["tts_backend"], "edge")          # 6 GB < 7.5 GB clone threshold
        self.assertEqual(p["llm_gpu_layers"], -1)           # 6 GB >= 5.5 GB LLM threshold

    def test_auto_cpu_only(self):
        p = hardware.resolve(Config(), _info())
        self.assertEqual((p["device"], p["asr_compute_type"], p["tts_backend"], p["llm_gpu_layers"]),
                         ("cpu", "int8", "edge", 0))

    def test_auto_mps_runs_cpu_pipeline(self):
        p = hardware.resolve(Config(), _info("mps", 0.0))
        self.assertEqual(p["device"], "cpu")
        self.assertEqual(p["tts_backend"], "edge")

    def test_explicit_values_win(self):
        cfg = Config({"device": "cpu", "tts": {"backend": "voxcpm"}, "asr": {"compute_type": "float32"},
                      "translate": {"n_gpu_layers": 5}})
        p = hardware.resolve(cfg, _info("cuda", 12.0))
        self.assertEqual((p["device"], p["asr_compute_type"], p["tts_backend"], p["llm_gpu_layers"]),
                         ("cpu", "float32", "voxcpm", 5))

    def test_cuda_requested_without_gpu_falls_back(self):
        p = hardware.resolve(Config({"device": "cuda"}), _info())
        self.assertEqual(p["device"], "cpu")
        self.assertTrue(p["fallback"])

    def test_describe(self):
        p = hardware.resolve(Config(), _info("cuda", 12.0))
        s = hardware.describe(p)
        self.assertIn("device=cuda", s)
        self.assertIn("tts=voxcpm", s)

    def test_detect_runs(self):
        info = hardware.detect()
        self.assertIn("cpu_count", info)
        self.assertGreater(info["cpu_count"], 0)
        self.assertIn(info["gpu"]["kind"], ("cuda", "mps", "none"))


@unittest.skipUnless(GIT, "git not installed")
class TestGuardedUpdate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.origin = self.base / "origin.git"
        subprocess.run([GIT, "init", "--bare", "-b", "main", str(self.origin)], check=True, capture_output=True)
        self.work = self.base / "work"
        subprocess.run([GIT, "clone", str(self.origin), str(self.work)], check=True, capture_output=True)
        self._ident(self.work)
        (self.work / "README.md").write_text("v1\n", encoding="utf-8", newline="\n")
        (self.work / "pyproject.toml").write_text("[project]\nname='x'\nversion='0.1.0'\n", encoding="utf-8", newline="\n")
        (self.work / "requirements.txt").write_text("numpy\n", encoding="utf-8", newline="\n")
        git(self.work, "add", "-A")
        git(self.work, "commit", "-m", "init")
        git(self.work, "push", "-u", "origin", "main")
        self.state = self.base / "state"
        self.cfg = Config({"workdir": str(self.state), "update": {"mode": "auto", "channel": "main", "interval_hours": 0}})

    def tearDown(self):
        self.tmp.cleanup()

    def _ident(self, repo):
        git(repo, "config", "user.name", "Test")
        git(repo, "config", "user.email", "test@example.com")

    def _push(self, files: dict, msg="change"):
        if not hasattr(self, "_pusher"):          # one reusable second clone keeps the test fast
            self._pusher = self.base / "pusher"
            subprocess.run([GIT, "clone", str(self.origin), str(self._pusher)], check=True, capture_output=True)
            self._ident(self._pusher)
        for name, content in files.items():
            p = self._pusher / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8", newline="\n")
        git(self._pusher, "add", "-A")
        git(self._pusher, "commit", "-m", msg)
        git(self._pusher, "push", "origin", "main")

    def test_up_to_date(self):
        res = update.check(self.work, self.cfg)
        self.assertEqual(res["status"], "up_to_date")

    def test_auto_update_code_only(self):
        self._push({"README.md": "v2\n"})
        res = update.auto_update(self.cfg, root=self.work)
        self.assertTrue(res.get("applied"), res)
        self.assertEqual(res["status"], "updated")
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v2\n")
        self.assertEqual(update.check(self.work, self.cfg)["status"], "up_to_date")

    def test_deps_change_needs_manual(self):
        self._push({"pyproject.toml": "[project]\nname='x'\nversion='0.2.0'\n"})
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "needs_manual")
        self.assertFalse(res.get("applied"))
        self.assertIn("version='0.1.0'", (self.work / "pyproject.toml").read_text(encoding="utf-8"))   # not pulled

    def test_dirty_tree_skipped(self):
        self._push({"README.md": "v2\n"})
        (self.work / "README.md").write_text("local edit\n", encoding="utf-8")
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "dirty")
        self.assertFalse(res.get("applied"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "local edit\n")

    def test_local_commits_ahead_not_touched(self):
        self._push({"README.md": "v2\n"})
        (self.work / "README.md").write_text("my own work\n", encoding="utf-8")
        git(self.work, "commit", "-am", "local")
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "diverged")
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "my own work\n")

    def test_notify_mode_never_pulls(self):
        cfg = Config({"workdir": str(self.state), "update": {"mode": "notify", "channel": "main"}})
        self._push({"README.md": "v2\n"})
        res = update.auto_update(cfg, root=self.work)
        self.assertEqual(res["status"], "update_available")
        self.assertEqual(res["behind"], 1)
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v1\n")

    def test_off_mode(self):
        cfg = Config({"workdir": str(self.state), "update": {"mode": "off"}})
        res = update.auto_update(cfg, root=self.work)
        self.assertEqual(res["status"], "disabled")

    def test_throttle_caches_then_force(self):
        cfg = Config({"workdir": str(self.state), "update": {"mode": "auto", "channel": "main", "interval_hours": 24}})
        self._push({"README.md": "v2\n"})
        res1 = update.auto_update(cfg, root=self.work)
        self.assertTrue(res1.get("applied"))
        self._push({"README.md": "v3\n"})
        res2 = update.auto_update(cfg, root=self.work)          # within interval -> cached, no pull
        self.assertTrue(res2.get("cached"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v2\n")
        res3 = update.auto_update(cfg, root=self.work, force=True)
        self.assertTrue(res3.get("applied"))
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v3\n")

    def test_rollback_when_self_check_fails(self):
        self._push({"duborchestra/__init__.py": "", "duborchestra/pipeline.py": "raise ImportError('boom')\n"})
        res = update.auto_update(self.cfg, root=self.work)
        self.assertEqual(res["status"], "rolled_back")
        self.assertFalse(res.get("applied"))
        self.assertFalse((self.work / "duborchestra" / "pipeline.py").exists())   # rolled back to prev commit
        self.assertEqual((self.work / "README.md").read_text(encoding="utf-8"), "v1\n")

    def test_not_git(self):
        res = update.auto_update(self.cfg, root=self.base / "plain")
        self.assertEqual(res["status"], "not_git")

    def test_pick_latest_tag(self):
        text = ("aaa\trefs/tags/v0.1.0\nbbb\trefs/tags/v0.10.0\nccc\trefs/tags/v0.2.0\nddd\trefs/tags/not-a-version\n")
        self.assertEqual(update._pick_latest_tag(text), "v0.10.0")
        self.assertIsNone(update._pick_latest_tag(""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
