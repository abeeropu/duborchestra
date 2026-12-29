"""`duborchestra lipsync-setup`: install MuseTalk 1.5 into its own venv (all external commands faked)."""

import argparse
import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import yaml

from duborchestra import lipsync_setup as ls
from duborchestra.config import Config
from duborchestra.stages import lipsync as lip


def _fake_checkout(repo: Path) -> None:
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "inference.py").write_text("# fake\n", encoding="utf-8")
    (repo / "musetalk").mkdir(parents=True, exist_ok=True)
    (repo / "musetalk" / "__init__.py").write_text("", encoding="utf-8")


def _fake_weights(repo: Path) -> None:
    for _r, _f, rel in ls.MUSETALK_WEIGHTS:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"w" * 2048)
    for _u, rel in ls.EXTRA_WEIGHTS:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"w" * 2048)
    p = repo / ls.FACE_PARSE_WEIGHT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"w" * 2048)


class _Runner:
    """Fake command runner: records argv, simulates clone / venv / pip / mim / gdown / verify."""

    def __init__(self, fail_on: str = "", rc: int = 1):
        self.calls: list[list[str]] = []
        self.fail_on = fail_on
        self.rc = rc

    def __call__(self, cmd, cwd=None):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        joined = " ".join(cmd)
        if self.fail_on and self.fail_on in joined:
            return self.rc, "boom: simulated failure"
        if Path(cmd[0]).name.lower().startswith("git") and cmd[1:2] == ["clone"]:
            repo = Path(cmd[-1])
            _fake_checkout(repo)
            return 0, "Cloning into 'MuseTalk'..."
        if len(cmd) >= 3 and Path(cmd[0]).name.startswith("uv") and cmd[1:2] == ["venv"]:
            venv = Path(cmd[-1])
            py = ls.venv_python(venv)
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("", encoding="utf-8")
            (py.with_name("mim")).write_text("", encoding="utf-8")
            return 0, ""
        if "gdown" in cmd and "-O" in cmd:
            dest = Path(cmd[cmd.index("-O") + 1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"g" * 2048)
            return 0, ""
        if cmd[-2:] == ["-c", ls.VERIFY_CODE] or (len(cmd) >= 3 and cmd[-2] == "-c" and cmd[-1] == ls.VERIFY_CODE):
            return 0, "ok 2.0.1+cu118 cuda True"
        return 0, ""


class _Downloads:
    def __init__(self):
        self.calls: list[tuple[str, Path]] = []

    def __call__(self, url, dest):
        self.calls.append((url, Path(dest)))
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"x" * 2048)


class TestMuseTalkSetup(unittest.TestCase):
    def _setup(self, tmp, runner=None, downloader=None, cfg=None, uv=True):
        logs: list[str] = []
        runner = runner or _Runner()
        downloader = downloader or _Downloads()
        # CI has no uv / python3.10 on PATH: pretend uv is installed unless the test says otherwise
        patch = mock.patch.object(ls, "_find_uv", lambda r: ["uv"]) if uv else mock.patch.object(
            ls, "_find_uv", ls._find_uv)
        with patch:
            res = ls.setup_musetalk(cfg or Config(), target_dir=tmp, log=logs.append, runner=runner,
                                    downloader=downloader)
        return res, runner, downloader, logs

    def test_fresh_install_clones_installs_weights_and_verifies(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, runner, dl, logs = self._setup(tmp)
            repo = tmp / "MuseTalk"
            self.assertTrue(res["ok"], res["reason"])
            self.assertEqual(res["repo"], str(repo))
            self.assertEqual(res["python"], str(ls.venv_python(repo / ".venv")))
            self.assertEqual(res["backend"], "musetalk-1.5")
            self.assertEqual([s["name"] for s in res["steps"]], ["clone", "venv", "weights", "verify"])
            self.assertTrue(all(s["ok"] for s in res["steps"]))
            self.assertTrue((repo / ".venv" / ls.VENV_MARKER).is_file())
            cmds = runner.calls
            flat = [" ".join(c) for c in cmds]
            clone = [c for c in cmds if Path(c[0]).name.lower().startswith("git") and c[1:2] == ["clone"]]
            self.assertEqual(len(clone), 1)
            self.assertIn("--depth", clone[0])
            self.assertEqual(clone[0][-2], ls.MUSETALK_GIT)
            self.assertTrue(any("venv" in c and "--python" in c and "3.10" in c for c in cmds))
            torch_cmd = next(c for c in cmds if any("torch==2.0.1" in x for x in c))
            self.assertIn("--extra-index-url", torch_cmd)
            self.assertIn(ls.TORCH_INDEX, torch_cmd)
            self.assertIn("torch==2.0.1+cu118", torch_cmd)          # local version pin: the cu118 wheel
            self.assertIn("torchvision==0.15.2+cu118", torch_cmd)
            self.assertIn("torchaudio==2.0.2+cu118", torch_cmd)
            req = next(c for c in cmds if any("diffusers==0.30.2" in x for x in c))
            for pkg in ("numpy==1.23.5", "opencv-python-headless==4.9.0.80", "transformers==4.39.2",
                        "face-alignment==1.4.1", "openmim", "gdown"):
                self.assertIn(pkg, req)
            self.assertFalse(any("tensorflow" in x for x in req))          # training/UI extras are skipped
            mim_calls = [c for c in cmds if "mim" in " ".join(c[:2])]
            self.assertEqual([c[-1] for c in mim_calls], ls.MMLAB)
            self.assertTrue(mim_calls[0][0].endswith("mim"))               # the venv's mim executable
            self.assertTrue(any("gdown" in c for c in cmds))
            self.assertTrue(any(c[-1] == ls.VERIFY_CODE for c in cmds))
            self.assertTrue(any("needs ~12 GB" in ln for ln in logs))
            # HF + pytorch.org downloads (gdown covers the face-parse weight)
            urls = [u for u, _ in dl.calls]
            self.assertIn("https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth", urls)
            self.assertIn("https://huggingface.co/ByteDance/LatentSync/resolve/main/latentsync_syncnet.pt", urls)
            self.assertIn("https://download.pytorch.org/models/resnet18-5c106cde.pth", urls)
            self.assertEqual(len(dl.calls), len(ls.MUSETALK_WEIGHTS) + len(ls.EXTRA_WEIGHTS))
            dests = {str(p) for _, p in dl.calls}
            self.assertIn(str(repo / "models" / "musetalkV15" / "unet.pth"), dests)
            self.assertFalse(any("79999_iter" in u for u in urls))         # that one comes via gdown

    def test_hf_endpoint_env_is_respected(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}):
            _res, _runner, dl, _logs = self._setup(Path(td))
            self.assertTrue(all(u.startswith("https://hf-mirror.com/") for u, _ in dl.calls if "huggingface" in u
                                or "hf-mirror" in u))
            self.assertTrue(any(u.startswith("https://hf-mirror.com/TMElyralab/MuseTalk/") for u, _ in dl.calls))

    def test_resume_skips_checkout_venv_and_existing_weights(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "MuseTalk"
            _fake_checkout(repo)
            _fake_weights(repo)
            venv = repo / ".venv"
            py = ls.venv_python(venv)
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("", encoding="utf-8")
            (venv / ls.VENV_MARKER).write_text("ok\n", encoding="utf-8")
            res, runner, dl, logs = self._setup(Path(td))
            self.assertTrue(res["ok"], res["reason"])
            self.assertEqual(dl.calls, [])
            self.assertFalse(any(Path(c[0]).name.lower().startswith("git") for c in runner.calls))
            self.assertFalse(any("pip" in c for c in runner.calls))
            self.assertFalse(any("mim" in " ".join(c[:2]) for c in runner.calls))
            self.assertEqual(len(runner.calls), 1)                        # only the verify import check
            self.assertTrue(any("already there" in ln for ln in logs))
            self.assertTrue(any("venv already ready" in ln for ln in logs))

    def test_missing_git_is_reported(self):
        real_which = shutil.which
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(ls.shutil, "which", lambda n, *a, **k: None if "git" in str(n) else real_which(n)):
            res, _runner, _dl, _logs = self._setup(Path(td))
            self.assertFalse(res["ok"])
            self.assertEqual(res["steps"][-1]["name"], "clone")
            self.assertIn("git is not installed", res["reason"])

    def test_clone_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            res, _runner, _dl, _logs = self._setup(Path(td), runner=_Runner(fail_on="clone --depth"))
            self.assertFalse(res["ok"])
            self.assertIn("git clone failed", res["reason"])
            self.assertIn("simulated failure", res["reason"])

    def test_pip_failure_stops_at_venv_step(self):
        with tempfile.TemporaryDirectory() as td:
            res, _runner, dl, _logs = self._setup(Path(td), runner=_Runner(fail_on="torch==2.0.1+cu118"))
            self.assertFalse(res["ok"])
            self.assertEqual([s["name"] for s in res["steps"]], ["clone", "venv"])
            self.assertIn("installing torch 2.0.1 + cu118 failed", res["reason"])
            self.assertEqual(dl.calls, [])                                # no weights after a failed install

    def test_mim_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            res, _runner, _dl, _logs = self._setup(Path(td), runner=_Runner(fail_on="mmcv==2.0.1"))
            self.assertFalse(res["ok"])
            self.assertIn("installing mmcv==2.0.1 failed", res["reason"])

    def test_gdown_failure_stops_at_weights_step(self):
        with tempfile.TemporaryDirectory() as td:
            res, _runner, _dl, _logs = self._setup(Path(td), runner=_Runner(fail_on="-m gdown"))
            self.assertFalse(res["ok"])
            self.assertEqual(res["steps"][-1]["name"], "weights")
            self.assertIn("79999_iter.pth", res["reason"])

    def test_verify_failure_is_reported_and_marker_not_written(self):
        with tempfile.TemporaryDirectory() as td:
            res, _runner, _dl, _logs = self._setup(Path(td), runner=_Runner(fail_on=ls.VERIFY_CODE))
            self.assertFalse(res["ok"])
            self.assertEqual(res["steps"][-1]["name"], "verify")
            self.assertIn("engine environment check failed", res["reason"])
            self.assertFalse((Path(td) / "MuseTalk" / ".venv" / ls.VENV_MARKER).exists())

    def test_no_uv_and_no_python310_fails_with_hint(self):
        real_which = shutil.which
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(ls.shutil, "which",
                               lambda n, *a, **k: None if str(n) in ("uv", "uv.exe", "python3.10", "python3.10.exe")
                               else real_which(n)):
            res, _runner, _dl, _logs = self._setup(Path(td), runner=_Runner(fail_on="pip install --quiet uv"),
                                                   uv=False)
            self.assertFalse(res["ok"])
            self.assertIn("no uv and no python3.10", res["reason"])

    def test_python310_venv_fallback_uses_pip_inside_the_venv(self):
        real_which = shutil.which
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(ls.shutil, "which",
                               lambda n, *a, **k: "/usr/bin/python3.10" if str(n).startswith("python3.10")
                               else (None if str(n) in ("uv", "uv.exe") else real_which(n))):
            runner = _Runner()
            orig = runner.__call__

            def call(cmd, cwd=None):
                if cmd[:3] == ["/usr/bin/python3.10", "-m", "venv"]:
                    runner.calls.append(list(cmd))
                    venv = Path(cmd[-1])
                    py = ls.venv_python(venv)
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.write_text("", encoding="utf-8")
                    return 0, ""
                return orig(cmd, cwd=cwd)

            runner.calls = []
            res, runner2, _dl, _logs = self._setup(Path(td), runner=call, uv=False)
            self.assertTrue(res["ok"], res["reason"])
            flat = [" ".join(c) for c in runner.calls]
            self.assertTrue(any("/usr/bin/python3.10 -m venv" in f for f in flat))
            py = str(ls.venv_python(Path(td) / "MuseTalk" / ".venv"))
            self.assertTrue(any(f.startswith(py + " -m pip install") for f in flat))
            self.assertTrue(any("torch==2.0.1" in f and f.startswith(py + " -m pip install") for f in flat))


class TestCheckAndConfig(unittest.TestCase):
    def test_check_reports_missing_weights_then_ok(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "MuseTalk"
            _fake_checkout(repo)
            res = ls.check_musetalk(Config(), target_dir=td, log=lambda *_: None, runner=_Runner())
            self.assertFalse(res["ok"])
            self.assertIn("weight file(s) missing", res["reason"])
            self.assertIn("models/musetalkV15/unet.pth", res["missing"])
            _fake_weights(repo)
            res = ls.check_musetalk(Config(), target_dir=td, log=lambda *_: None, runner=_Runner())
            self.assertFalse(res["ok"])
            self.assertIn("no engine venv", res["reason"])
            venv = repo / ".venv"
            py = ls.venv_python(venv)
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("", encoding="utf-8")
            res = ls.check_musetalk(Config(), target_dir=td, log=lambda *_: None, runner=_Runner())
            self.assertTrue(res["ok"], res["reason"])
            res = ls.check_musetalk(Config(), target_dir=str(Path(td) / "nope"), log=lambda *_: None, runner=_Runner())
            self.assertFalse(res["ok"])
            self.assertIn("no MuseTalk checkout", res["reason"])

    def test_save_config_writes_repo_and_python_and_keeps_other_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.yaml"
            p.write_text("source_lang: tr\ntarget_lang: hi\nlipsync:\n  enabled: true\n  timeout: 900\n",
                         encoding="utf-8")
            out = ls.save_config("/engines/MuseTalk", "/engines/MuseTalk/.venv/bin/python", path=p)
            self.assertEqual(out, p)
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertEqual(data["source_lang"], "tr")
            self.assertEqual(data["target_lang"], "hi")
            self.assertEqual(data["lipsync"]["repo_dir"], "/engines/MuseTalk")
            self.assertEqual(data["lipsync"]["python"], "/engines/MuseTalk/.venv/bin/python")
            self.assertIs(data["lipsync"]["enabled"], True)              # existing lipsync keys survive
            self.assertEqual(data["lipsync"]["timeout"], 900)
            # a new file is created when there is none, and a broken file is replaced by a clean one
            p2 = Path(td) / "new" / "config.yaml"
            ls.save_config("/r", "/py", path=p2)
            self.assertEqual(yaml.safe_load(p2.read_text(encoding="utf-8"))["lipsync"]["repo_dir"], "/r")
            p2.write_text("not: [valid: yaml", encoding="utf-8")
            ls.save_config("/r2", "/py2", path=p2)
            self.assertEqual(yaml.safe_load(p2.read_text(encoding="utf-8"))["lipsync"]["repo_dir"], "/r2")

    def test_engines_root_precedence(self):
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(Path(td) / "home")}):
            os.environ.pop("DUBORCHESTRA_ENGINES_DIR", None)
            self.assertEqual(ls.engines_root(Config()), Path(td) / "home" / "engines")
            self.assertEqual(ls.engines_root(Config({"lipsync": {"repo_dir": str(Path(td) / "my" / "MuseTalk")}})),
                             Path(td) / "my")
            self.assertEqual(ls.engines_root(Config({"lipsync": {"repo_dir": str(Path(td) / "my")}})),
                             Path(td) / "my")
            with mock.patch.dict(os.environ, {"DUBORCHESTRA_ENGINES_DIR": str(Path(td) / "env")}):
                self.assertEqual(ls.engines_root(Config()), Path(td) / "env")

    def test_find_repo_sees_an_engine_installed_under_home_engines(self):
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(Path(td) / "home")}):
            os.environ.pop("DUBORCHESTRA_ENGINES_DIR", None)
            repo = Path(td) / "home" / "engines" / "MuseTalk"
            _fake_checkout(repo)
            with mock.patch.object(lip, "repo_roots", wraps=lip.repo_roots):
                found = lip.find_repo(Config({"lipsync": {"repo_dir": ""}}), "musetalk")
            self.assertEqual(found, repo.resolve())

    def test_cli_setup_saves_config_and_check_reports(self):
        with tempfile.TemporaryDirectory() as td:
            out = io.StringIO()
            res = {"ok": True, "repo": td, "python": td + "/py", "steps": [{"name": "verify", "ok": True}]}
            saved = {}
            with mock.patch.object(ls, "setup_musetalk", lambda cfg, target_dir=None: res), \
                 mock.patch.object(ls, "save_config", lambda r, p: saved.update(repo=r, py=p) or Path(td) / "c.yaml"):
                args = argparse.Namespace(dir=None, check=False, no_save=False)
                with redirect_stdout(out):
                    rc = ls.cli(args, Config())
            self.assertEqual(rc, 0)
            self.assertEqual(saved, {"repo": td, "py": td + "/py"})
            self.assertIn("saved lipsync.repo_dir + lipsync.python", out.getvalue())
            self.assertIn("--lipsync", out.getvalue())
            # failure path
            out = io.StringIO()
            bad = {"ok": False, "repo": td, "python": "", "steps": [{"name": "venv", "ok": False}],
                   "reason": "installing mmcv==2.0.1 failed"}
            with mock.patch.object(ls, "setup_musetalk", lambda cfg, target_dir=None: bad):
                with redirect_stdout(out):
                    rc = ls.cli(argparse.Namespace(dir=None, check=False, no_save=True), Config())
            self.assertEqual(rc, 1)
            self.assertIn("FAILED at step 'venv'", out.getvalue())
            # --check path
            out = io.StringIO()
            with mock.patch.object(ls, "check_musetalk", lambda cfg, target_dir=None: {"ok": True, "repo": td,
                                                                                       "python": td + "/py"}):
                with redirect_stdout(out):
                    rc = ls.cli(argparse.Namespace(dir=None, check=True, no_save=True), Config())
            self.assertEqual(rc, 0)
            self.assertIn("[lipsync-setup] ready:", out.getvalue())

    def test_cli_parser_has_lipsync_setup(self):
        from duborchestra.cli import build_parser

        args = build_parser().parse_args(["lipsync-setup", "--check", "--dir", "/tmp/engines", "--no-save"])
        self.assertEqual(args.cmd, "lipsync-setup")
        self.assertTrue(args.check)
        self.assertEqual(args.dir, "/tmp/engines")
        self.assertTrue(args.no_save)


if __name__ == "__main__":
    unittest.main()
