"""Tests for the one-line setup: quickstart.py (fetcher/installer), duborchestra.bootstrap (provision + launch),
prebuilt llama.cpp wheel selection, and the DUBORCHESTRA_WORKDIR default.

Run:  python -m unittest discover -s tests -v   (from the duborchestra/ folder)
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import quickstart  # noqa: E402
from duborchestra import bootstrap, cli, deps, hardware  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.pipeline import STAGES  # noqa: E402


def _info(vendor="none", vram=0.0, cc=None, driver_ok=True, tdev="cpu", build="cpu"):
    return {
        "gpu": {"vendor": vendor, "name": "Test GPU" if vendor != "none" else "", "vram_gb": vram,
                "compute_cap": cc, "driver_ok": driver_ok},
        "torch": {"installed": True, "version": "2.10.0", "cuda": "12.6" if build == "cuda" else None,
                  "hip": None, "xpu": None, "build": build, "device": tdev},
        "llama": {"installed": False, "gpu_offload": False, "backend": "cpu"},
        "ram_gb": 16.0, "cpu_count": 8,
    }


def _zip_bytes(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


# --------------------------------------------------------------------------- quickstart.py
class TestQuickstart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_env_kind(self):
        self.assertEqual(quickstart.env_kind({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}), "kaggle")
        self.assertEqual(quickstart.env_kind({"COLAB_GPU": "1"}), "colab")
        self.assertEqual(quickstart.env_kind({}), "local")

    def test_app_dir_per_machine(self):
        home = self.base / "home"
        self.assertEqual(quickstart.app_dir("local", env={}, home=home), home / "app")
        self.assertEqual(quickstart.app_dir("kaggle", env={}, home=home), Path("/kaggle/working/duborchestra"))
        self.assertEqual(quickstart.app_dir("colab", env={}, home=home), Path("/content/duborchestra"))
        pinned = str(self.base / "checkout")
        self.assertEqual(quickstart.app_dir("local", env={"DUBORCHESTRA_APP": pinned}, home=home), Path(pinned))

    def test_pyproject_hash_ignores_line_endings(self):
        app = self.base / "app"
        app.mkdir()
        (app / "pyproject.toml").write_bytes(b"name='a'\r\nversion='1'\r\n")
        h1 = quickstart.pyproject_hash(app)
        (app / "pyproject.toml").write_bytes(b"name='a'\nversion='1'\n")
        self.assertEqual(h1, quickstart.pyproject_hash(app))
        (app / "pyproject.toml").write_bytes(b"name='a'\nversion='2'\n")
        self.assertNotEqual(h1, quickstart.pyproject_hash(app))

    def test_fetch_source_zip_fallback_when_git_missing(self):
        app = self.base / "app"
        data = _zip_bytes({"duborchestra-main/pyproject.toml": "[project]\nname='duborchestra'\n",
                           "duborchestra-main/duborchestra/__init__.py": "__version__='0.2.0'\n"})
        with mock.patch.object(quickstart, "_download", lambda url, dst: Path(dst).write_bytes(data)):
            how = quickstart.fetch_source(app, log=lambda *_: None, git=None)
        self.assertEqual(how, "zip")
        self.assertTrue((app / "pyproject.toml").exists())
        self.assertTrue((app / "duborchestra" / "__init__.py").exists())

    def test_fetch_source_reuses_zip_copy_without_git(self):
        # a machine without git keeps its source-archive copy instead of re-downloading it on every run
        app = self.base / "app"
        (app / "duborchestra").mkdir(parents=True)
        (app / "duborchestra" / "__init__.py").write_text("__version__='0.2.0'\n", encoding="utf-8")
        (app / "pyproject.toml").write_text("[project]\nname='duborchestra'\n", encoding="utf-8")
        marker = app / "keep.txt"
        marker.write_text("x", encoding="utf-8")

        def boom(url, dst):
            raise AssertionError("must not download again")

        with mock.patch.object(quickstart, "_download", boom):
            how = quickstart.fetch_source(app, log=lambda *_: None, git=None)
        self.assertEqual(how, "zip")
        self.assertTrue(marker.exists())

    def test_fetch_source_git_pull_and_clone(self):
        app = self.base / "app"
        (app / ".git").mkdir(parents=True)
        calls = []

        def runner(cmd, **kw):
            calls.append([str(c) for c in cmd])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(quickstart, "_run", runner):
            self.assertEqual(quickstart.fetch_source(app, log=lambda *_: None, git="git"), "git")
            self.assertIn("pull", calls[-1])
            other = self.base / "fresh"
            self.assertEqual(quickstart.fetch_source(other, log=lambda *_: None, git="git"), "git")
            self.assertEqual(calls[-1][:2], ["git", "clone"])
            self.assertIn(quickstart.REPO, calls[-1])

    def test_fetch_source_reclones_broken_checkout(self):
        app = self.base / "app"
        (app / "junk").mkdir(parents=True)
        (app / "junk" / "x.txt").write_text("x", encoding="utf-8")
        with mock.patch.object(quickstart, "_run", lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="", stderr="")):
            quickstart.fetch_source(app, log=lambda *_: None, git="git")
        self.assertFalse((app / "junk").exists())          # stale folder removed before cloning

    def test_ensure_env_existing_venv_and_cloud(self):
        home = self.base / "home"
        vpy = quickstart.venv_python(home / "venv")
        vpy.parent.mkdir(parents=True)
        vpy.write_text("", encoding="utf-8")
        self.assertEqual(quickstart.ensure_env("local", home, log=lambda *_: None), vpy)
        self.assertEqual(quickstart.ensure_env("kaggle", home, log=lambda *_: None), Path(sys.executable))
        self.assertEqual(quickstart.ensure_env("colab", home, log=lambda *_: None), Path(sys.executable))

    def test_install_skips_when_hash_matches_and_probe_works(self):
        app = self.base / "app"
        home = self.base / "home"
        app.mkdir()
        (app / "pyproject.toml").write_text("[project]\nname='duborchestra'\n", encoding="utf-8")
        quickstart.save_state(home, {"pip_hash": quickstart.pyproject_hash(app)})
        calls = []

        def runner(cmd, **kw):
            calls.append([str(c) for c in cmd])
            return SimpleNamespace(returncode=0, stdout="0.2.0\n", stderr="")

        with mock.patch.object(quickstart, "_run", runner):
            quickstart.install(Path(sys.executable), app, home, log=lambda *_: None)
        self.assertEqual(len(calls), 1)                    # only the import probe, no pip
        self.assertNotIn("install", calls[0])

        quickstart.save_state(home, {"pip_hash": "stale"})
        with mock.patch.object(quickstart, "_run", runner):
            quickstart.install(Path(sys.executable), app, home, log=lambda *_: None)
        self.assertEqual(calls[-1][1:5], ["-m", "pip", "install", "-q"])
        self.assertEqual(calls[-1][-2:], ["-e", str(app)])
        self.assertEqual(quickstart.load_state(home)["pip_hash"], quickstart.pyproject_hash(app))

    def test_install_reports_pip_failure(self):
        app = self.base / "app"
        home = self.base / "home"
        app.mkdir()
        (app / "pyproject.toml").write_text("x", encoding="utf-8")
        with mock.patch.object(quickstart, "_run", lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="boom")):
            with self.assertRaises(RuntimeError) as cm:
                quickstart.install(Path(sys.executable), app, home, log=lambda *_: None)
        self.assertIn("pip install failed", str(cm.exception))

    def test_main_hands_over_to_bootstrap(self):
        logs: list[str] = []
        captured = {}

        def fake_call(cmd, env=None):
            captured["cmd"] = [str(c) for c in cmd]
            captured["env"] = env
            return 3

        env = {"DUBORCHESTRA_HOME": str(self.base / "h")}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(quickstart, "fetch_source", lambda app, log=None, **kw: "git"), \
                mock.patch.object(quickstart, "ensure_env", lambda kind, home, log=None: Path(sys.executable)), \
                mock.patch.object(quickstart, "install", lambda *a, **kw: None), \
                mock.patch.object(quickstart.subprocess, "call", fake_call):
            rc = quickstart.main(["run", "ep.mp4"], log=logs.append)
        self.assertEqual(rc, 3)
        self.assertEqual(captured["cmd"][0], sys.executable)
        self.assertEqual(captured["cmd"][1], "-c")
        self.assertEqual(captured["cmd"][2], quickstart._BOOT)
        self.assertEqual(captured["cmd"][3:], ["run", "ep.mp4"])
        self.assertIn("from duborchestra.bootstrap import main", quickstart._BOOT)
        self.assertIn("sys.path[:]", quickstart._BOOT)          # cwd dropped -> a `duborchestra` folder in cwd cannot shadow
        self.assertEqual(captured["env"]["DUBORCHESTRA_HOME"], str(self.base / "h"))
        self.assertEqual(captured["env"]["PYTHONSAFEPATH"], "1")

    def test_main_rejects_old_python(self):
        logs: list[str] = []
        with mock.patch.object(quickstart.sys, "version_info", (3, 8, 10)):
            rc = quickstart.main([], log=logs.append)
        self.assertEqual(rc, 1)
        self.assertTrue(any("3.10+" in ln for ln in logs))


# --------------------------------------------------------------------------- bootstrap: argv / paths
class TestBootstrapHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolve_argv_matrix(self):
        video = self.base / "ep.mp4"
        video.write_bytes(b"0")
        self.assertEqual(bootstrap.resolve_argv([]), ["ui"])
        self.assertEqual(bootstrap.resolve_argv(["doctor"]), ["doctor"])
        self.assertEqual(bootstrap.resolve_argv(["ui", "--port", "8080"]), ["ui", "--port", "8080"])
        self.assertEqual(bootstrap.resolve_argv(["--version"]), ["--version"])
        self.assertEqual(bootstrap.resolve_argv(["run", "ep.mp4", "--target", "bn"]),
                         ["run", "--input", "ep.mp4", "--target", "bn"])
        self.assertEqual(bootstrap.resolve_argv(["run", "-i", "ep.mp4"]), ["run", "-i", "ep.mp4"])
        self.assertEqual(bootstrap.resolve_argv(["run", "--input", "ep.mp4"]), ["run", "--input", "ep.mp4"])
        self.assertEqual(bootstrap.resolve_argv(["run", "--target", "hi"]), ["run", "--target", "hi"])
        self.assertEqual(bootstrap.resolve_argv([str(video), "--subtitles", "target"]),
                         ["run", "--input", str(video), "--subtitles", "target"])
        self.assertEqual(bootstrap.resolve_argv(["https://youtu.be/abc123"]),
                         ["run", "--input", "https://youtu.be/abc123"])
        self.assertEqual(bootstrap.resolve_argv(["ep.mp4"], cwd=str(self.base)), ["run", "--input", "ep.mp4"])
        self.assertEqual(bootstrap.resolve_argv(["not-a-command"]), ["not-a-command"])

    def test_input_helpers(self):
        self.assertEqual(bootstrap._input_of(["run", "--input", "a.mp4"]), "a.mp4")
        self.assertEqual(bootstrap._input_of(["run", "-i", "b.mp4"]), "b.mp4")
        self.assertIsNone(bootstrap._input_of(["ui"]))
        self.assertEqual(bootstrap._replace_input(["run", "--input", "a.mp4", "--force"], "c.mp4"),
                         ["run", "--input", "c.mp4", "--force"])
        self.assertEqual(bootstrap._replace_input(["run", "-i", "a.mp4"], "c.mp4"), ["run", "-i", "c.mp4"])
        self.assertEqual(bootstrap._opt(["--config=x.yaml", "ui"], ("--config", "-c")), "x.yaml")
        self.assertEqual(bootstrap._opt(["ui", "-c", "y.yaml"], ("--config", "-c")), "y.yaml")

    def test_python_cmd_keeps_cwd_off_sys_path(self):
        from duborchestra import python_cmd
        cmd = python_cmd("run", "-i", "a.mp4")
        self.assertEqual(cmd[0], sys.executable)
        self.assertIn(cmd[1], ("-P", "-I"))
        self.assertEqual(cmd[2:], ["-m", "duborchestra", "run", "-i", "a.mp4"])

    def test_install_shim_uses_a_launcher_script(self):
        home = self.base / "h"
        launcher = home / "bin" / "_duborchestra.py"
        with mock.patch.object(bootstrap, "add_to_path", lambda *a, **kw: False):
            shim = bootstrap.install_shim(home, log=lambda *_: None, platform_name="linux", python_exe="/venv/bin/python")
            self.assertEqual(shim, home / "bin" / "duborchestra")
            txt = shim.read_text(encoding="utf-8")
            self.assertIn(str(launcher), txt)
            self.assertNotIn("-m duborchestra", txt)            # no `-m`: a script keeps cwd off sys.path
            self.assertIn("from duborchestra.bootstrap import main", launcher.read_text(encoding="utf-8"))
            wshim = bootstrap.install_shim(home, log=lambda *_: None, platform_name="win32", python_exe="C:/py/python.exe")
        wtxt = wshim.read_text(encoding="utf-8")
        self.assertIn("_duborchestra.py", wtxt)
        self.assertIn("%*", wtxt)
        self.assertNotIn("-m duborchestra", wtxt)

    def test_merge_path(self):
        sep = ";"
        self.assertEqual(bootstrap.merge_path("C:\\a;C:\\b", "C:\\c", sep=sep, case_insensitive=True), "C:\\a;C:\\b;C:\\c")
        self.assertEqual(bootstrap.merge_path("C:\\a;C:\\b", "c:\\b\\", sep=sep, case_insensitive=True), "C:\\a;C:\\b")
        self.assertEqual(bootstrap.merge_path("", "C:\\c", sep=sep, case_insensitive=True), "C:\\c")
        self.assertEqual(bootstrap.merge_path("/usr/bin", "/home/u/.local/bin", sep=":", case_insensitive=False),
                         "/usr/bin:/home/u/.local/bin")
        self.assertEqual(bootstrap.merge_path("/usr/bin:/opt/x", "/opt/x/", sep=":", case_insensitive=False),
                         "/usr/bin:/opt/x")

    def test_workdirs_and_export_dirs(self):
        home = self.base / "h"
        self.assertEqual(bootstrap.default_workdir("local", home), home / "work")
        self.assertEqual(bootstrap.default_workdir("kaggle", home), Path("/kaggle/temp/work"))
        self.assertEqual(bootstrap.default_workdir("colab", home), Path("/content/work"))
        self.assertEqual(bootstrap.export_dir("kaggle"), Path("/kaggle/working/out"))
        self.assertEqual(bootstrap.export_dir("colab"), Path("/content/out"))
        self.assertIsNone(bootstrap.export_dir("local"))

    def test_export_outputs(self):
        work = self.base / "work"
        (work / "09_render").mkdir(parents=True)
        (work / "09_render" / "final.mp4").write_bytes(b"v")
        (work / "09_render" / "dub.srt").write_text("1\n", encoding="utf-8")
        got = bootstrap.export_outputs(work, self.base / "out")
        self.assertEqual(sorted(p.name for p in got), ["dub.srt", "final.mp4"])
        self.assertTrue((self.base / "out" / "final.mp4").exists())
        self.assertEqual(bootstrap.export_outputs(self.base / "nowhere", self.base / "out2"), [])


# --------------------------------------------------------------------------- bootstrap: ffmpeg / secrets / provision
class TestBootstrapProvision(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ffmpeg_build_url(self):
        self.assertTrue(bootstrap.ffmpeg_build_url("win32", "amd64").endswith("win64-gpl.zip"))
        self.assertTrue(bootstrap.ffmpeg_build_url("linux", "x86_64").endswith("linux64-gpl.tar.xz"))
        self.assertTrue(bootstrap.ffmpeg_build_url("linux", "aarch64").endswith("linuxarm64-gpl.tar.xz"))
        self.assertIsNone(bootstrap.ffmpeg_build_url("darwin", "arm64"))

    def test_ensure_ffmpeg_reuses_tools_dir(self):
        home = self.base / "h"
        tools = bootstrap.ffmpeg_tools_dir(home)
        tools.mkdir(parents=True)
        for n in (bootstrap._exe("ffmpeg"), bootstrap._exe("ffprobe")):
            (tools / n).write_bytes(b"x")
        env = {"PATH": "/usr/bin"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(bootstrap.shutil, "which", lambda *_: None):
            got = bootstrap.ensure_ffmpeg(home, log=lambda *_: None)
            self.assertEqual(got, str(tools))
            self.assertTrue(os.environ["PATH"].startswith(str(tools)))

    def test_ensure_ffmpeg_extracts_download(self):
        home = self.base / "h"
        exe, probe = bootstrap._exe("ffmpeg"), bootstrap._exe("ffprobe")
        data = _zip_bytes({f"ffmpeg-build/bin/{exe}": "bin", f"ffmpeg-build/bin/{probe}": "bin",
                           "ffmpeg-build/README.txt": "hi"})
        logs: list[str] = []
        env = {"PATH": "/usr/bin"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(bootstrap.shutil, "which", lambda *_: None):
            got = bootstrap.ensure_ffmpeg(home, log=logs.append, downloader=lambda url, dst: Path(dst).write_bytes(data),
                                          platform_name="win32")
            path_after = os.environ["PATH"]
        tools = bootstrap.ffmpeg_tools_dir(home)
        self.assertEqual(got, str(tools))
        self.assertTrue((tools / exe).exists() and (tools / probe).exists())
        self.assertFalse((tools / "README.txt").exists())
        self.assertTrue(path_after.startswith(str(tools)))

    def test_ensure_ffmpeg_no_build_for_platform(self):
        logs: list[str] = []
        with mock.patch.object(bootstrap.shutil, "which", lambda *_: None):
            got = bootstrap.ensure_ffmpeg(self.base / "h", log=logs.append, platform_name="darwin")
        self.assertIsNone(got)
        self.assertTrue(any("brew install ffmpeg" in ln for ln in logs))

    def test_load_cloud_secrets(self):
        self.assertEqual(bootstrap.load_cloud_secrets(log=lambda *_: None, env={"HF_TOKEN": "x"}), "env")
        env = {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}
        fake = SimpleNamespace(UserSecretsClient=lambda: SimpleNamespace(get_secret=lambda name: "hf_from_kaggle"))
        with mock.patch.dict(sys.modules, {"kaggle_secrets": fake}):
            self.assertEqual(bootstrap.load_cloud_secrets(log=lambda *_: None, env=env), "kaggle")
        self.assertEqual(env["HF_TOKEN"], "hf_from_kaggle")
        self.assertIsNone(bootstrap.load_cloud_secrets(log=lambda *_: None, env={}))

    def test_provision_covers_ui_and_every_stage(self):
        seen = {}

        def fake_ensure(cfg, stages, log=None, runner=None, info=None):
            seen["stages"] = list(stages)
            return {"installed": ["gradio>=5.0"], "failed": []}

        with mock.patch.object(deps, "ensure", fake_ensure), \
                mock.patch.object(hardware, "resolve", lambda cfg, info=None: {}), \
                mock.patch.object(hardware, "describe", lambda prof: "profile-x"):
            res = bootstrap.provision(Config(), log=lambda *_: None)
        self.assertEqual(seen["stages"], ["ui"] + list(STAGES))
        self.assertEqual(res["profile"], "profile-x")
        self.assertEqual(res["summary"]["installed"], ["gradio>=5.0"])


# --------------------------------------------------------------------------- bootstrap: main flows
class TestBootstrapMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_main(self, argv, env, cli_rc=0, fetch_result=None, venv=True):
        env = dict(env)
        env.setdefault("DUBORCHESTRA_HOME", str(self.base / "h"))
        calls = {"cli": None, "shim": 0, "export": [], "ffmpeg": 0, "workdir": None, "hf_token": None}

        def fake_cli(args):
            calls["cli"] = list(args)
            calls["workdir"] = os.environ.get("DUBORCHESTRA_WORKDIR")
            calls["hf_token"] = os.environ.get("HF_TOKEN")
            return cli_rc

        def fake_export(workdir, dest):
            calls["export"].append((Path(workdir), Path(dest)))
            return [Path(dest) / "final.mp4"]

        logs: list[str] = []
        mods = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(bootstrap, "load_cloud_secrets", lambda log=None: None),
            mock.patch.object(bootstrap, "ensure_ffmpeg", lambda home, log=None: calls.__setitem__("ffmpeg", calls["ffmpeg"] + 1)),
            mock.patch.object(bootstrap, "provision",
                              lambda cfg, log=None: {"summary": {"installed": ["x"], "failed": []}, "profile": "p"}),
            mock.patch.object(bootstrap.cli, "main", fake_cli),
            mock.patch.object(bootstrap, "install_shim",
                              lambda home, log=None: calls.__setitem__("shim", calls["shim"] + 1)),
            mock.patch.object(bootstrap, "export_outputs", fake_export),
            mock.patch.object(bootstrap.sys, "prefix", str(self.base / "venv") if venv else str(self.base / "py")),
            mock.patch.object(bootstrap.sys, "base_prefix", str(self.base / "py")),
        ]
        if fetch_result is not None:
            mods.append(mock.patch.object(bootstrap.fetch, "fetch", lambda *a, **kw: fetch_result))
        for m in mods:
            m.start()
        try:
            rc = bootstrap.main(argv, log=logs.append)
        finally:
            for m in reversed(mods):
                m.stop()
        return rc, calls, logs

    def test_kaggle_no_args_opens_ui_with_cloud_workdir(self):
        rc, calls, logs = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
        self.assertEqual(rc, 0)
        self.assertEqual(calls["cli"], ["ui"])
        self.assertEqual(Path(calls["workdir"]), Path("/kaggle/temp/work"))
        self.assertEqual(calls["shim"], 0)                  # no PATH shim on notebook hosts
        self.assertEqual(calls["ffmpeg"], 1)
        self.assertTrue(any("HF_TOKEN is not set" in ln for ln in logs))

    def test_kaggle_run_exports_outputs(self):
        rc, calls, logs = self._run_main(["run", "clip.mp4"],
                                         {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DUBORCHESTRA_HOME": str(self.base / "h")})
        self.assertEqual(rc, 0)
        self.assertEqual(calls["cli"], ["run", "--input", "clip.mp4"])
        self.assertEqual(len(calls["export"]), 1)
        self.assertEqual(calls["export"][0][1], Path("/kaggle/working/out"))
        self.assertTrue(any("saved" in ln for ln in logs))

    def test_run_with_link_imports_first(self):
        res = {"ok": True, "path": "/kaggle/temp/work/imports/abc/source.mp4"}
        rc, calls, _ = self._run_main(["run", "https://youtu.be/abc"], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, fetch_result=res)
        self.assertEqual(rc, 0)
        self.assertEqual(calls["cli"], ["run", "--input", res["path"]])

    def test_failed_link_import_stops_before_cli(self):
        rc, calls, logs = self._run_main(["https://youtu.be/abc"], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                                         fetch_result={"ok": False, "error": "video unavailable"})
        self.assertEqual(rc, 1)
        self.assertIsNone(calls["cli"])
        self.assertTrue(any("could not import" in ln for ln in logs))

    def test_local_venv_installs_shim_and_keeps_work_in_home(self):
        home = self.base / "h"
        rc, calls, _ = self._run_main([], {"DUBORCHESTRA_HOME": str(home)}, venv=True)
        self.assertEqual(rc, 0)
        self.assertEqual(calls["shim"], 1)
        self.assertEqual(calls["workdir"], str(home / "work"))
        self.assertEqual(calls["export"], [])

    def test_local_without_venv_skips_shim(self):
        rc, calls, _ = self._run_main([], {}, venv=False)
        self.assertEqual(rc, 0)
        self.assertEqual(calls["shim"], 0)

    def test_workdir_env_not_overridden_when_user_set_it(self):
        rc, calls, _ = self._run_main(["doctor"], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DUBORCHESTRA_WORKDIR": "/custom/wd"})
        self.assertEqual(calls["cli"], ["doctor"])
        self.assertEqual(calls["workdir"], "/custom/wd")

    def test_cloud_secret_reaches_the_cli(self):
        env = {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}

        def fake_secrets(log=None):
            os.environ["HF_TOKEN"] = "hf_secret"
            return "kaggle"

        calls = {"cli": None, "token": None}

        def fake_cli(args):
            calls["cli"] = list(args)
            calls["token"] = os.environ.get("HF_TOKEN")
            return 0

        with mock.patch.dict(os.environ, dict(env, DUBORCHESTRA_HOME=str(self.base / "h")), clear=True), \
                mock.patch.object(bootstrap, "load_cloud_secrets", fake_secrets), \
                mock.patch.object(bootstrap, "ensure_ffmpeg", lambda home, log=None: None), \
                mock.patch.object(bootstrap, "provision", lambda cfg, log=None: {"summary": {}, "profile": "p"}), \
                mock.patch.object(bootstrap.cli, "main", fake_cli):
            rc = bootstrap.main(["doctor"], log=lambda *_: None)
        self.assertEqual(rc, 0)
        self.assertEqual(calls["token"], "hf_secret")


# --------------------------------------------------------------------------- prebuilt llama.cpp wheel + cli workdir env
class TestLlamaWheelAndCliEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_llama_wheel_matrix(self):
        nv = _info("nvidia", 8.0, cc="8.6", driver_ok=True)
        linux = deps.llama_wheel(nv, platform_name="linux", py_ver=(3, 11))
        self.assertEqual((linux["flavor"], linux["spec"]), ("cuda", "llama-cpp-python>=0.3"))
        self.assertIn("/whl/cu124", linux["index_url"])
        win = deps.llama_wheel(nv, platform_name="win32", py_ver=(3, 11))
        self.assertEqual((win["flavor"], win["spec"]), ("cuda", "llama-cpp-python==0.3.4"))
        win13 = deps.llama_wheel(nv, platform_name="win32", py_ver=(3, 13))
        self.assertEqual(win13["flavor"], "cpu")
        self.assertIn("/whl/cpu", win13["index_url"])
        mac = deps.llama_wheel(_info("apple", 16.0, tdev="mps", build="mps"), platform_name="darwin", py_ver=(3, 11))
        self.assertEqual((mac["flavor"], mac["index_url"].rsplit("/", 1)[-1]), ("metal", "metal"))
        cpu = deps.llama_wheel(_info(), platform_name="linux", py_ver=(3, 11))
        self.assertEqual((cpu["flavor"], cpu["index_url"].rsplit("/", 1)[-1]), ("cpu", "cpu"))
        amd = deps.llama_wheel(_info("amd", 8.0, driver_ok=True), platform_name="linux", py_ver=(3, 11))
        self.assertEqual(amd["flavor"], "cpu")
        nodrv = deps.llama_wheel(_info("nvidia", 8.0, driver_ok=False), platform_name="linux", py_ver=(3, 11))
        self.assertEqual(nodrv["flavor"], "cpu")
        tiny = deps.llama_wheel(_info("nvidia", 2.0, cc="6.1", driver_ok=True), platform_name="win32",
                                py_ver=(3, 11), min_vram_gb=2.24)
        self.assertEqual(tiny["flavor"], "cpu")
        self.assertEqual(deps.llama_min_vram_gb(Config({})), 1.5 + 4 * 0.185)

    def test_ensure_installs_prebuilt_llama_wheel_first(self):
        info = _info("nvidia", 8.0, cc="8.6", driver_ok=True)
        expected = deps.llama_wheel(info)
        calls: list[list[str]] = []

        def runner(cmd, **kw):
            calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        cfg = Config({"workdir": str(self.base), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        with mock.patch.object(deps, "missing", lambda specs: [("llama_cpp", "llama-cpp-python>=0.3")]), \
                mock.patch.object(deps, "_probe_import", lambda module, **kw: True):
            out = deps.ensure(cfg, ["translate"], log=lambda *_: None, runner=runner, info=info)
        self.assertEqual(out["installed"], ["llama-cpp-python>=0.3"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][4], expected["spec"])
        self.assertIn("--extra-index-url", calls[0])
        self.assertIn(expected["index_url"], calls[0])
        self.assertIn("--prefer-binary", calls[0])
        self.assertNotIn("--index-url", calls[0])          # PyPI stays available for dependencies

    def test_ensure_llama_replaces_a_cuda_wheel_that_does_not_load(self):
        info = _info("nvidia", 8.0, cc="8.6", driver_ok=True)
        calls: list[list[str]] = []

        def runner(cmd, **kw):
            calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        probes = iter([False, True])                      # CUDA wheel installs but fails to import -> CPU wheel
        logs: list[str] = []
        cfg = Config({"workdir": str(self.base), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        with mock.patch.object(deps, "missing", lambda specs: [("llama_cpp", "llama-cpp-python>=0.3")]), \
                mock.patch.object(deps, "_probe_import", lambda module, **kw: next(probes)):
            out = deps.ensure(cfg, ["translate"], log=logs.append, runner=runner, info=info)
        self.assertEqual(out["installed"], ["llama-cpp-python>=0.3"])
        self.assertEqual(len(calls), 3)
        self.assertIn("cu124", " ".join(calls[0]))         # 1) CUDA wheel tried first
        self.assertEqual(calls[1][1:6], ["-m", "pip", "uninstall", "-y", "llama-cpp-python"])
        self.assertIn("/whl/cpu", " ".join(calls[2]))      # 2) replaced by the self-contained CPU wheel
        self.assertTrue(any("reinstalling the CPU wheel" in ln for ln in logs))

    def test_ensure_small_gpu_skips_the_cuda_wheel(self):
        # 2 GB card cannot hold the minimum translator layers -> do not download the 700 MB CUDA wheel
        info = _info("nvidia", 2.0, cc="6.1", driver_ok=True)
        calls: list[list[str]] = []

        def runner(cmd, **kw):
            calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        cfg = Config({"workdir": str(self.base), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        with mock.patch.object(deps, "missing", lambda specs: [("llama_cpp", "llama-cpp-python>=0.3")]), \
                mock.patch.object(deps, "_probe_import", lambda module, **kw: True):
            out = deps.ensure(cfg, ["translate"], log=lambda *_: None, runner=runner, info=info)
        self.assertEqual(out["installed"], ["llama-cpp-python>=0.3"])
        self.assertEqual(len(calls), 1)
        self.assertIn("/whl/cpu", " ".join(calls[0]))
        self.assertNotIn("cu124", " ".join(calls[0]))

    def test_ensure_cpu_wheel_that_does_not_load_is_reinstalled(self):
        info = _info()                                    # no GPU -> CPU wheel straight away
        calls: list[list[str]] = []

        def runner(cmd, **kw):
            calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        probes = iter([False, True])
        cfg = Config({"workdir": str(self.base), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        with mock.patch.object(deps, "missing", lambda specs: [("llama_cpp", "llama-cpp-python>=0.3")]), \
                mock.patch.object(deps, "_probe_import", lambda module, **kw: next(probes)):
            out = deps.ensure(cfg, ["translate"], log=lambda *_: None, runner=runner, info=info)
        self.assertEqual(out["installed"], ["llama-cpp-python>=0.3"])
        self.assertEqual(len(calls), 3)
        self.assertIn("/whl/cpu", " ".join(calls[0]))
        self.assertEqual(calls[1][1:6], ["-m", "pip", "uninstall", "-y", "llama-cpp-python"])
        self.assertIn("/whl/cpu", " ".join(calls[2]))

    def test_is_installed_probes_llama_cpp_load(self):
        # a pip-installed CUDA wheel that cannot be imported must count as missing so ensure() heals it
        seen: list[str] = []

        def probe(module, **kw):
            seen.append(module)
            return probe.answer

        probe.answer = False
        with mock.patch.object(deps.importlib.util, "find_spec", lambda name: object()), \
                mock.patch.object(deps, "_probe_import", probe):
            self.assertFalse(deps.is_installed("llama_cpp"))
            self.assertEqual(deps.missing([("llama_cpp", "llama-cpp-python>=0.3")]),
                             [("llama_cpp", "llama-cpp-python>=0.3")])
            probe.answer = True
            self.assertTrue(deps.is_installed("llama_cpp"))
            self.assertEqual(deps.missing([("llama_cpp", "llama-cpp-python>=0.3")]), [])
            # every other module stays a cheap find_spec check
            self.assertTrue(deps.is_installed("gradio"))
            self.assertEqual(seen, ["llama_cpp", "llama_cpp", "llama_cpp", "llama_cpp"])
        with mock.patch.object(deps.importlib.util, "find_spec", lambda name: None):
            self.assertFalse(deps.is_installed("llama_cpp"))

    def test_ensure_llama_falls_back_to_plain_pip(self):
        info = _info("nvidia", 8.0, cc="8.6", driver_ok=True)
        calls: list[list[str]] = []
        codes = iter([1, 0])

        def runner(cmd, **kw):
            calls.append(list(cmd))
            rc = next(codes)
            return SimpleNamespace(returncode=rc, stdout="", stderr="no wheel" if rc else "ok")

        cfg = Config({"workdir": str(self.base), "deps": {"auto_install": True, "auto_gpu_torch": False}})
        logs: list[str] = []
        with mock.patch.object(deps, "missing", lambda specs: [("llama_cpp", "llama-cpp-python>=0.3")]):
            out = deps.ensure(cfg, ["translate"], log=logs.append, runner=runner, info=info)
        self.assertEqual(out["installed"], ["llama-cpp-python>=0.3"])
        self.assertEqual(len(calls), 2)
        self.assertIn("--extra-index-url", calls[0])
        self.assertEqual(calls[1][4], "llama-cpp-python>=0.3")
        self.assertNotIn("--extra-index-url", calls[1])
        self.assertTrue(any("plain pip install" in ln for ln in logs))

    def test_required_tts_voxcpm_also_gets_edge_draft(self):
        vox = deps.required(["tts"], Config({"tts": {"backend": "voxcpm"}}))
        self.assertIn(("edge_tts", "edge-tts>=7.0"), vox)

    def test_cli_workdir_env_default_and_precedence(self):
        env_wd = str(self.base / "env_wd")
        cfg_dir = self.base / "cfg"
        cfg_dir.mkdir()
        cfg_with = cfg_dir / "with_wd.yaml"
        cfg_with.write_text("workdir: ./custom\n", encoding="utf-8")
        cfg_without = cfg_dir / "no_wd.yaml"
        cfg_without.write_text("target_lang: hi\n", encoding="utf-8")
        old = os.getcwd()
        os.chdir(self.base)                                   # no ./config.yaml here
        try:
            with mock.patch.dict(os.environ, {"DUBORCHESTRA_WORKDIR": env_wd}, clear=False):
                self.assertEqual(cli._load_cfg(SimpleNamespace(config=None, workdir=None)).get("workdir"), env_wd)
                self.assertEqual(cli._load_cfg(SimpleNamespace(config=None, workdir=str(self.base / "cli_wd"))).get("workdir"),
                                 str(self.base / "cli_wd"))
                self.assertEqual(cli._load_cfg(SimpleNamespace(config=str(cfg_with), workdir=None)).get("workdir"),
                                 str(cfg_dir / "custom"))      # config file wins over the env default
                self.assertEqual(cli._load_cfg(SimpleNamespace(config=str(cfg_without), workdir=None)).get("workdir"), env_wd)
        finally:
            os.chdir(old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
