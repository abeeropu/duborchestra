"""Tests for the one-line setup: quickstart.py (fetcher/installer), duborchestra.bootstrap (provision + launch),
prebuilt llama.cpp wheel selection, and the DUBORCHESTRA_WORKDIR default.

Run:  python -m unittest discover -s tests -v   (from the duborchestra/ folder)
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import quickstart  # noqa: E402
from duborchestra import bootstrap, cli, deps, hardware, preflight  # noqa: E402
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
        # if a host ever exposes both, the Kaggle notebook is the real machine
        self.assertEqual(quickstart.env_kind({"KAGGLE_KERNEL_RUN_TYPE": "x", "COLAB_GPU": "1"}), "kaggle")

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

    def test_main_cloud_runs_clean_preflight_before_handover(self):
        logs, calls = [], []

        def fake_call(cmd, env=None):
            calls.append(([str(c) for c in cmd], dict(env or {})))
            return 0

        env = {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DUBORCHESTRA_HOME": str(self.base / "h")}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(quickstart, "fetch_source", lambda app, log=None, **kw: "git"), \
                mock.patch.object(quickstart, "ensure_env", lambda kind, home, log=None: Path(sys.executable)), \
                mock.patch.object(quickstart, "install", lambda *a, **kw: None), \
                mock.patch.object(quickstart.subprocess, "call", fake_call):
            rc = quickstart.main([], log=logs.append)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][2], quickstart._PREFLIGHT)
        self.assertEqual(calls[1][0][2], quickstart._BOOT)
        self.assertEqual(calls[0][1]["PYTHONSAFEPATH"], "1")
        self.assertEqual(calls[0][1]["DUBORCHESTRA_HOME"], str(self.base / "h"))

    def test_main_local_skips_the_cloud_preflight(self):
        calls = []

        def fake_call(cmd, env=None):
            calls.append([str(c) for c in cmd])
            return 0

        with mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(self.base / "h")}, clear=True), \
                mock.patch.object(quickstart, "fetch_source", lambda app, log=None, **kw: "git"), \
                mock.patch.object(quickstart, "ensure_env", lambda kind, home, log=None: Path(sys.executable)), \
                mock.patch.object(quickstart, "install", lambda *a, **kw: None), \
                mock.patch.object(quickstart.subprocess, "call", fake_call):
            quickstart.main([], log=lambda *_: None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][2], quickstart._BOOT)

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

    def test_move_tree_moves_plain_files_and_folders(self):
        src = self.base / "state.json"
        dst = self.base / "moved" / "state.json"
        dst.parent.mkdir()
        src.write_text("hello", encoding="utf-8")
        bootstrap._move_tree(src, dst)                 # a plain file must not hit shutil.copytree
        self.assertEqual(dst.read_text(encoding="utf-8"), "hello")
        self.assertFalse(src.exists())
        folder = self.base / "cache"
        (folder / "sub").mkdir(parents=True)
        (folder / "sub" / "blob.bin").write_bytes(b"x")
        out = self.base / "cache2"
        bootstrap._move_tree(folder, out)
        self.assertEqual((out / "sub" / "blob.bin").read_bytes(), b"x")
        self.assertFalse(folder.exists())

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

    def test_ffmpeg_build_url_win32_from_any_host(self):
        # platform_name="win32" must resolve the Windows build even when the host is Linux/macOS
        # (host uname says "x86_64"/"arm64", the builds table wants "amd64")
        with mock.patch.dict(os.environ, {"PROCESSOR_ARCHITECTURE": "AMD64"}, clear=True):
            self.assertTrue(bootstrap.ffmpeg_build_url("win32").endswith("win64-gpl.zip"))
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("platform.machine", lambda: "x86_64"):
            self.assertTrue(bootstrap.ffmpeg_build_url("win32").endswith("win64-gpl.zip"))
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("platform.machine", lambda: "ARM64"):
            self.assertIsNone(bootstrap.ffmpeg_build_url("win32"))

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
        # platform_name="win32" -> the zip holds ffmpeg.exe/ffprobe.exe; the expected names must follow
        # the REQUESTED platform, not the host OS (this test runs on Linux in CI)
        home = self.base / "h"
        exe, probe = "ffmpeg.exe", "ffprobe.exe"
        data = _zip_bytes({f"ffmpeg-build/bin/{exe}": "bin", f"ffmpeg-build/bin/{probe}": "bin",
                           "ffmpeg-build/README.txt": "hi"})
        logs: list[str] = []
        env = {"PATH": "/usr/bin"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("platform.machine", lambda: "x86_64"), \
                mock.patch.object(bootstrap.shutil, "which", lambda *_: None):
            got = bootstrap.ensure_ffmpeg(home, log=logs.append, downloader=lambda url, dst: Path(dst).write_bytes(data),
                                          platform_name="win32")
            path_after = os.environ["PATH"]
        tools = bootstrap.ffmpeg_tools_dir(home)
        self.assertEqual(got, str(tools))
        self.assertTrue((tools / exe).exists() and (tools / probe).exists())
        self.assertFalse((tools / "README.txt").exists())
        self.assertTrue(path_after.startswith(str(tools)))

    def test_ensure_ffmpeg_extracts_linux_tarball(self):
        # platform_name="linux" -> tar.xz with plain ffmpeg/ffprobe (no .exe), same on any host
        home = self.base / "h"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:xz") as t:
            for name, body in (("ffmpeg-build/bin/ffmpeg", b"bin"), ("ffmpeg-build/bin/ffprobe", b"bin"),
                               ("ffmpeg-build/README.txt", b"hi")):
                info = tarfile.TarInfo(name)
                info.size = len(body)
                t.addfile(info, io.BytesIO(body))
        data = buf.getvalue()
        logs: list[str] = []
        env = {"PATH": "/usr/bin"}
        # fake a Linux host uname on every OS (platform.machine() is cached and env-dependent on Windows)
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(bootstrap.os, "uname", lambda: SimpleNamespace(machine="x86_64"), create=True), \
                mock.patch.object(bootstrap.shutil, "which", lambda *_: None):
            got = bootstrap.ensure_ffmpeg(home, log=logs.append, downloader=lambda url, dst: Path(dst).write_bytes(data),
                                          platform_name="linux")
            path_after = os.environ["PATH"]
        tools = bootstrap.ffmpeg_tools_dir(home)
        self.assertEqual(got, str(tools), logs)
        self.assertTrue((tools / "ffmpeg").exists() and (tools / "ffprobe").exists())
        self.assertFalse((tools / "ffmpeg.exe").exists())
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
class TestCloudCache(unittest.TestCase):
    """Kaggle/Colab: model + wheel caches live on the persistent disk so a new session skips the downloads."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.user_home = self.base / "userhome"
        self.user_home.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _configure(self, kind, env, symlinks=True):
        logs: list[str] = []
        patches = [mock.patch.object(bootstrap, "_home_or_none", lambda: self.user_home),
                   mock.patch.object(bootstrap, "_supports_symlinks", lambda d: symlinks)]
        for m in patches:
            m.start()
        try:
            got = bootstrap.configure_cloud_cache(kind, log=logs.append, env=env)
        finally:
            for m in reversed(patches):
                m.stop()
        return got, env, logs

    def test_cache_is_skipped_where_symlinks_do_not_work(self):
        root = self.base / "cache"
        env = {"DUBORCHESTRA_CLOUD_CACHE": str(root)}
        got, env, logs = self._configure("kaggle", env, symlinks=False)
        self.assertIsNone(got)
        self.assertEqual(env, {"DUBORCHESTRA_CLOUD_CACHE": str(root)})
        self.assertIn("does not support symlinks", "\n".join(logs))

    def test_supports_symlinks_probe_leaves_no_files(self):
        d = self.base / "probe"
        d.mkdir()
        self.assertIsInstance(bootstrap._supports_symlinks(d), bool)
        self.assertEqual(list(d.iterdir()), [])

    def test_local_never_uses_a_cloud_cache(self):
        env = {"PATH": "/usr/bin"}
        got, env, logs = self._configure("local", env)
        self.assertIsNone(got)
        self.assertEqual(env, {"PATH": "/usr/bin"})
        self.assertEqual(logs, [])

    def test_disabled_or_custom_root(self):
        env = {"DUBORCHESTRA_CLOUD_CACHE": "0"}
        self.assertIsNone(bootstrap.cloud_cache_root("kaggle", env))
        env = {"DUBORCHESTRA_CLOUD_CACHE": "off"}
        self.assertIsNone(bootstrap.cloud_cache_root("colab", env))
        root = self.base / "mycache"
        env = {"DUBORCHESTRA_CLOUD_CACHE": str(root)}
        self.assertEqual(bootstrap.cloud_cache_root("kaggle", env), root)

    def test_kaggle_default_root_under_working_dir_and_adopts_legacy_cache(self):
        kw = self.base / "kw"
        kw.mkdir()
        # caches from an earlier run in the SAME session (before the persistent cache existed)
        (self.user_home / ".cache" / "huggingface" / "hub" / "models--x").mkdir(parents=True)
        (self.user_home / ".cache" / "huggingface" / "hub" / "models--x" / "blob").write_bytes(b"w")
        (self.user_home / ".cache" / "torch" / "hub" / "checkpoints").mkdir(parents=True)
        (self.user_home / ".cache" / "torch" / "hub" / "checkpoints" / "d.pt").write_bytes(b"t")
        (self.user_home / ".duborchestra" / "models" / "nemotron3").mkdir(parents=True)
        (self.user_home / ".duborchestra" / "models" / "nemotron3" / "model.onnx").write_bytes(b"n")
        env = {"KAGGLE_KERNEL_RUN_TYPE": "Interactive",
               "DUBORCHESTRA_HOME": str(self.user_home / ".duborchestra")}   # what quickstart passes on Kaggle
        with mock.patch.object(bootstrap, "KAGGLE_WORKING", kw):
            got, env, logs = self._configure("kaggle", env)
        root = kw / "duborchestra_cache"
        self.assertEqual(got, root)
        self.assertEqual(env["HF_HOME"], str(root / "hf"))
        self.assertEqual(env["TORCH_HOME"], str(root / "torch"))
        self.assertEqual(env["DUBORCHESTRA_HOME"], str(root / "home"))
        self.assertEqual(env["PIP_CACHE_DIR"], str(root / "pip"))
        for d in ("hf", "torch", "home", "pip"):
            self.assertTrue((root / d).is_dir())
        self.assertTrue((root / "hf" / "hub" / "models--x" / "blob").exists())
        self.assertTrue((root / "torch" / "hub" / "checkpoints" / "d.pt").exists())
        self.assertTrue((root / "home" / "models" / "nemotron3" / "model.onnx").exists())
        self.assertFalse((self.user_home / ".cache" / "huggingface" / "hub").exists())
        text = "\n".join(logs)
        self.assertIn("cloud cache:", text)
        self.assertIn("Save Version", text)
        self.assertIn("moved existing cache", text)

    def test_kaggle_without_working_dir_is_a_noop(self):
        with mock.patch.object(bootstrap, "KAGGLE_WORKING", self.base / "nope"):
            self.assertIsNone(bootstrap.cloud_cache_root("kaggle", {}))
            env = {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}
            got, env, logs = self._configure("kaggle", env)
        self.assertIsNone(got)
        self.assertEqual(env, {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
        self.assertEqual(logs, [])

    def test_colab_uses_drive_only_when_mounted(self):
        env = {"COLAB_GPU": "1"}
        with mock.patch.object(bootstrap, "COLAB_DRIVE", self.base / "no-drive"):
            got, env, logs = self._configure("colab", env)
        self.assertIsNone(got)
        self.assertIn("mount Google Drive", "\n".join(logs))
        self.assertEqual(env, {"COLAB_GPU": "1"})
        drive = self.base / "MyDrive"
        drive.mkdir()
        with mock.patch.object(bootstrap, "COLAB_DRIVE", drive):
            got, env, logs = self._configure("colab", {"COLAB_GPU": "1"})
        self.assertEqual(got, drive / "duborchestra_cache")
        self.assertEqual(env["HF_HOME"], str(got / "hf"))
        self.assertEqual(env["DUBORCHESTRA_HOME"], str(got / "home"))
        self.assertNotIn("PIP_CACHE_DIR", env)                 # Drive free quota is kept for the models

    def test_user_set_variables_always_win(self):
        root = self.base / "cache"
        env = {"DUBORCHESTRA_CLOUD_CACHE": str(root),
               "HF_HOME": "/my/hf", "TORCH_HOME": "/my/torch",
               "DUBORCHESTRA_HOME": "/my/home", "PIP_CACHE_DIR": "/my/pip"}
        got, env, logs = self._configure("kaggle", env)
        self.assertEqual(got, root)
        self.assertEqual(env["HF_HOME"], "/my/hf")
        self.assertEqual(env["TORCH_HOME"], "/my/torch")
        self.assertEqual(env["DUBORCHESTRA_HOME"], "/my/home")
        self.assertEqual(env["PIP_CACHE_DIR"], "/my/pip")
        self.assertFalse((self.base / "cache" / "home").exists())   # nothing created for the overridden home

    def test_pip_cache_can_be_disabled_separately(self):
        root = self.base / "cache"
        env = {"DUBORCHESTRA_CLOUD_CACHE": str(root), "DUBORCHESTRA_CLOUD_PIP_CACHE": "0"}
        got, env, logs = self._configure("kaggle", env)
        self.assertEqual(got, root)
        self.assertNotIn("PIP_CACHE_DIR", env)
        self.assertFalse((root / "pip").exists())
        self.assertNotIn("pip wheels", "\n".join(logs))

    def test_prune_cache_removes_oldest_files_first(self):
        d = self.base / "pipcache"
        (d / "sub").mkdir(parents=True)
        now = 1_700_000_000.0
        for i, size in enumerate((400, 400, 400)):            # 1200 bytes total
            f = d / "a" if i == 0 else d / "sub" / f"b{i}"
            f.write_bytes(b"x" * size)
            os.utime(f, (now + i, now + i))
        freed = bootstrap.prune_cache(d, 900)
        self.assertEqual(freed, 400)                          # oldest file (a) deleted, 800 left
        self.assertFalse((d / "a").exists())
        self.assertTrue((d / "sub" / "b1").exists() and (d / "sub" / "b2").exists())
        self.assertEqual(bootstrap.prune_cache(d, 10_000), 0)  # under the cap: nothing to do
        self.assertEqual(bootstrap.prune_cache(self.base / "missing", 10), 0)


class TestBootstrapMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_main(self, argv, env, cli_rc=0, fetch_result=None, venv=True, heal_result=(True, ""), fallback=None,
                  healed=(), reexec_rc=None, provision_installed=()):
        env = dict(env)
        env.setdefault("DUBORCHESTRA_HOME", str(self.base / "h"))
        calls = {"cli": None, "shim": 0, "export": [], "ffmpeg": 0, "workdir": None, "hf_token": None,
                 "heal": [], "fallback": [], "reexec": []}

        def fake_cli(args):
            calls["cli"] = list(args)
            calls["workdir"] = os.environ.get("DUBORCHESTRA_WORKDIR")
            calls["hf_token"] = os.environ.get("HF_TOKEN")
            return cli_rc

        def fake_export(workdir, dest):
            calls["export"].append((Path(workdir), Path(dest)))
            return [Path(dest) / "final.mp4"]

        def fake_heal(py, modules, log=None, healed=None):
            calls["heal"].append((str(py), tuple(modules)))
            if healed is not None and heal_result[0]:
                healed.extend(healed_dists)
            return heal_result

        healed_dists = list(healed)

        def fake_call(cmd, env=None):
            calls["reexec"].append(([str(c) for c in cmd], dict(env or {})))
            return reexec_rc if reexec_rc is not None else 0

        def fake_fallback(home, args, log=None):
            calls["fallback"].append((Path(home), list(args)))
            return 7

        logs: list[str] = []
        mods = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(bootstrap, "load_cloud_secrets", lambda log=None: None),
            mock.patch.object(bootstrap, "ensure_ffmpeg", lambda home, log=None: calls.__setitem__("ffmpeg", calls["ffmpeg"] + 1)),
            mock.patch.object(bootstrap, "provision",
                              lambda cfg, log=None: {"summary": {"installed": list(provision_installed), "failed": []},
                                                     "profile": "p"}),
            mock.patch.object(bootstrap.preflight, "heal", fake_heal),
            mock.patch.object(bootstrap.subprocess, "call", fake_call),
            mock.patch.object(bootstrap, "fallback_venv", fake_fallback),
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

    def test_kaggle_cpu_session_gets_gpu_tip(self):
        profile = "device=cpu [no GPU] | asr=cpu/int8 | tts=edge"
        patches = [
            mock.patch.object(bootstrap, "load_cloud_secrets", lambda log=None: None),
            mock.patch.object(bootstrap, "ensure_ffmpeg", lambda home, log=None: None),
            mock.patch.object(bootstrap, "provision", lambda cfg, log=None: {"summary": {}, "profile": profile}),
            mock.patch.object(bootstrap.preflight, "heal", lambda *a, **kw: (True, "")),
            mock.patch.object(bootstrap, "install_shim", lambda home, log=None: None),
            mock.patch.object(bootstrap.cli, "main", lambda args: 0),
        ]
        for m in patches:
            m.start()
        try:
            logs: list[str] = []
            with mock.patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": "Interactive",
                                              "DUBORCHESTRA_HOME": str(self.base / "h")}, clear=True):
                rc = bootstrap.main(["doctor"], log=logs.append)
            self.assertEqual(rc, 0)
            self.assertTrue(any("GPU T4 x2" in ln for ln in logs))
            logs = []
            with mock.patch.dict(os.environ, {"COLAB_GPU": "1", "DUBORCHESTRA_HOME": str(self.base / "h")}, clear=True):
                rc = bootstrap.main(["doctor"], log=logs.append)
            self.assertEqual(rc, 0)
            self.assertTrue(any("Change runtime type" in ln for ln in logs))
            logs = []
            with mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(self.base / "h")}, clear=True):
                rc = bootstrap.main(["doctor"], log=logs.append)
            self.assertEqual(rc, 0)
            self.assertFalse(any("GPU T4 x2" in ln or "Change runtime type" in ln for ln in logs))   # local: no cloud tip
        finally:
            for m in reversed(patches):
                m.stop()

    def test_gpu_banner_only_on_cloud_without_gpu(self):
        from duborchestra.ui import app as ui_app
        self.assertEqual(ui_app.gpu_banner_markdown("local", "device=cpu [no GPU] | tts=edge"), "")
        self.assertEqual(ui_app.gpu_banner_markdown("kaggle", "device=cuda | asr=cuda/float16"), "")
        self.assertEqual(ui_app.gpu_banner_markdown("colab", "device=cuda"), "")
        k = ui_app.gpu_banner_markdown("kaggle", "device=cpu [no GPU] | asr=cpu/int8 | tts=edge")
        self.assertIn("Session options", k)
        self.assertIn("GPU T4 x2", k)
        c = ui_app.gpu_banner_markdown("colab", "device=cpu [no GPU]")
        self.assertIn("Change runtime type", c)
        self.assertIn("T4 GPU", c)

    def test_allowed_paths_include_job_workdir(self):
        from duborchestra.ui import app as ui_app
        root = Path(ui_app.__file__).resolve().parents[2]
        kaggle = str(Path("/kaggle/temp/work").resolve())
        # relative default workdir resolves against the project root (same as job_stream)
        self.assertEqual(ui_app.allowed_paths({"workdir": "work"}), [str((root / "work").resolve())])
        # Kaggle: absolute workdir outside cwd and /tmp
        self.assertEqual(ui_app.allowed_paths({"workdir": "/kaggle/temp/work"}), [kaggle])
        # extra folders from ui.allowed_paths (list or comma-separated string), deduped
        extra = ui_app.allowed_paths({"workdir": "/kaggle/temp/work",
                                      "ui.allowed_paths": ["/kaggle/temp/work", "/data/shared", ""]})
        self.assertEqual(extra, [kaggle, str(Path("/data/shared").resolve())])
        self.assertEqual(ui_app.allowed_paths({"workdir": "/w", "ui.allowed_paths": "/a, /b"}),
                         [str(Path(p).resolve()) for p in ("/w", "/a", "/b")])

    def test_launch_kwargs_carry_allowed_paths_on_gradio_5_and_6(self):
        from duborchestra.ui import app as ui_app
        kaggle = str(Path("/kaggle/temp/work").resolve())
        cfg = {"workdir": "/kaggle/temp/work", "ui.port": 7999}
        blocks_kw, launch_kw = ui_app.launch_kwargs(cfg, 5, theme="T")
        self.assertEqual(launch_kw["allowed_paths"], [kaggle])
        self.assertEqual(launch_kw["server_port"], 7999)
        self.assertFalse(launch_kw["show_api"])
        self.assertEqual(blocks_kw["theme"], "T")
        blocks_kw, launch_kw = ui_app.launch_kwargs(cfg, 6, theme="T")
        self.assertEqual(launch_kw["allowed_paths"], [kaggle])
        self.assertNotIn("show_api", launch_kw)
        self.assertEqual(launch_kw["theme"], "T")
        self.assertNotIn("theme", blocks_kw)

    def test_serve_and_share_fallback_forward_allowed_paths(self):
        from duborchestra.ui import app as ui_app
        seen = []
        kaggle = [str(Path("/kaggle/temp/work").resolve())]

        class FakeDemo:
            def launch(self, **kw):
                seen.append(kw)

            def close(self):
                pass

        cfg = {"workdir": "/kaggle/temp/work", "ui.port": 7860}
        _, launch_kw = ui_app.launch_kwargs(cfg, 5, theme=None)
        with mock.patch.object(ui_app, "exposure", return_value=("local", "browser", 7860)):
            ui_app._serve(FakeDemo(), cfg, launch_kw)
        self.assertEqual(seen[-1]["allowed_paths"], kaggle)
        # non-blocking launch + share fallback keep allowed_paths too
        with mock.patch.object(ui_app, "exposure", return_value=("kaggle", "tunnel", 7860)), \
                mock.patch.object(ui_app, "_start_tunnel", return_value=None), \
                mock.patch.object(ui_app, "_keep_alive"):
            ui_app._serve(FakeDemo(), cfg, launch_kw)
        self.assertTrue(seen[-1]["share"])
        self.assertEqual(seen[-1]["allowed_paths"], kaggle)
        self.assertTrue(all(kw.get("allowed_paths") == kaggle for kw in seen))

    def test_tunnel_watch_reopens_a_dead_tunnel_and_gives_up_after_three_tries(self):
        from duborchestra.ui import app as ui_app

        class Proc:
            def __init__(self, rc):
                self.returncode = rc
                self.alive = rc is None

            def poll(self):
                return None if self.alive else self.returncode

        state = {"proc": Proc(1), "url": None}
        started = []

        def fake_start(port, workdir, state=None):
            started.append(port)
            state["proc"] = Proc(None)   # the fresh tunnel starts alive
            state["url"] = f"https://t{len(started)}.trycloudflare.com"
            return state["url"]

        watch = ui_app._tunnel_watch(7860, "work", state, max_restarts=3)
        with mock.patch.object(ui_app, "_start_tunnel", side_effect=fake_start), \
                mock.patch("builtins.print") as p:
            watch()                      # dead -> restart 1
            watch()                      # alive -> nothing
            self.assertEqual(len(started), 1)
            state["proc"] = Proc(2)
            watch()                      # restart 2
            state["proc"] = Proc(3)
            watch()                      # restart 3
            state["proc"] = Proc(4)
            watch()                      # budget used up -> gives up
            state["proc"] = Proc(4)
            watch()                      # stays quiet afterwards
        self.assertEqual(started, [7860, 7860, 7860])
        msgs = " ".join(str(c.args[0]) for c in p.call_args_list if c.args)
        self.assertIn("opening a new public link (1/3)", msgs)
        self.assertIn("opening a new public link (3/3)", msgs)
        self.assertEqual(msgs.count("stopped for good"), 1)
        # a restart that cannot open a new link says so instead of looping silently
        state2 = {"proc": Proc(1)}
        with mock.patch.object(ui_app, "_start_tunnel",
                               side_effect=lambda port, workdir, state=None: state.update(proc=None) or None), \
                mock.patch("builtins.print") as p2:
            ui_app._tunnel_watch(7860, "work", state2, max_restarts=3)()
        msgs2 = " ".join(str(c.args[0]) for c in p2.call_args_list if c.args)
        self.assertIn("could not reopen the tunnel", msgs2)

    def test_keep_alive_calls_the_watch_hook(self):
        from duborchestra.ui import app as ui_app
        calls = []

        def watch():
            calls.append(1)
            raise KeyboardInterrupt

        with mock.patch.object(ui_app.time, "sleep", lambda s: None):
            ui_app._keep_alive("", watch=watch)
        self.assertEqual(len(calls), 1)

    def test_new_job_dir_never_reuses_an_existing_folder(self):
        # Two jobs submitted in the same second used to share job_YYYYmmdd_HHMMSS (mkdir exist_ok) and
        # overwrite each other's job_config.yaml / cached stages.
        from duborchestra.ui import app as ui_app
        base = Path(self.base) / "jobs"
        base.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(ui_app.time, "strftime", lambda fmt: "20261229_010203"):
            a = ui_app._new_job_dir(base)
            b = ui_app._new_job_dir(base)
            c = ui_app._new_job_dir(base)
        self.assertEqual(a.name, "job_20261229_010203")
        self.assertEqual(b.name, "job_20261229_010203_2")
        self.assertEqual(c.name, "job_20261229_010203_3")
        self.assertTrue(a.is_dir() and b.is_dir() and c.is_dir())

    def test_downloads_root_per_host_and_env_override(self):
        from duborchestra.ui import app as ui_app
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DUBORCHESTRA_DOWNLOADS_DIR", None)
            self.assertEqual(ui_app.downloads_root("kaggle"), Path("/kaggle/working/Downloads"))
            self.assertEqual(ui_app.downloads_root("colab"), Path("/content/Downloads"))
            with mock.patch("pathlib.Path.home", return_value=Path(self.base)):
                self.assertEqual(ui_app.downloads_root("local"), Path(self.base) / "Downloads")
                self.assertEqual(ui_app.downloads_root("remote"), Path(self.base) / "Downloads")
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(self.base / "DL")}):
            self.assertEqual(ui_app.downloads_root("kaggle"), self.base / "DL")
            self.assertEqual(ui_app.downloads_root("local"), self.base / "DL")

    def test_save_to_downloads_copies_results(self):
        from duborchestra.ui import app as ui_app
        job = self.base / "work" / "job_20261228_133812"
        render = job / "09_render"
        render.mkdir(parents=True)
        (render / "final.mp4").write_bytes(b"video")
        (render / "dub.srt").write_text("1\n", encoding="utf-8")
        (render / "timing_report.json").write_text("{}", encoding="utf-8")
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(self.base / "Downloads")}):
            dest = ui_app.save_to_downloads(job)
        self.assertEqual(dest, self.base / "Downloads" / "DubOrchestra" / "job_20261228_133812")
        self.assertEqual((dest / "final.mp4").read_bytes(), b"video")
        self.assertTrue((dest / "dub.srt").is_file())
        self.assertTrue((dest / "timing_report.json").is_file())
        # only existing files are copied; a broken destination never raises
        (render / "dub.srt").unlink()
        (render / "timing_report.json").unlink()
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(self.base / "DL2")}):
            dest2 = ui_app.save_to_downloads(job)
        self.assertTrue((dest2 / "final.mp4").is_file())
        self.assertFalse((dest2 / "dub.srt").exists())
        blocker = self.base / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(blocker)}):
            self.assertIsNone(ui_app.save_to_downloads(job))

    def test_auto_download_js_targets_video_and_srt(self):
        from duborchestra.ui import app as ui_app
        js = ui_app.AUTO_DOWNLOAD_JS
        for piece in ("final.mp4", "dub.srt", "/gradio_api/file=", "download", "setTimeout"):
            self.assertIn(piece, js)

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
                mock.patch.object(bootstrap.preflight, "heal", lambda *a, **kw: (True, "")), \
                mock.patch.object(bootstrap.cli, "main", fake_cli):
            rc = bootstrap.main(["doctor"], log=lambda *_: None)
        self.assertEqual(rc, 0)
        self.assertEqual(calls["token"], "hf_secret")

    def test_preflight_checks_gradio_for_ui_only(self):
        rc, calls, _ = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
        self.assertEqual(rc, 0)
        self.assertEqual(calls["heal"], [(sys.executable, ("numpy", "numpy.ma", "pandas", "gradio"))])
        rc, calls, _ = self._run_main(["doctor"], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
        self.assertEqual(calls["heal"], [(sys.executable, ("numpy", "numpy.ma"))])

    def test_fetch_only_skips_provision_and_heal(self):
        # a link import must never pip-install pipeline packages / repair numpy in the env it runs in
        rc, calls, logs = self._run_main(["fetch", "https://youtu.be/abc"], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
        self.assertEqual(rc, 0)
        self.assertEqual(calls["cli"], ["fetch", "https://youtu.be/abc"])
        self.assertEqual(calls["heal"], [])
        self.assertEqual(calls["reexec"], [])
        self.assertTrue(any("downloader only" in ln for ln in logs))

    def test_installing_packages_restarts_in_a_fresh_interpreter(self):
        # the parent already imported the pre-upgrade numpy; pip may replace it on disk -> never run the app here
        rc, calls, logs = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                                         provision_installed=["pyannote.audio>=4.0", "llama-cpp-python>=0.3"], reexec_rc=5)
        self.assertEqual(rc, 5)
        self.assertIsNone(calls["cli"])
        self.assertEqual(calls["heal"], [])                   # no heal/launch in the stale-import process
        self.assertEqual(len(calls["reexec"]), 1)
        cmd, env = calls["reexec"][0]
        self.assertEqual(cmd[:3], [sys.executable, "-c", bootstrap._BOOT_CHILD])
        self.assertEqual(cmd[3:], [])
        self.assertEqual(env["DUBORCHESTRA_PROVISION_ROUND"], "1")
        self.assertEqual(env["PYTHONSAFEPATH"], "1")
        self.assertTrue(any("fresh interpreter" in ln and "installed" in ln for ln in logs))

    def test_provision_restart_is_capped(self):
        rc, calls, _ = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive",
                                           "DUBORCHESTRA_PROVISION_ROUND": "2"},
                                      provision_installed=["x"])
        self.assertEqual(calls["reexec"], [])
        self.assertEqual(calls["cli"], ["ui"])

    def test_second_pass_after_restart_runs_the_app(self):
        # fresh process: provision finds nothing to install -> heal -> launch
        rc, calls, _ = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive",
                                           "DUBORCHESTRA_PROVISION_ROUND": "1"})
        self.assertEqual(rc, 0)
        self.assertEqual(calls["reexec"], [])
        self.assertEqual(calls["cli"], ["ui"])
        self.assertEqual(len(calls["heal"]), 1)

    def test_heal_repair_restarts_in_a_fresh_interpreter(self):
        rc, calls, logs = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                                         healed=["numpy"], reexec_rc=3)
        self.assertEqual(rc, 3)
        self.assertIsNone(calls["cli"])                       # the stale-import process must not run the app
        self.assertEqual(len(calls["reexec"]), 1)
        cmd, env = calls["reexec"][0]
        self.assertEqual(cmd[:3], [sys.executable, "-c", bootstrap._BOOT_CHILD])
        self.assertEqual(cmd[3:], [])
        self.assertEqual(env["DUBORCHESTRA_HEAL_ROUND"], "1")
        self.assertEqual(env["PYTHONSAFEPATH"], "1")
        self.assertTrue(any("fresh interpreter" in ln for ln in logs))

    def test_heal_repair_reexec_is_capped(self):
        rc, calls, _ = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DUBORCHESTRA_HEAL_ROUND": "3"},
                                      healed=["numpy"])
        self.assertEqual(calls["reexec"], [])
        self.assertEqual(calls["cli"], ["ui"])

    def test_cloud_heal_failure_falls_back_to_private_venv(self):
        rc, calls, logs = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                                         heal_result=(False, "AttributeError: 'numpy.ufunc' object has no attribute '__qualname__'"))
        self.assertEqual(rc, 7)
        self.assertIsNone(calls["cli"])
        self.assertEqual(len(calls["fallback"]), 1)
        self.assertEqual(calls["fallback"][0][1], [])
        self.assertTrue(any("broken in this Python environment" in ln for ln in logs))
        self.assertTrue(any("private environment" in ln for ln in logs))

    def test_cloud_inside_fallback_venv_does_not_recurse(self):
        rc, calls, _ = self._run_main([], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DUBORCHESTRA_IN_VENV": "1"},
                                      heal_result=(False, "boom"))
        self.assertEqual(calls["fallback"], [])
        self.assertEqual(rc, 0)                               # CLI still gets its chance (e.g. `doctor`)

    def test_saved_hf_token_file_is_loaded(self):
        home = self.base / "h"
        home.mkdir(parents=True, exist_ok=True)
        tok = "hf_" + "d" * 30
        (home / "hf_token").write_text(tok + "\n", encoding="utf-8")
        rc, calls, logs = self._run_main(["doctor"], {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "DUBORCHESTRA_HOME": str(home)})
        self.assertEqual(rc, 0)
        self.assertEqual(calls["hf_token"], tok)
        self.assertTrue(any("HF token loaded from" in ln for ln in logs))
        self.assertFalse(any("HF_TOKEN is not set" in ln for ln in logs))

    def test_local_heal_failure_warns_but_runs_the_cli(self):
        rc, calls, logs = self._run_main([], {"DUBORCHESTRA_HOME": str(self.base / "h")}, heal_result=(False, "boom"))
        self.assertEqual(rc, 0)
        self.assertEqual(calls["fallback"], [])
        self.assertEqual(calls["cli"], ["ui"])
        self.assertTrue(any("WARNING" in ln for ln in logs))


# --------------------------------------------------------------------------- cli: deps install -> fresh interpreter
class TestCliDepsRestart(unittest.TestCase):
    def _run(self, installed, env):
        from duborchestra import cli
        logs: list[str] = []
        seen = {}
        ex = mock.MagicMock(side_effect=lambda *a: seen.__setitem__("flag_at_exec", os.environ.get("DUBORCHESTRA_DEPS_REEXEC")))
        with mock.patch.dict(os.environ, dict(env), clear=True), \
                mock.patch.object(cli.update, "auto_update", lambda cfg: {"status": "up_to_date"}), \
                mock.patch.object(cli.deps, "ensure", lambda cfg, stages, log=None: {"installed": list(installed), "failed": []}), \
                mock.patch.object(cli.os, "execv", ex):
            out = cli._before_job(Config({}), ["run", "clip.mp4"], ["extract"], log=logs.append)
            flag = seen.get("flag_at_exec")
        return out, logs, ex, flag

    def test_installed_deps_restart_in_a_fresh_interpreter(self):
        from duborchestra import python_cmd
        out, logs, ex, flag = self._run(["voxcpm", "soundfile"], {})
        self.assertEqual(out["installed"], ["voxcpm", "soundfile"])
        ex.assert_called_once_with(sys.executable, python_cmd("run", "clip.mp4"))
        self.assertEqual(flag, "1")                          # the re-exec'd child sees the loop guard
        self.assertTrue(any("fresh interpreter" in ln for ln in logs))

    def test_deps_restart_happens_once_and_flag_is_cleared(self):
        out, logs, ex, flag = self._run(["voxcpm"], {"DUBORCHESTRA_DEPS_REEXEC": "1"})
        ex.assert_not_called()
        self.assertIsNone(flag)                              # cleared for child jobs once nothing was installed
        out, logs, ex, flag = self._run([], {"DUBORCHESTRA_DEPS_REEXEC": "1"})
        ex.assert_not_called()
        self.assertIsNone(flag)

    def test_update_reexec_flag_is_cleared_for_child_jobs(self):
        from duborchestra import cli
        ex = mock.MagicMock()
        with mock.patch.dict(os.environ, {"DUBORCHESTRA_REEXEC": "1"}, clear=True), \
                mock.patch.object(cli.update, "auto_update",
                                  lambda cfg: {"status": "updated", "applied": True, "message": "updated"}), \
                mock.patch.object(cli.deps, "ensure", lambda cfg, stages, log=None: {"installed": [], "failed": []}), \
                mock.patch.object(cli.os, "execv", ex):
            cli._before_job(Config({}), ["run", "clip.mp4"], ["extract"], log=lambda *_: None)
            self.assertNotIn("DUBORCHESTRA_REEXEC", os.environ)      # a UI server's jobs may re-exec on later updates
        ex.assert_not_called()


# --------------------------------------------------------------------------- preflight / self-heal helpers
_NUMPY_TB = '''Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/usr/local/lib/python3.13/dist-packages/gradio/__init__.py", line 3, in <module>
    import gradio._simple_templates
  File "/usr/local/lib/python3.13/dist-packages/gradio/caching.py", line 18, in <module>
    import pandas as pd
  File "/usr/local/lib/python3.13/dist-packages/pandas/core/construction.py", line 20, in <module>
    from numpy import ma
  File "/usr/local/lib/python3.13/dist-packages/numpy/ma/core.py", line 1259, in <module>
    exp = _MaskedUnaryOperation(umath.exp)
  File "/usr/local/lib/python3.13/dist-packages/numpy/ma/core.py", line 957, in __init__
    self.__qualname__ = ufunc.__qualname__
AttributeError: 'numpy.ufunc' object has no attribute '__qualname__'
'''


class TestBootstrapHeal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_candidate_packages_prefers_deepest_frame(self):
        self.assertEqual(preflight.candidate_packages(_NUMPY_TB)[0], "numpy")
        self.assertEqual(preflight.candidate_packages(_NUMPY_TB)[:3], ["numpy", "pandas", "gradio"])

    def test_candidate_packages_missing_module_first(self):
        tb = ('  File "/x/site-packages/gradio/__init__.py", line 3, in <module>\n'
              '  File "/x/site-packages/gradio/blocks.py", line 10, in <module>\n'
              "ModuleNotFoundError: No module named 'pydantic_core'\n")
        self.assertEqual(preflight.candidate_packages(tb)[0], "pydantic_core")

    def test_candidate_packages_namespace_frame_is_dotted(self):
        site = self.base / "site-packages"
        (site / "google" / "protobuf" / "internal").mkdir(parents=True)
        (site / "google" / "protobuf" / "__init__.py").write_text("", encoding="utf-8")
        (site / "google" / "protobuf" / "internal" / "decoder.py").write_text("", encoding="utf-8")
        tb = (f'  File "{site / "google" / "protobuf" / "internal" / "decoder.py"}", line 12, in <module>\n'
              "ImportError: cannot import name 'x'\n")
        self.assertEqual(preflight.candidate_packages(tb), ["google.protobuf"])     # never the shared 'google' root
        # a regular package keeps its plain top-level name
        (site / "numpy" / "ma").mkdir(parents=True)
        (site / "numpy" / "__init__.py").write_text("", encoding="utf-8")
        (site / "numpy" / "ma" / "core.py").write_text("", encoding="utf-8")
        tb2 = f'  File "{site / "numpy" / "ma" / "core.py"}", line 1, in <module>\nAttributeError: x\n'
        self.assertEqual(preflight.candidate_packages(tb2), ["numpy"])

    def test_dist_for_resolves_a_real_installed_distribution(self):
        self.assertEqual(preflight.dist_for(sys.executable, "numpy"), "numpy")
        self.assertIsNone(preflight.dist_for(sys.executable, "no_such_module_duborchestra_xyz"))

    def test_remove_package_files_keeps_shared_namespace_folder(self):
        site = self.base / "site-packages"
        for rel in ("google/protobuf/__init__.py", "google/protobuf/descriptor.py",
                    "google/protobuf/internal/__init__.py", "google/auth/__init__.py", "google/auth/creds.py"):
            p = site / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x", encoding="utf-8")
        (site / "protobuf-5.29.0.dist-info").mkdir()
        (site / "protobuf-5.29.0.dist-info" / "METADATA").write_text("Name: protobuf", encoding="utf-8")
        removed = preflight.remove_package_files(
            None, "protobuf", "google.protobuf", site_dirs_override=[site],
            files=["google/protobuf/__init__.py", "google/protobuf/descriptor.py",
                   "google/protobuf/internal/__init__.py", "protobuf-5.29.0.dist-info/METADATA"])
        self.assertFalse((site / "google" / "protobuf").exists())
        self.assertFalse((site / "protobuf-5.29.0.dist-info").exists())
        self.assertTrue((site / "google" / "auth" / "creds.py").exists())      # unrelated google package untouched
        self.assertTrue(any("protobuf" in p for p in removed))

    def test_probe_imports_real_interpreter(self):
        ok, err = preflight.probe(sys.executable, ("json", "sys"))
        self.assertTrue(ok)
        self.assertEqual(err, "")
        ok, err = preflight.probe(sys.executable, ("no_such_module_duborchestra_xyz",))
        self.assertFalse(ok)
        self.assertIn("No module named 'no_such_module_duborchestra_xyz'", err)

    def test_preflight_modules(self):
        self.assertEqual(preflight.modules_for([]), ("numpy", "numpy.ma", "pandas", "gradio"))
        self.assertEqual(preflight.modules_for(["ui", "--port", "8080"]), ("numpy", "numpy.ma", "pandas", "gradio"))
        self.assertEqual(preflight.modules_for(["run", "--input", "a.mp4"]), ("numpy", "numpy.ma"))
        self.assertEqual(preflight.modules_for(["doctor"]), ("numpy", "numpy.ma"))

    def test_heal_imports_reinstalls_the_culprit_cleanly(self):
        results = [(False, _NUMPY_TB), (True, "")]
        removed, installed, logs = [], [], []
        healed: list[str] = []
        with mock.patch.object(preflight, "dist_for", lambda py, top: "numpy" if top == "numpy" else None), \
                mock.patch.object(preflight, "remove_package_files",
                                  lambda py, dist, top=None: removed.append((dist, top)) or []):
            ok, err = preflight.heal(sys.executable, ("numpy", "pandas", "gradio"), log=logs.append,
                                     probe_fn=lambda py, mods: results.pop(0), installer=installed.append, healed=healed)
        self.assertTrue(ok)
        self.assertEqual(err, "")
        self.assertEqual(removed, [("numpy", "numpy")])
        self.assertEqual(installed, ["numpy"])
        self.assertEqual(healed, ["numpy"])
        self.assertTrue(any("cleanly reinstalling numpy" in ln for ln in logs))
        self.assertTrue(any("fixed by reinstalling numpy" in ln for ln in logs))

    def test_heal_imports_moves_to_the_next_candidate(self):
        tb_pandas = _NUMPY_TB.replace("numpy/ma/core.py", "pandas/core/frame.py")
        results = [(False, _NUMPY_TB), (False, tb_pandas), (True, "")]
        installed = []
        with mock.patch.object(preflight, "dist_for", lambda py, top: {"numpy": "numpy", "pandas": "pandas"}.get(top)), \
                mock.patch.object(preflight, "remove_package_files", lambda *a, **kw: []):
            ok, _ = preflight.heal(sys.executable, ("numpy", "pandas"), log=lambda *_: None,
                                   probe_fn=lambda py, mods: results.pop(0), installer=installed.append)
        self.assertTrue(ok)
        self.assertEqual(installed, ["numpy", "pandas"])

    def test_heal_imports_gives_up_after_trying_each_candidate_once(self):
        tb = ('  File "/x/site-packages/numpy/ma/core.py", line 957, in __init__\n'
              "AttributeError: 'numpy.ufunc' object has no attribute '__qualname__'\n")
        installed = []
        with mock.patch.object(preflight, "dist_for", lambda py, top: "numpy"), \
                mock.patch.object(preflight, "remove_package_files", lambda *a, **kw: []):
            ok, err = preflight.heal(sys.executable, ("numpy",), log=lambda *_: None,
                                     probe_fn=lambda py, mods: (False, tb), installer=installed.append)
        self.assertFalse(ok)
        self.assertEqual(installed, ["numpy"])                # not reinstalled over and over
        self.assertIn("__qualname__", err)

    def test_remove_package_files_deletes_dirs_and_dist_info(self):
        site = self.base / "site-packages"
        (site / "numpy" / "ma").mkdir(parents=True)
        (site / "numpy" / "ma" / "core.py").write_text("x", encoding="utf-8")
        (site / "numpy.libs").mkdir()
        (site / "numpy.libs" / "libopenblas.so").write_text("x", encoding="utf-8")
        (site / "numpy-2.5.5.dist-info").mkdir()
        (site / "numpy-2.5.5.dist-info" / "METADATA").write_text("Name: numpy", encoding="utf-8")
        (site / "other").mkdir()
        (site / "other" / "keep.py").write_text("keep", encoding="utf-8")
        removed = preflight.remove_package_files(None, "numpy", "numpy", site_dirs_override=[site],
                                                  files=["numpy/ma/core.py", "numpy.libs/libopenblas.so",
                                                         "numpy-2.5.5.dist-info/METADATA", "../../../bin/f2py"])
        self.assertFalse((site / "numpy").exists())
        self.assertFalse((site / "numpy.libs").exists())
        self.assertFalse((site / "numpy-2.5.5.dist-info").exists())
        self.assertTrue((site / "other" / "keep.py").exists())
        self.assertTrue(any("numpy" in p for p in removed))

    def test_fallback_venv_reuses_existing_venv_and_reexecs_with_env(self):
        home = self.base / "h"
        vpy = bootstrap._venv_python(home / "venv")
        vpy.parent.mkdir(parents=True)
        vpy.write_text("", encoding="utf-8")
        seen = {}

        def fake_run(cmd, **kw):
            seen["run"] = [str(c) for c in cmd]
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_call(cmd, env=None):
            seen["call"] = [str(c) for c in cmd]
            seen["env"] = dict(env or {})
            return 5

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True), \
                mock.patch.object(bootstrap.subprocess, "run", fake_run), \
                mock.patch.object(bootstrap.subprocess, "call", fake_call):
            rc = bootstrap.fallback_venv(home, ["run", "ep.mp4"], log=lambda *_: None)
        self.assertEqual(rc, 5)
        self.assertEqual(seen["run"][:4], [str(vpy), "-m", "pip", "install"])
        self.assertIn("-e", seen["run"])
        self.assertEqual(seen["call"][:3], [str(vpy), "-c", bootstrap._BOOT_CHILD])
        self.assertEqual(seen["call"][3:], ["run", "ep.mp4"])
        self.assertEqual(seen["env"]["DUBORCHESTRA_IN_VENV"], "1")
        self.assertEqual(seen["env"]["DUBORCHESTRA_HOME"], str(home))
        self.assertEqual(seen["env"]["HF_TOKEN"], "hf_x")

    def test_fallback_venv_reports_venv_creation_failure(self):
        home = self.base / "h"
        with mock.patch.object(bootstrap.subprocess, "run",
                               lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="ensurepip missing")):
            rc = bootstrap.fallback_venv(home, [], log=lambda *_: None)
        self.assertEqual(rc, 1)

    def test_bootstrap_env_kind_kaggle_wins_and_hostenv_agrees(self):
        from duborchestra.ui import hostenv
        both = {"KAGGLE_KERNEL_RUN_TYPE": "Interactive", "COLAB_GPU": "1"}
        self.assertEqual(bootstrap.env_kind(both), "kaggle")
        self.assertEqual(hostenv.detect_env(both, "linux"), "kaggle")
        self.assertEqual(bootstrap.env_kind({"COLAB_GPU": "1"}), "colab")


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
                mock.patch.object(deps, "_probe_import", lambda module, **kw: next(probes)), \
                mock.patch.object(deps, "_probe_error", lambda module, **kw: "libcudart.so.12: cannot open shared object file"):
            out = deps.ensure(cfg, ["translate"], log=logs.append, runner=runner, info=info)
        self.assertEqual(out["installed"], ["llama-cpp-python>=0.3"])
        self.assertEqual(len(calls), 3)
        self.assertIn("cu124", " ".join(calls[0]))         # 1) CUDA wheel tried first
        self.assertEqual(calls[1][1:6], ["-m", "pip", "uninstall", "-y", "llama-cpp-python"])
        self.assertIn("/whl/cpu", " ".join(calls[2]))      # 2) replaced by the self-contained CPU wheel
        self.assertTrue(any("reinstalling the CPU wheel" in ln for ln in logs))
        self.assertTrue(any("libcudart.so.12" in ln for ln in logs))   # the real import error is logged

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
                mock.patch.object(deps, "_probe_import", lambda module, **kw: next(probes)), \
                mock.patch.object(deps, "_probe_error", lambda module, **kw: "ImportError: broken"):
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

    def test_spec_satisfied_checks_minimum_version(self):
        self.assertEqual(deps._parse_spec("gradio>=5.0"), ("gradio", ">=", "5.0"))
        self.assertEqual(deps._parse_spec("voxcpm"), ("voxcpm", None, None))
        self.assertTrue(deps._version_ok("6.34.0", ">=", "5.0"))
        self.assertFalse(deps._version_ok("4.44.1", ">=", "5.0"))
        self.assertTrue(deps._version_ok("0.3.4", "==", "0.3.4"))
        self.assertTrue(deps._version_ok("2.5.5", ">=", "2.0"))
        with mock.patch.object(deps.importlib.metadata, "packages_distributions",
                               lambda: {"pyannote": ["pyannote-core", "pyannote.audio"]}):
            self.assertEqual(deps._dist_for_module("pyannote.audio", "pyannote.audio"), "pyannote.audio")
        with mock.patch.object(deps, "is_installed", lambda m: True), \
                mock.patch.object(deps, "_dist_for_module", lambda m, n=None: "gradio"), \
                mock.patch.object(deps, "_installed_version", lambda d: "4.44.1"):
            self.assertFalse(deps.spec_satisfied("gradio", "gradio>=5.0"))      # old preinstalled gradio -> upgrade
            self.assertEqual(deps.missing([("gradio", "gradio>=5.0"), ("numpy", "numpy>=1.24")]),
                             [("gradio", "gradio>=5.0")])
        with mock.patch.object(deps, "is_installed", lambda m: True), \
                mock.patch.object(deps, "_dist_for_module", lambda m, n=None: "gradio"), \
                mock.patch.object(deps, "_installed_version", lambda d: "6.34.0"):
            self.assertTrue(deps.spec_satisfied("gradio", "gradio>=5.0"))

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
