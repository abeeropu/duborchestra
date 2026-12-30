"""Tests for YouTube-only link import (duborchestra/fetch.py), format preservation helpers
(rotation-aware probe, short-side subtitle scale), CLI `fetch` and the UI import stream."""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duborchestra import cli, deps  # noqa: E402
from duborchestra import fetch as fetch_mod  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.stages import render  # noqa: E402
from duborchestra.ui import app as ui_app  # noqa: E402
from duborchestra.utils import ffmpeg as ff_utils  # noqa: E402

FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


class TestProbeRotation(unittest.TestCase):
    def test_rotation_of_stream_dicts(self):
        self.assertEqual(ff_utils.rotation_of({"side_data_list": [{"rotation": -90}]}), 270)
        self.assertEqual(ff_utils.rotation_of({"side_data_list": [{"rotation": 90}]}), 90)
        self.assertEqual(ff_utils.rotation_of({"side_data_list": [{"side_data_type": "x"}, {"rotation": 180}]}), 180)
        self.assertEqual(ff_utils.rotation_of({"tags": {"rotate": "90"}}), 90)
        self.assertEqual(ff_utils.rotation_of({"tags": {"rotate": "270"}}), 270)
        self.assertEqual(ff_utils.rotation_of({}), 0)
        self.assertEqual(ff_utils.rotation_of({"side_data_list": [{"rotation": "bad"}], "tags": {"rotate": "90"}}), 0)
        self.assertEqual(ff_utils.rotation_of({"side_data_list": [{"rotation": 450}]}), 90)

    def test_subtitle_scale_uses_short_side(self):
        self.assertAlmostEqual(render.subtitle_scale(1920, 1080), 1.0)
        self.assertAlmostEqual(render.subtitle_scale(1080, 1920), 1.0)
        self.assertAlmostEqual(render.subtitle_scale(1280, 720), 720 / 1080)
        self.assertAlmostEqual(render.subtitle_scale(720, 1280), 720 / 1080)
        self.assertAlmostEqual(render.subtitle_scale(3840, 2160), 2.0)
        self.assertAlmostEqual(render.subtitle_scale(2160, 3840), 2.0)
        self.assertAlmostEqual(render.subtitle_scale(1920, 1920), 1920 / 1080)
        self.assertAlmostEqual(render.subtitle_scale(None, None), 1.0)

    @unittest.skipUnless(FFMPEG, "ffmpeg/ffprobe not on PATH")
    def test_probe_swaps_dims_for_rotated_phone_clip(self):
        with tempfile.TemporaryDirectory() as td:
            land = Path(td) / "land.mp4"
            rot = Path(td) / "rot.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=0.5",
                            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(land)], check=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(land), "-c", "copy", str(rot)],
                           check=True)
            p_land = ff_utils.probe(land)
            self.assertEqual((p_land["width"], p_land["height"], p_land["rotation"]), (320, 180, 0))
            p_rot = ff_utils.probe(rot)
            self.assertEqual((p_rot["width"], p_rot["height"]), (180, 320))
            self.assertIn(p_rot["rotation"], (90, 270))
            self.assertAlmostEqual(p_rot["fps"], 30.0, places=2)


class TestFetchUrl(unittest.TestCase):
    def test_accepts_youtube_forms(self):
        canon = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        for u in (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
            "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123&index=2",
            "https://youtu.be/dQw4w9WgXcQ?si=abc",
            "youtu.be/dQw4w9WgXcQ",
            "https://www.youtube.com/shorts/dQw4w9WgXcQ",
            "https://www.youtube.com/live/dQw4w9WgXcQ?feature=share",
            "https://www.youtube.com/embed/dQw4w9WgXcQ",
            "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
            "  https://www.youtube.com/watch?v=dQw4w9WgXcQ  ",
        ):
            self.assertEqual(fetch_mod.validate_url(u), canon, u)

    def test_rejects_other_socials_and_junk(self):
        cases = {
            "https://www.facebook.com/watch?v=1234567890": "Only YouTube links",
            "https://fb.watch/abc123/": "Only YouTube links",
            "https://www.instagram.com/reel/abc123/": "Only YouTube links",
            "https://www.tiktok.com/@user/video/1234567890": "Only YouTube links",
            "https://vm.tiktok.com/ZMabcdef/": "Only YouTube links",
            "https://x.com/user/status/1234567890": "Only YouTube links",
            "https://twitter.com/user/status/1234567890": "Only YouTube links",
            "https://vimeo.com/123456789": "Only YouTube links",
            "https://www.dailymotion.com/video/x123456": "Only YouTube links",
            "https://example.com/video.mp4": "Only YouTube links",
            "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ": "Only YouTube links",
            "https://evil.com/youtube.com/watch?v=dQw4w9WgXcQ": "Only YouTube links",
            "https://www.youtube.com/playlist?list=PL123456": "Playlist",
            "https://www.youtube.com/watch?list=PL123456": "Playlist",
            "https://www.youtube.com/@somechannel": "not a single YouTube video",
            "https://www.youtube.com/channel/UC1234567890": "not a single YouTube video",
            "https://www.youtube.com/watch": "not a single YouTube video",
            "https://www.youtube.com/watch?v=": "not a single YouTube video",
            "https://youtu.be/abc": "invalid",
            "https://www.youtube.com/watch?v=../../etc": "invalid",
            "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ": "http(s)",
            "": "Paste a YouTube",
            "   ": "Paste a YouTube",
        }
        for u, needle in cases.items():
            with self.assertRaises(fetch_mod.LinkRejected, msg=u) as ctx:
                fetch_mod.validate_url(u)
            self.assertIn(needle, str(ctx.exception), u)

    def test_human_error_mapping(self):
        cases = [
            ("ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies-from-browser", "bot check"),
            ("ERROR: [youtube] abc: Private video. Sign in if you've been granted access", "private"),
            ("ERROR: [youtube] abc: Join this channel to get access to members-only content", "Members-only"),
            ("ERROR: [youtube] abc: This live event will begin in 3 hours.", "Live streams"),
            ("ERROR: [youtube] abc: The uploader has not made this video available in your country", "geo-blocked"),
            ("ERROR: [youtube] abc: Video unavailable", "unavailable"),
            ("ERROR: Unsupported URL: https://www.youtube.com/@x", "did not return a downloadable video"),
            ("ERROR: urlopen error [Errno 11001] getaddrinfo failed", "Network error"),
            ("something completely different", "Import failed"),
        ]
        for text, needle in cases:
            self.assertIn(needle, fetch_mod.human_error(text), text)

    def test_build_command(self):
        cmd = fetch_mod.build_command("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "/tmp/out")
        self.assertEqual(cmd[:3], [sys.executable, "-m", "yt_dlp"])
        self.assertIn("--no-playlist", cmd)
        self.assertIn("--merge-output-format", cmd)
        self.assertEqual(cmd[cmd.index("-f") + 1], "bv*+ba/b")
        self.assertEqual(cmd[cmd.index("-S") + 1], "res,fps,vcodec:h264,ext:mp4:m4a")
        self.assertTrue(cmd[cmd.index("-o") + 1].endswith("source.%(ext)s"))
        self.assertEqual(cmd[-1], "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        capped = fetch_mod.build_command("u", "/tmp/out", max_height=1080)
        self.assertEqual(capped[capped.index("-f") + 1], "bv*[height<=?1080]+ba/b[height<=?1080]/bv*+ba/b")


class TestFetchFlow(unittest.TestCase):
    URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def _runner(self, calls, rc=0, lines=(), create=True, fail_text=""):
        def run(cmd, on_line):
            calls.append(cmd)
            for ln in lines:
                on_line(ln)
            if fail_text:
                on_line(fail_text)
            if rc == 0 and create:
                out_dir = Path(cmd[cmd.index("-o") + 1]).parent
                (out_dir / "source.mp4").write_bytes(b"fake-video")
                on_line(f"IMPORTED={out_dir / 'source.mp4'}")
            return rc
        return run

    def test_success_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            calls, logs = [], []
            res = fetch_mod.fetch(self.URL, td, log=logs.append, runner=self._runner(calls, lines=("[download]  50.0% of 10MiB",)))
            self.assertTrue(res["ok"])
            self.assertEqual(res["id"], "dQw4w9WgXcQ")
            self.assertEqual(Path(res["path"]), Path(td) / "imports" / "dQw4w9WgXcQ" / "source.mp4")
            self.assertTrue(Path(res["path"]).exists())
            self.assertEqual(len(calls), 1)
            self.assertTrue(any("saved" in m for m in logs))

            def boom(cmd, on_line):
                raise AssertionError("re-downloaded a cached import")

            again = fetch_mod.fetch(self.URL, td, log=lambda m: None, runner=boom)
            self.assertTrue(again["ok"])
            self.assertEqual(again["path"], res["path"])

            forced = fetch_mod.fetch(self.URL, td, log=lambda m: None, runner=self._runner(calls), force=True)
            self.assertTrue(forced["ok"])
            self.assertEqual(len(calls), 2)

    def test_rejected_link_never_runs_ytdlp(self):
        with tempfile.TemporaryDirectory() as td:
            def boom(cmd, on_line):
                raise AssertionError("yt-dlp called for a rejected link")

            res = fetch_mod.fetch("https://www.instagram.com/reel/abc/", td, log=lambda m: None, runner=boom)
            self.assertFalse(res["ok"])
            self.assertTrue(res["rejected"])
            self.assertIn("Only YouTube links", res["error"])

    def test_failure_upgrades_ytdlp_and_retries(self):
        with tempfile.TemporaryDirectory() as td:
            calls, pip_calls = [], []

            def runner(cmd, on_line):
                calls.append(cmd)
                if len(calls) == 1:
                    on_line("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot.")
                    return 1
                out_dir = Path(cmd[cmd.index("-o") + 1]).parent
                (out_dir / "source.mp4").write_bytes(b"fake-video")
                return 0

            def pip_runner(cmd, **kw):
                pip_calls.append(cmd)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            res = fetch_mod.fetch(self.URL, td, log=lambda m: None, runner=runner, pip_runner=pip_runner)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["upgraded"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(pip_calls, [[sys.executable, "-m", "pip", "install", "-q", "-U", "yt-dlp"]])

    def test_failure_reports_plain_error(self):
        with tempfile.TemporaryDirectory() as td:
            pip_calls = []
            res = fetch_mod.fetch(
                self.URL, td, log=lambda m: None,
                runner=self._runner([], rc=1, fail_text="ERROR: [youtube] dQw4w9WgXcQ: Private video. Sign in if you've been granted access"),
                pip_runner=lambda cmd, **kw: (pip_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            )
            self.assertFalse(res["ok"])
            self.assertFalse(res["rejected"])
            self.assertIn("private", res["error"].lower())
            self.assertTrue(res["upgraded"])
            self.assertEqual(len(pip_calls), 1)

            pip_calls.clear()
            res2 = fetch_mod.fetch(
                self.URL, td, log=lambda m: None, upgrade=False,
                runner=self._runner([], rc=1, fail_text="ERROR: Video unavailable"),
                pip_runner=lambda cmd, **kw: (pip_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            )
            self.assertFalse(res2["ok"])
            self.assertEqual(pip_calls, [])

    def test_deps_knows_fetch_stage(self):
        self.assertEqual(deps.required(["fetch"], Config()), [("yt_dlp", "yt-dlp")])
        self.assertEqual(Config().get("import.max_height"), 0)


class TestBrowserPlayable(unittest.TestCase):
    """YouTube serves VP9-in-mp4: Gradio's preview then re-encodes INSIDE the UI server (the UI froze and the
    tunnel dropped). fetch() must hand the UI an H.264/AAC mp4 instead."""

    def test_needs_browser_conversion_by_codec_and_container(self):
        cases = [(("vp9", "aac"), True), (("h264", "aac"), False), (("av1", "aac"), False),
                 (("hevc", "aac"), True), (("h264", "opus"), True), (("vp9", ""), True), (("", ""), False)]
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "source.mp4"
            mp4.write_bytes(b"x")
            for codecs, expected in cases:
                with mock.patch.object(fetch_mod, "_stream_codecs", lambda p, c=codecs: c):
                    self.assertEqual(fetch_mod.needs_browser_conversion(mp4), expected, codecs)
            with mock.patch.object(fetch_mod, "_stream_codecs", lambda p: ("h264", "aac")):
                self.assertTrue(fetch_mod.needs_browser_conversion(Path(td) / "source.webm"))
                self.assertTrue(fetch_mod.needs_browser_conversion(Path(td) / "source.mkv"))

    def test_make_browser_playable_converts_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "source.mp4"
            src.write_bytes(b"vp9-bytes")
            logs, cmds = [], []

            def runner(cmd, on_line):
                cmds.append(list(cmd))
                on_line("out_time_us=1000000")
                (Path(td) / "source_h264.mp4").write_bytes(b"h264-bytes")
                return 0

            with mock.patch.object(fetch_mod, "_stream_codecs", lambda p: ("vp9", "aac")):
                out = fetch_mod.make_browser_playable(src, log=logs.append, runner=runner)
            self.assertEqual(out, src)
            self.assertEqual(src.read_bytes(), b"h264-bytes")
            self.assertFalse((Path(td) / "source_h264.mp4").exists())
            self.assertIn("libx264", cmds[0])
            self.assertIn("aac", cmds[0])
            self.assertEqual(cmds[0][-1], str(Path(td) / "source_h264.mp4"))
            self.assertTrue(any("browser-playable H.264" in m for m in logs))

    def test_make_browser_playable_is_a_noop_for_h264(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "source.mp4"
            src.write_bytes(b"h264-bytes")

            def boom(cmd, on_line):
                raise AssertionError("re-encoded an already playable file")

            with mock.patch.object(fetch_mod, "_stream_codecs", lambda p: ("h264", "aac")):
                logs = []
                out = fetch_mod.make_browser_playable(src, log=logs.append, runner=boom)
            self.assertEqual(out, src)
            self.assertEqual(src.read_bytes(), b"h264-bytes")
            self.assertEqual(logs, [])

    def test_make_browser_playable_failure_keeps_the_original(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "source.mp4"
            src.write_bytes(b"vp9-bytes")

            def runner(cmd, on_line):
                (Path(td) / "source_h264.mp4").write_bytes(b"partial")
                return 1

            with mock.patch.object(fetch_mod, "_stream_codecs", lambda p: ("vp9", "aac")):
                logs = []
                out = fetch_mod.make_browser_playable(src, log=logs.append, runner=runner)
            self.assertEqual(out, src)
            self.assertEqual(src.read_bytes(), b"vp9-bytes")
            self.assertFalse((Path(td) / "source_h264.mp4").exists())
            self.assertTrue(any("preview conversion failed" in m for m in logs))

    def test_make_browser_playable_never_raises(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "source.mp4"
            src.write_bytes(b"vp9-bytes")

            def runner(cmd, on_line):
                raise OSError("ffmpeg vanished")

            with mock.patch.object(fetch_mod, "_stream_codecs", lambda p: ("vp9", "aac")):
                logs = []
                out = fetch_mod.make_browser_playable(src, log=logs.append, runner=runner)
            self.assertEqual(out, src)
            self.assertEqual(src.read_bytes(), b"vp9-bytes")
            self.assertTrue(any("preview conversion skipped" in m for m in logs))

    def test_fetch_converts_fresh_and_cached_vp9_downloads(self):
        with tempfile.TemporaryDirectory() as td:
            converted = []

            def ytdlp(cmd, on_line):
                out_dir = Path(cmd[cmd.index("-o") + 1]).parent
                (out_dir / "source.mp4").write_bytes(b"vp9-bytes")
                return 0

            def ffmpeg(cmd, on_line):
                converted.append(list(cmd))
                Path(cmd[-1]).write_bytes(b"h264-bytes")
                return 0

            def boom(cmd, on_line):
                raise AssertionError("re-downloaded a cached import")

            with mock.patch.object(fetch_mod, "_stream_codecs", lambda p: ("vp9", "aac")), \
                    mock.patch.object(fetch_mod, "_run_stream", ffmpeg):
                res = fetch_mod.fetch("https://www.youtube.com/watch?v=dQw4w9WgXcQ", td, log=lambda m: None,
                                      runner=ytdlp)
                self.assertTrue(res["ok"])
                self.assertEqual(Path(res["path"]).read_bytes(), b"h264-bytes")
                self.assertEqual(len(converted), 1)
                # the cached copy is checked too (an import saved before this fix gets converted on re-import)
                again = fetch_mod.fetch("https://www.youtube.com/watch?v=dQw4w9WgXcQ", td, log=lambda m: None,
                                        runner=boom)
                self.assertTrue(again["ok"])
                self.assertEqual(len(converted), 2)

    @unittest.skipUnless(FFMPEG, "ffmpeg/ffprobe not on PATH")
    def test_real_vp9_mp4_is_converted_to_h264(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "source.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error",
                            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                            "-c:v", "libvpx-vp9", "-b:v", "150k", "-c:a", "aac", "-shortest", str(p)], check=True)
            self.assertEqual(fetch_mod._stream_codecs(p)[0], "vp9")
            self.assertTrue(fetch_mod.needs_browser_conversion(p))
            logs = []
            out = fetch_mod.make_browser_playable(p, log=logs.append)
            self.assertEqual(out, p)
            self.assertEqual(fetch_mod._stream_codecs(p), ("h264", "aac"))
            self.assertFalse(fetch_mod.needs_browser_conversion(p))
            self.assertTrue(any("browser-playable H.264" in m for m in logs))


class TestFetchEnsure(unittest.TestCase):
    """A link import must only ever install yt-dlp: no hardware probes, no torch/CUDA/llama.cpp pip installs
    into the environment the running UI server is using."""

    def test_fetch_stage_skips_hardware_probes_and_installs_only_ytdlp(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Config({"workdir": td, "deps": {"auto_install": True, "auto_gpu_torch": True}})
            calls: list[list[str]] = []

            def runner(cmd, **kw):
                calls.append(list(cmd))
                return SimpleNamespace(returncode=0, stdout="ok", stderr="")

            boom = mock.Mock(side_effect=AssertionError("hardware probe during a fetch"))
            with mock.patch.object(deps.hardware, "detect", boom), \
                    mock.patch.object(deps, "missing", lambda specs: [("yt_dlp", "yt-dlp")]):
                out = deps.ensure(cfg, ["fetch"], log=lambda *_: None, runner=runner)
            self.assertFalse(boom.called)
            self.assertEqual(out["installed"], ["yt-dlp"])
            self.assertEqual(out["failed"], [])
            self.assertEqual(out["skipped"], ["gpu-torch"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][:5], [sys.executable, "-m", "pip", "install", "yt-dlp"])

    def test_fetch_stage_does_nothing_when_ytdlp_is_present(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Config({"workdir": td, "deps": {"auto_install": True}})
            calls: list[list[str]] = []
            with mock.patch.object(deps.hardware, "detect", mock.Mock(side_effect=AssertionError("probe"))), \
                    mock.patch.object(deps, "missing", lambda specs: []):
                out = deps.ensure(cfg, ["fetch"], log=lambda *_: None,
                                  runner=lambda cmd, **kw: calls.append(cmd))
            self.assertEqual(out["installed"], [])
            self.assertEqual(out["failed"], [])
            self.assertEqual(calls, [])
            self.assertFalse((Path(td) / deps.STATE_NAME).exists())


class TestCliFetch(unittest.TestCase):
    def test_parser(self):
        args = cli.build_parser().parse_args(["fetch", "https://youtu.be/dQw4w9WgXcQ"])
        self.assertEqual(args.cmd, "fetch")
        self.assertEqual(args.url, "https://youtu.be/dQw4w9WgXcQ")
        self.assertFalse(args.force)

    def test_rejects_non_youtube(self):
        buf = io.StringIO()
        with mock.patch.object(cli, "_before_job", lambda cfg, argv, stages, log=print: None), \
             contextlib.redirect_stdout(buf):
            rc = cli.main(["fetch", "https://www.tiktok.com/@user/video/1234567890"])
        self.assertEqual(rc, 1)
        self.assertIn("Only YouTube links", buf.getvalue())

    def test_success_prints_imported_path(self):
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(cli, "_before_job", lambda cfg, argv, stages, log=print: None), \
             mock.patch("duborchestra.fetch.fetch", return_value={"ok": True, "path": "X:/v/source.mp4"}) as m, \
             contextlib.redirect_stdout(buf):
            rc = cli.main(["fetch", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "--workdir", td])
        self.assertEqual(rc, 0)
        self.assertIn("IMPORTED X:/v/source.mp4", buf.getvalue())
        self.assertEqual(Path(m.call_args[0][1]), Path(td).resolve())
        self.assertEqual(m.call_args.kwargs.get("max_height"), 0)


class _FakeGr:
    @staticmethod
    def update(**kw):
        return dict(kw)


class TestUiImportStream(unittest.TestCase):
    def test_rejects_non_youtube_in_ui(self):
        frames = list(ui_app.import_stream(_FakeGr, Config(), "https://www.facebook.com/watch?v=1"))
        self.assertEqual(len(frames), 1)
        console, status, video = frames[0]
        self.assertTrue(console.get("visible"))
        self.assertIn("Only YouTube links", status)
        self.assertIn("Rejected", status)
        self.assertEqual(video, {})

    def _script_cmd(self, body: str):
        return [sys.executable, "-c", body]

    def test_success_fills_video_preview(self):
        script = ("import sys\n"
                  "print('[fetch] source 1080x1920  30.000 fps  61.2 s')\n"
                  "print('IMPORTED C:/tmp/work/imports/abc/source.mp4')\n")
        frames = []
        with mock.patch.object(ui_app, "_fetch_command", lambda cfg, url: self._script_cmd(script)):
            for fr in ui_app.import_stream(_FakeGr, Config(), "https://youtu.be/dQw4w9WgXcQ"):
                frames.append(fr)
        self.assertGreaterEqual(len(frames), 2)
        console, status, video = frames[-1]
        self.assertIn("Imported", status)
        self.assertIn("1080x1920", status)
        self.assertEqual(video, {"value": "C:/tmp/work/imports/abc/source.mp4"})

    def test_failure_shows_plain_error(self):
        script = ("import sys\n"
                  "print('[fetch] error: This video is private - only public or unlisted videos can be imported.')\n"
                  "sys.exit(1)\n")
        frames = []
        with mock.patch.object(ui_app, "_fetch_command", lambda cfg, url: self._script_cmd(script)):
            for fr in ui_app.import_stream(_FakeGr, Config(), "https://youtu.be/dQw4w9WgXcQ"):
                frames.append(fr)
        console, status, video = frames[-1]
        self.assertIn("Import failed", status)
        self.assertIn("private", status.lower())
        self.assertEqual(video, {})

    def test_fetch_command_uses_workdir(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Config({"workdir": td})
            cmd = ui_app._fetch_command(cfg, "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[cmd.index("-m"):cmd.index("-m") + 5],
                         ["-m", "duborchestra", "fetch", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "--workdir"])
        self.assertIn("--workdir", cmd)
        self.assertEqual(cmd[cmd.index("--workdir") + 1], td)


if __name__ == "__main__":
    unittest.main(verbosity=2)
