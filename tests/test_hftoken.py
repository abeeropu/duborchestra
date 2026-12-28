"""Tests for the Hugging Face token UX: hftoken module, `duborchestra token` CLI, UI token box helpers."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from duborchestra import cli, hftoken
from duborchestra.config import Config
from duborchestra.ui import app as ui_app

GOOD = "hf_" + "a" * 30


class _HomeCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "home"
        self.env = mock.patch.dict(os.environ, {"DUBORCHESTRA_HOME": str(self.home)}, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()


class TestHftokenModule(_HomeCase):
    def test_mask_and_format(self):
        self.assertEqual(hftoken.mask(GOOD), "hf_a…aaaa")
        self.assertEqual(hftoken.mask(""), "")
        self.assertEqual(hftoken.mask("short"), "••••")
        self.assertTrue(hftoken.valid_format(GOOD))
        self.assertFalse(hftoken.valid_format("hf_short"))
        self.assertFalse(hftoken.valid_format("sk_" + "a" * 30))
        self.assertFalse(hftoken.valid_format("hf_" + "a" * 20 + " b"))

    def test_save_load_status_clear(self):
        self.assertFalse(hftoken.status()["has_token"])
        p = hftoken.save_token(GOOD)
        self.assertEqual(p, self.home / "hf_token")
        self.assertEqual(p.read_text(encoding="utf-8").strip(), GOOD)
        self.assertEqual(os.environ.get("HF_TOKEN"), GOOD)              # activated for this process
        self.assertEqual(hftoken.load_token(), GOOD)
        self.assertEqual(hftoken.source(), "env HF_TOKEN")
        st = hftoken.status()
        self.assertEqual((st["has_token"], st["masked"]), (True, "hf_a…aaaa"))
        # env removed -> the saved file still provides the token
        os.environ.pop("HF_TOKEN")
        self.assertEqual(hftoken.load_token(), GOOD)
        self.assertEqual(hftoken.source(), str(p))
        self.assertTrue(hftoken.clear_token())
        self.assertFalse(p.exists())
        self.assertIsNone(hftoken.load_token())
        self.assertFalse(hftoken.clear_token())                          # nothing left to remove

    def test_save_rejects_bad_format(self):
        with self.assertRaises(ValueError):
            hftoken.save_token("not-a-token")
        self.assertFalse((self.home / "hf_token").exists())

    @unittest.skipIf(os.name != "posix", "POSIX file permissions only")
    def test_saved_token_is_private_from_creation(self):
        import stat
        p = hftoken.save_token(GOOD)
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        p.chmod(0o644)                                       # a loosened file is tightened again on the next save
        hftoken.save_token(GOOD)
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)

    def test_env_wins_over_file(self):
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "hf_token").write_text("hf_" + "f" * 30 + "\n", encoding="utf-8")
        os.environ["HF_TOKEN"] = "hf_" + "e" * 30
        self.assertEqual(hftoken.load_token(), "hf_" + "e" * 30)
        self.assertEqual(hftoken.source(), "env HF_TOKEN")

    def test_status_uses_config_token(self):
        cfg = Config({"diarize": {"hf_token": "hf_" + "c" * 30}})
        st = hftoken.status(cfg)
        self.assertTrue(st["has_token"])
        self.assertEqual(st["source"], "config diarize.hf_token")


class TestCheckToken(_HomeCase):
    def test_valid_token_with_model_access(self):
        with mock.patch.object(hftoken, "_get", side_effect=[(200, {"name": "bro"}), (200, {})]) as g:
            res = hftoken.check_token(GOOD)
        self.assertTrue(res["ok"])
        self.assertTrue(res["model_ok"])
        self.assertEqual(res["user"], "bro")
        self.assertIn("unlocked", res["message"])
        self.assertEqual(g.call_args_list[0].args[0], "https://huggingface.co/api/whoami-v2")
        self.assertIn("pyannote/speaker-diarization-community-1", g.call_args_list[1].args[0])

    def test_rejected_token(self):
        with mock.patch.object(hftoken, "_get", return_value=(401, {})):
            res = hftoken.check_token(GOOD)
        self.assertFalse(res["ok"])
        self.assertFalse(res["model_ok"])
        self.assertIn("rejected", res["message"])

    def test_valid_token_without_model_terms(self):
        with mock.patch.object(hftoken, "_get", side_effect=[(200, {"name": "bro"}), (401, {})]):
            res = hftoken.check_token(GOOD)
        self.assertTrue(res["ok"])
        self.assertFalse(res["model_ok"])
        self.assertIn("not accepted the model terms", res["message"])
        self.assertIn("speaker-diarization-community-1", res["message"])

    def test_offline_is_unverified(self):
        with mock.patch.object(hftoken, "_get", return_value=(0, {"error": "timed out"})):
            res = hftoken.check_token(GOOD)
        self.assertFalse(res["ok"])
        self.assertTrue(res["unverified"])
        self.assertIn("could not reach Hugging Face", res["message"])

    def test_bad_format_never_calls_the_api(self):
        with mock.patch.object(hftoken, "_get", side_effect=AssertionError("must not call")) as g:
            res = hftoken.check_token("hello")
        self.assertFalse(res["ok"])
        self.assertIn("does not look like", res["message"])
        g.assert_not_called()


class TestTokenCli(_HomeCase):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(argv)
        return rc, buf.getvalue()

    def test_status_without_token(self):
        rc, out = self._run(["token"])
        self.assertEqual(rc, 0)
        self.assertIn("no Hugging Face token set", out)
        self.assertIn("duborchestra token hf_", out)

    def test_save_valid_token(self):
        with mock.patch.object(hftoken, "check_token", return_value={"ok": True, "model_ok": True, "message": "unlocked"}):
            rc, out = self._run(["token", GOOD])
        self.assertEqual(rc, 0)
        self.assertIn("saved to", out)
        self.assertIn("unlocked", out)
        self.assertEqual((self.home / "hf_token").read_text(encoding="utf-8").strip(), GOOD)

    def test_rejected_token_is_not_saved(self):
        with mock.patch.object(hftoken, "check_token", return_value={"ok": False, "model_ok": False, "message": "rejected"}):
            rc, out = self._run(["token", GOOD])
        self.assertEqual(rc, 1)
        self.assertIn("rejected", out)
        self.assertFalse((self.home / "hf_token").exists())

    def test_status_with_saved_token_checks_it(self):
        hftoken.save_token(GOOD)
        os.environ.pop("HF_TOKEN")
        with mock.patch.object(hftoken, "check_token", return_value={"ok": True, "model_ok": True, "message": "all good"}):
            rc, out = self._run(["token"])
        self.assertEqual(rc, 0)
        self.assertIn("hf_a…aaaa", out)
        self.assertIn("all good", out)

    def test_clear(self):
        hftoken.save_token(GOOD)
        rc, out = self._run(["token", "--clear"])
        self.assertEqual(rc, 0)
        self.assertIn("removed", out)
        self.assertFalse((self.home / "hf_token").exists())
        self.assertNotIn("HF_TOKEN", os.environ)


class TestUiTokenHelpers(_HomeCase):
    def test_job_env_injects_saved_token(self):
        hftoken.save_token(GOOD)
        os.environ.pop("HF_TOKEN")
        env = ui_app._job_env()
        self.assertEqual(env["HF_TOKEN"], GOOD)
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")

    def test_job_env_keeps_env_token(self):
        os.environ["HF_TOKEN"] = "hf_" + "z" * 30
        self.assertEqual(ui_app._job_env()["HF_TOKEN"], "hf_" + "z" * 30)

    def test_job_env_without_token(self):
        self.assertNotIn("HF_TOKEN", ui_app._job_env())

    def test_token_markdown_states(self):
        self.assertIn("no Hugging Face token yet", ui_app.token_markdown(None))
        hftoken.save_token(GOOD)
        md = ui_app.token_markdown(None)
        self.assertIn("token connected", md)
        self.assertIn("hf_a…aaaa", md)
        self.assertNotIn(GOOD, md)                                    # only the masked form is shown

    def test_save_hf_token_success_clears_the_box(self):
        res = {"ok": True, "model_ok": True, "message": "Token valid (user bro) - unlocked."}
        with mock.patch.object(hftoken, "check_token", return_value=res):
            md, box = ui_app.save_hf_token(GOOD)
        self.assertIn("unlocked", md)
        self.assertIn("token connected", md)
        self.assertEqual(box, "")                                     # box cleared after success
        self.assertEqual((self.home / "hf_token").read_text(encoding="utf-8").strip(), GOOD)
        self.assertNotIn(GOOD, md)                                    # the raw token never echoes back

    def test_save_hf_token_terms_not_accepted_keeps_box(self):
        res = {"ok": True, "model_ok": False, "message": "Token valid (user bro), but this account has not accepted the model terms yet."}
        with mock.patch.object(hftoken, "check_token", return_value=res):
            md, box = ui_app.save_hf_token(GOOD)
        self.assertIn("not accepted the model terms", md)
        self.assertIsNone(box)                                        # keep the pasted token in the box for a retry
        self.assertTrue((self.home / "hf_token").exists())            # saved: works as soon as terms are accepted

    def test_save_hf_token_rejected(self):
        res = {"ok": False, "model_ok": False, "message": "Hugging Face rejected this token"}
        with mock.patch.object(hftoken, "check_token", return_value=res):
            md, box = ui_app.save_hf_token("hf_" + "q" * 30)
        self.assertIn("rejected", md)
        self.assertIn("no Hugging Face token yet", md)
        self.assertIsNone(box)
        self.assertFalse((self.home / "hf_token").exists())

    def test_save_hf_token_empty(self):
        md, box = ui_app.save_hf_token("   ")
        self.assertIn("Paste a token first", md)
        self.assertIsNone(box)


if __name__ == "__main__":
    unittest.main()
