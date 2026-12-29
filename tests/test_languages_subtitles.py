"""Tests for dub languages (Chinese, Bengali, alphabetical lists), English subtitles,
the "SRT file" mode and the UI wiring of the subtitle options.

Run:  python -m unittest discover -s tests -v   (from the duborchestra/ folder)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from duborchestra import cli, hardware  # noqa: E402
from duborchestra.config import Config  # noqa: E402
from duborchestra.languages import (  # noqa: E402
    DUB_LANGS, EDGE_VOICES, MMS_TTS_REPOS, VOXCPM2_LANGS, WHISPER_LANG_NAMES, WHISPER_LANGS,
    clone_capable, clone_supported, dub_choices, dub_coverage, dub_label, source_choices, summary,
)
from duborchestra.stages import render as render_mod  # noqa: E402
from duborchestra.stages import translate as tr_mod  # noqa: E402
from duborchestra.stages import tts as tts_mod  # noqa: E402
from duborchestra.utils import load_json, save_json  # noqa: E402
from duborchestra.ui import app as ui_app  # noqa: E402


# --------------------------------------------------------------------------- languages
class TestDubLanguages(unittest.TestCase):
    def test_bengali_and_chinese_in_source_and_dub_lists(self):
        self.assertIn("bn", WHISPER_LANGS)
        self.assertIn("zh", WHISPER_LANGS)
        self.assertIn("bn", DUB_LANGS)
        self.assertIn("zh", DUB_LANGS)
        self.assertIn("ur", DUB_LANGS)                           # Urdu: draft voice (no clone model covers it)
        # voice fleet: 30 VoxCPM2 + 10 Maya Indian languages + 2 XTTS additions (cs, hu) + Urdu draft
        self.assertEqual(len(DUB_LANGS), 43)
        for code in ("as", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te", "cs", "hu"):
            self.assertIn(code, DUB_LANGS)
        self.assertTrue(set(VOXCPM2_LANGS) <= set(DUB_LANGS))
        src = source_choices()
        self.assertEqual(len(src), 99)
        self.assertIn("bn - Bengali", src)
        self.assertIn("zh - Chinese", src)
        self.assertIn("ur - Urdu", src)
        dub = dub_choices()
        self.assertIn("bn - Bengali", dub)                       # Maya clones Bengali now
        self.assertIn("ur - Urdu (draft voice, no clone)", dub)  # only Urdu is draft-only
        self.assertIn("zh - Chinese", dub)
        self.assertIn("ta - Tamil", dub)
        self.assertIn("cs - Czech", dub)

    def test_both_lists_are_alphabetical(self):
        for choices in (dub_choices(), source_choices()):
            names = [c.split(" - ", 1)[1] for c in choices]
            self.assertEqual(names, sorted(names, key=str.lower))
            self.assertEqual(len(names), len(set(names)))
        dub_names = [c.split(" - ", 1)[1] for c in dub_choices()]
        self.assertLess(dub_names.index("Bengali"), dub_names.index("Chinese"))
        self.assertLess(dub_names.index("Turkish"), dub_names.index("Urdu (draft voice, no clone)"))
        self.assertEqual(dub_names[0], "Arabic")
        self.assertEqual(source_choices()[0].split(" - ", 1)[1], "Afrikaans")

    def test_clone_support_and_labels(self):
        self.assertFalse(clone_supported("bn"))                  # VoxCPM2 does not cover Bengali ...
        self.assertTrue(clone_capable("bn"))                     # ... but Maya 2 Native clones it
        self.assertFalse(clone_supported("ur"))
        self.assertFalse(clone_capable("ur"))                    # the only draft-only target
        self.assertTrue(clone_supported("zh"))
        self.assertTrue(clone_supported("HI"))
        self.assertTrue(clone_capable("cs"))                     # XTTS-v2 (student mode) clones Czech
        self.assertEqual(dub_label("zh"), "zh - Chinese")
        self.assertEqual(dub_label("bn"), "bn - Bengali")
        self.assertEqual(dub_label("as"), "as - Assamese")
        self.assertEqual(dub_label("ur"), "ur - Urdu (draft voice, no clone)")
        self.assertEqual(dub_label("hi"), "hi - Hindi")

    def test_voice_fleet_covers_every_dub_language(self):
        # every dub language has an Edge draft voice OR a clone model; Edge has no as/or/pa voices
        self.assertEqual(set(DUB_LANGS) - set(EDGE_VOICES), {"as", "or", "pa"})
        for code in set(DUB_LANGS) - set(EDGE_VOICES):
            self.assertTrue(clone_capable(code), code)
            self.assertTrue(any("maya" in m for m in dub_coverage(code)), code)
            self.assertTrue(any("mms" in m for m in dub_coverage(code)), code)
        for code in DUB_LANGS:
            self.assertTrue(dub_coverage(code), code)
        for code, voices in EDGE_VOICES.items():
            self.assertEqual(len(voices), 2, code)
            self.assertEqual(len(set(voices)), 2, code)
        self.assertTrue(EDGE_VOICES["bn"][0].startswith("bn-IN-"))
        self.assertTrue(EDGE_VOICES["ur"][0].startswith("ur-PK-"))
        self.assertTrue(EDGE_VOICES["zh"][0].startswith("zh-CN-"))
        self.assertTrue(EDGE_VOICES["hi"][0].startswith("hi-IN-"))
        self.assertEqual(EDGE_VOICES["gu"], ["gu-IN-DhwaniNeural", "gu-IN-NiranjanNeural"])
        self.assertEqual(EDGE_VOICES["ta"], ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"])
        self.assertEqual(EDGE_VOICES["te"], ["te-IN-ShrutiNeural", "te-IN-MohanNeural"])
        self.assertEqual(EDGE_VOICES["kn"], ["kn-IN-SapnaNeural", "kn-IN-GaganNeural"])
        self.assertEqual(EDGE_VOICES["ml"], ["ml-IN-SobhanaNeural", "ml-IN-MidhunNeural"])
        self.assertEqual(EDGE_VOICES["mr"], ["mr-IN-AarohiNeural", "mr-IN-ManoharNeural"])
        self.assertEqual(EDGE_VOICES["cs"], ["cs-CZ-VlastaNeural", "cs-CZ-AntoninNeural"])
        self.assertEqual(EDGE_VOICES["hu"], ["hu-HU-NoemiNeural", "hu-HU-TamasNeural"])

    def test_fleet_coverage_and_mms_repos(self):
        self.assertEqual(dub_coverage("hi")[:2], ["voxcpm (clone)", "maya (clone)"])
        self.assertIn("xtts (clone, student mode)", dub_coverage("tr"))
        self.assertIn("mms (draft, student mode)", dub_coverage("ur"))
        self.assertEqual(dub_coverage("ur")[0], "mms (draft, student mode)")   # no clone model
        self.assertIn("edge (draft)", dub_coverage("bn"))
        self.assertNotIn("edge (draft)", dub_coverage("as"))
        for code in ("as", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te", "hi", "tr", "ur"):
            self.assertTrue(MMS_TTS_REPOS[code].startswith("facebook/mms-tts-"), code)
        self.assertEqual(MMS_TTS_REPOS["as"], "facebook/mms-tts-asm")
        self.assertEqual(MMS_TTS_REPOS["or"], "facebook/mms-tts-ory")
        self.assertEqual(MMS_TTS_REPOS["pa"], "facebook/mms-tts-pan")

    def test_summary_counts(self):
        s = summary()
        self.assertIn("dub languages: 43", s)
        self.assertIn("42 with a clone path across the TTS fleet + 1 draft-only", s)

    def test_client_pairs_europe_to_hindi_and_english(self):
        # Spanish / German / Italian / French / Portuguese / Polish / Norwegian clients -> Hindi or English
        sources = ["es", "de", "it", "fr", "pt", "pl", "no"]
        for src in sources:
            self.assertIn(src, WHISPER_LANGS, src)
            self.assertTrue(WHISPER_LANG_NAMES.get(src), src)
        for tgt in ("hi", "en"):
            self.assertIn(tgt, DUB_LANGS)
            self.assertTrue(clone_capable(tgt))
            self.assertTrue(tts_mod.edge_voice_available(Config({"target_lang": tgt}), tgt))
            for src in sources:
                prompt = tr_mod.build_prompt(
                    [{"id": 0, "start": 0.0, "end": 2.0, "text": "hola", "max_chars": 40}],
                    Config({"source_lang": src, "target_lang": tgt}))
                self.assertIn(f"from {WHISPER_LANG_NAMES[src]} to {WHISPER_LANG_NAMES[tgt]}", prompt, (src, tgt))
        # Norwegian: Whisper emits `no`, Hy-MT3 lists Norwegian as nb/nn - the prompt carries the full name,
        # so there is no code mismatch (lang_name("no") == "Norwegian").
        self.assertEqual(tr_mod.lang_name("no"), "Norwegian")
        self.assertEqual(tr_mod.lang_name("nn"), "Nynorsk")
        self.assertEqual(tr_mod.lang_name("pl"), "Polish")
        self.assertEqual(tr_mod.lang_name("pt"), "Portuguese")

    def test_client_pairs_have_a_cloned_voice_on_every_tier(self):
        for tgt in ("hi", "en"):
            t4 = hardware.resolve(Config({"target_lang": tgt}), _info())              # nvidia 12 GB (T4 class)
            self.assertEqual((t4["tts_backend"], t4["tts_device"]), ("voxcpm", "cuda"), tgt)
            six = hardware.resolve(Config({"target_lang": tgt}), _info(vram=6.0))
            self.assertEqual(six["tts_backend"], "chatterbox", tgt)
            cpu = hardware.resolve(Config({"target_lang": tgt, "tts": {"device": "cpu"}}),
                                   _info(vendor="none", vram=0.0, tdev="cpu", build="cpu", ram=16.0))
            self.assertEqual((cpu["tts_backend"], cpu["tts_device"]), ("voxcpm", "cpu"), tgt)


# --------------------------------------------------------------------------- hardware / tts
def _info(vendor="nvidia", vram=12.0, cc="8.6", tdev="cuda", build="cuda", llama=True, ram=16.0):
    backend = "cuda" if (vendor == "nvidia" and llama) else "cpu"
    return {
        "os": "Test", "machine": "x", "python": "3.11", "cpu_count": 8, "ram_gb": ram,
        "gpu": {"vendor": vendor, "name": "Test GPU" if vendor != "none" else "", "vram_gb": vram,
                "compute_cap": cc, "driver_ok": True},
        "torch": {"installed": True, "version": "2.10.0", "cuda": "12.6" if build == "cuda" else None,
                  "hip": None, "xpu": None, "build": build, "device": tdev},
        "llama": {"installed": llama, "gpu_offload": llama, "backend": backend},
    }


class TestHardwareTts(unittest.TestCase):
    def test_auto_tts_uses_maya_for_bengali_on_a_12gb_nvidia(self):
        p = hardware.resolve(Config({"target_lang": "bn"}), _info())        # nvidia 12 GB, permissive
        self.assertEqual(p["device"], "cuda")
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("maya", "cuda"))   # Maya clones Bengali
        # too small for Maya (needs ~10 GB): Edge draft voice (Bengali has one)
        self.assertEqual(hardware.resolve(Config({"target_lang": "bn"}), _info(vram=6.0))["tts_backend"], "edge")
        self.assertEqual(hardware.resolve(Config({"target_lang": "bn"}), _info(vendor="none", vram=0.0, tdev="cpu",
                                                                                  build="cpu"))["tts_backend"], "edge")

    def test_auto_tts_uses_maya_for_the_new_indic_languages(self):
        for lang in ("as", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"):
            p = hardware.resolve(Config({"target_lang": lang}), _info())
            self.assertEqual((p["tts_backend"], p["tts_device"]), ("maya", "cuda"), lang)

    def test_maya_needs_an_nvidia_cuda_gpu(self):
        # AMD ROCm / Apple MPS report a usable torch device but Maya is CUDA/NVIDIA only -> Edge (or MMS in student mode)
        amd = _info(vendor="amd")
        self.assertEqual(hardware.resolve(Config({"target_lang": "gu"}), amd)["tts_backend"], "edge")
        anyc = Config({"models": {"license": "any"}, "target_lang": "gu"})
        self.assertEqual(hardware.resolve(anyc, amd)["tts_backend"], "mms")

    def test_student_mode_xtts_adds_czech_and_hungarian(self):
        for lang in ("cs", "hu"):
            p = hardware.resolve(Config({"models": {"license": "any"}, "target_lang": lang}), _info(vram=4.0, ram=8.0))
            self.assertEqual((p["tts_backend"], p["tts_device"]), ("xtts", "cuda"), lang)
            # permissive: no clone model covers them -> Edge draft voice
            self.assertEqual(hardware.resolve(Config({"target_lang": lang}), _info(vram=4.0, ram=8.0))["tts_backend"], "edge")

    def test_student_mode_uses_mms_for_assamese_without_maya(self):
        cfg = Config({"models": {"license": "any"}, "target_lang": "as"})
        p = hardware.resolve(cfg, _info(vram=6.0, ram=8.0))
        self.assertEqual((p["tts_backend"], p["tts_device"]), ("mms", "cpu"))

    def test_auto_tts_uses_edge_for_urdu_even_on_a_big_gpu(self):
        for vram in (6.0, 12.0, 24.0):
            p = hardware.resolve(Config({"target_lang": "ur"}), _info(vram=vram))
            self.assertEqual(p["tts_backend"], "edge")        # neither VoxCPM2 nor Chatterbox covers Urdu
            self.assertEqual(p["tts_device"], "")

    def test_auto_tts_uses_voxcpm_for_clone_languages(self):
        self.assertEqual(hardware.resolve(Config({"target_lang": "hi"}), _info())["tts_backend"], "voxcpm")
        self.assertEqual(hardware.resolve(Config({"target_lang": "zh"}), _info())["tts_backend"], "voxcpm")


class TestTtsEdgeVoices(unittest.TestCase):
    def test_voice_selection_by_target_language(self):
        self.assertEqual(tts_mod.edge_voices_for(Config({"target_lang": "bn"})),
                         ["bn-IN-TanishaaNeural", "bn-IN-BashkarNeural"])
        self.assertEqual(tts_mod.edge_voices_for(Config({"target_lang": "ur"})),
                         ["ur-PK-UzmaNeural", "ur-PK-AsadNeural"])      # female first, then male
        self.assertEqual(tts_mod.edge_voices_for(Config({"target_lang": "zh"}))[0], "zh-CN-XiaoxiaoNeural")
        self.assertEqual(tts_mod.edge_voices_for(Config({"target_lang": "hi"}))[0], "hi-IN-SwaraNeural")

    def test_config_override_and_fallback(self):
        cfg = Config({"target_lang": "hi", "tts": {"edge_voices_by_lang": {"hi": ["v1", "v2"]}}})
        self.assertEqual(tts_mod.edge_voices_for(cfg), ["v1", "v2"])
        cfg2 = Config({"target_lang": "xx"})
        self.assertEqual(tts_mod.edge_voices_for(cfg2), ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"])

    def _run(self, target, backend="voxcpm"):
        import wave

        seen = {}

        class FakeBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                with wave.open(str(out_path), "wb") as w:       # 0.15 s of silence, no ffmpeg call
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\x00\x00" * 2400)

        def fake_make(cfg):
            seen["backend"] = cfg.get("tts.backend")
            seen["voices"] = tts_mod.edge_voices_for(cfg)
            return FakeBackend()

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", fake_make), \
             contextlib.redirect_stdout(buf):
            out = tts_mod.run_tts(
                [{"id": 0, "speaker": "S0", "text": "হ্যালো", "translation": "হ্যালো", "flags": []}], {},
                Config({"target_lang": target, "tts": {"backend": backend}}), Path(d), Path(d) / "06_tts.json",
            )
        return seen, out, buf.getvalue()

    def test_run_tts_bengali_switches_voxcpm_to_edge(self):
        seen, out, log = self._run("bn")
        self.assertEqual(seen["backend"], "edge")
        self.assertEqual(seen["voices"][0], "bn-IN-TanishaaNeural")
        self.assertIn("not a VoxCPM2 clone language", log)
        self.assertGreater(out[0]["audio_dur"], 0)

    def test_run_tts_urdu_switches_voxcpm_to_edge(self):
        seen, out, log = self._run("ur")
        self.assertEqual(seen["backend"], "edge")
        self.assertEqual(seen["voices"], ["ur-PK-UzmaNeural", "ur-PK-AsadNeural"])
        self.assertIn("not a VoxCPM2 clone language", log)
        self.assertGreater(out[0]["audio_dur"], 0)

    def test_run_tts_without_any_voice_for_assamese_fails_closed(self):
        # no Edge voice for as/or/pa: never voice them with the Hindi fallback voices
        with self.assertRaises(ValueError) as cm:
            self._run("as")                      # voxcpm -> edge -> no Assamese Edge voice
        self.assertIn("no voice for 'as'", str(cm.exception))
        self.assertIn("maya", str(cm.exception))
        self.assertIn("mms", str(cm.exception))

    def test_run_tts_assamese_student_mode_uses_mms(self):
        seen, out, log = self._run("as", backend="mms")
        self.assertEqual(seen["backend"], "mms")
        self.assertNotIn("no MMS-TTS model", log)
        self.assertGreater(out[0]["audio_dur"], 0)

    def test_run_tts_bengali_with_maya_stays_maya(self):
        seen, out, log = self._run("bn", backend="maya")
        self.assertEqual(seen["backend"], "maya")
        self.assertNotIn("not a Maya 2 Native language", log)
        self.assertGreater(out[0]["audio_dur"], 0)

    def test_edge_voice_available(self):
        self.assertTrue(tts_mod.edge_voice_available(Config({"target_lang": "bn"}), "bn"))
        self.assertTrue(tts_mod.edge_voice_available(Config({"target_lang": "cs"}), "cs"))
        self.assertFalse(tts_mod.edge_voice_available(Config({"target_lang": "as"}), "as"))
        self.assertTrue(tts_mod.edge_voice_available(
            Config({"tts": {"edge_voices_by_lang": {"as": ["v1", "v2"]}}}), "as"))

    def test_run_tts_hindi_keeps_voxcpm(self):
        seen, _out, log = self._run("hi")
        self.assertEqual(seen["backend"], "voxcpm")
        self.assertNotIn("not a VoxCPM2 clone language", log)

    def _chain(self, tts_cfg: dict):
        """Run one line with a fake make_backend that fails for every voxcpm attempt except on the CPU."""
        import wave

        calls = []

        class FakeBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                with wave.open(str(out_path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\x00\x00" * 2400)

        def fake_make(cfg):
            calls.append((cfg.get("tts.backend"), cfg.get("tts.device")))
            if cfg.get("tts.backend") == "voxcpm" and cfg.get("tts.device") != "cpu":
                raise RuntimeError("CUDA out of memory")
            return FakeBackend()

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", fake_make), \
             contextlib.redirect_stdout(buf):
            out = tts_mod.run_tts(
                [{"id": 0, "speaker": "S0", "text": "नमस्ते", "translation": "नमस्ते", "flags": []}], {},
                Config({"target_lang": "hi", "device": "cuda", "tts": dict(tts_cfg)}),
                Path(d), Path(d) / "06_tts.json",
            )
        return calls, out, buf.getvalue()

    def test_gpu_clone_failure_retries_in_ram_before_edge(self):
        calls, out, log = self._chain({"backend": "voxcpm", "device": "cuda"})
        self.assertEqual(calls, [("voxcpm", "cuda"), ("voxcpm", "cpu")])   # GPU OOM -> CPU/RAM clone, no Edge draft
        self.assertIn("retrying on the CPU in system RAM", log)
        self.assertNotIn("falling back to edge", log)
        self.assertGreater(out[0]["audio_dur"], 0)

    def test_clone_failure_everywhere_falls_back_to_edge(self):
        # the fake fails voxcpm on GPU, then succeeds on CPU -> force the CPU attempt to fail too
        import wave

        calls = []

        class FakeBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                with wave.open(str(out_path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\x00\x00" * 2400)

        def fake_make(cfg):
            calls.append((cfg.get("tts.backend"), cfg.get("tts.device")))
            if cfg.get("tts.backend") == "voxcpm":
                raise RuntimeError("cannot load")
            return FakeBackend()

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", fake_make), \
             contextlib.redirect_stdout(buf):
            out = tts_mod.run_tts(
                [{"id": 0, "speaker": "S0", "text": "नमस्ते", "translation": "नमस्ते", "flags": []}], {},
                Config({"target_lang": "hi", "device": "cuda", "tts": {"backend": "voxcpm", "device": "cuda"}}),
                Path(d), Path(d) / "06_tts.json",
            )
        log = buf.getvalue()
        self.assertEqual(calls, [("voxcpm", "cuda"), ("voxcpm", "cpu"), ("edge", "cpu")])
        self.assertIn("CPU clone unavailable too", log)
        self.assertIn("falling back to edge draft voices", log)
        self.assertGreater(out[0]["audio_dur"], 0)

    def test_cpu_clone_opt_out_skips_the_ram_attempt(self):
        import wave

        calls = []

        class FakeBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                with wave.open(str(out_path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\x00\x00" * 2400)

        def fake_make(cfg):
            calls.append((cfg.get("tts.backend"), cfg.get("tts.device")))
            if cfg.get("tts.backend") == "voxcpm":
                raise RuntimeError("CUDA out of memory")
            return FakeBackend()

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", fake_make), \
             contextlib.redirect_stdout(buf):
            tts_mod.run_tts(
                [{"id": 0, "speaker": "S0", "text": "नमस्ते", "translation": "नमस्ते", "flags": []}], {},
                Config({"target_lang": "hi", "device": "cuda",
                        "tts": {"backend": "voxcpm", "device": "cuda", "cpu_clone": False}}),
                Path(d), Path(d) / "06_tts.json",
            )
        self.assertEqual(calls, [("voxcpm", "cuda"), ("edge", "cuda")])

    def _fake_backend(self, calls):
        import wave

        class FakeBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                calls.append(text)
                with wave.open(str(out_path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\x00\x00" * 2400)

        return FakeBackend()

    def test_line_without_translation_is_never_synthesized_in_the_source_language(self):
        # Fail-closed: a line with no dub text must not be voiced with the source text (the original
        # "same video, no change" failure class).
        calls = []
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", lambda cfg: self._fake_backend(calls)), \
             contextlib.redirect_stdout(buf):
            out = tts_mod.run_tts(
                [{"id": 0, "speaker": "S0", "text": "Merhaba", "flags": []},
                 {"id": 1, "speaker": "S0", "text": "Nasilsin", "translation": "", "flags": []},
                 {"id": 2, "speaker": "S0", "text": "Gule gule", "translation": "अलविदा", "flags": []}],
                {}, Config({"target_lang": "hi", "tts": {"backend": "voxcpm"}}),
                Path(d), Path(d) / "06_tts.json",
            )
        self.assertEqual(calls, ["अलविदा"])                       # only the translated line is voiced
        self.assertNotIn("audio_path", out[0])
        self.assertIn("missing_translation", out[0]["flags"])
        self.assertNotIn("audio_path", out[1])
        self.assertIn("empty_text", out[1]["flags"])
        self.assertGreater(out[2]["audio_dur"], 0)

    def test_cached_wav_is_reused_until_the_dub_text_changes(self):
        # --force / re-translate re-runs TTS, but the wav cache was keyed only by line id -> old audio
        # (old text / old language) was reused for the new translation.
        calls = []
        lines = [{"id": 0, "speaker": "S0", "text": "Merhaba", "translation": "नमस्ते", "flags": []}]
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", lambda cfg: self._fake_backend(calls)):
            cfg = Config({"target_lang": "hi", "tts": {"backend": "voxcpm"}})
            tts_mod.run_tts(lines, {}, cfg, Path(d), Path(d) / "06_tts.json")
            tts_mod.run_tts(lines, {}, cfg, Path(d), Path(d) / "06_tts.json")        # resume: cached
            self.assertEqual(len(calls), 1)
            changed = [dict(lines[0], translation="नमस्ते जी")]
            out = tts_mod.run_tts(changed, {}, cfg, Path(d), Path(d) / "06_tts.json")
            self.assertEqual(calls, ["नमस्ते", "नमस्ते जी"])
            self.assertGreater(out[0]["audio_dur"], 0)

    def test_unreadable_cached_wav_is_rebuilt_instead_of_crashing_the_stage(self):
        calls = []
        lines = [{"id": 0, "speaker": "S0", "text": "Merhaba", "translation": "नमस्ते", "flags": []}]
        with tempfile.TemporaryDirectory() as d:
            tts_dir = Path(d) / "tts"
            tts_dir.mkdir()
            (tts_dir / "line_0000.wav").write_bytes(b"RIFF not really a wav")     # corrupt leftover
            with mock.patch.object(tts_mod, "make_backend", lambda cfg: self._fake_backend(calls)):
                out = tts_mod.run_tts(lines, {}, Config({"target_lang": "hi", "tts": {"backend": "voxcpm"}}),
                                      Path(d), Path(d) / "06_tts.json")
        self.assertEqual(len(calls), 1)
        self.assertGreater(out[0]["audio_dur"], 0)
        self.assertNotIn("tts_failed", out[0]["flags"])

    def test_failed_synth_leaves_no_partial_wav_behind(self):
        class BadBackend:
            def synth(self, text, out_path, ref=None, speaker_index=0):
                Path(out_path).write_bytes(b"partial")          # half-written file, then the backend dies
                raise RuntimeError("CUDA out of memory")

        lines = [{"id": 0, "speaker": "S0", "text": "Merhaba", "translation": "नमस्ते", "flags": []}]
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tts_mod, "make_backend", lambda cfg: BadBackend()):
            out = tts_mod.run_tts(lines, {}, Config({"target_lang": "hi", "tts": {"backend": "voxcpm"}}),
                                  Path(d), Path(d) / "06_tts.json")
            left = list((Path(d) / "tts").glob("line_0000*"))
        self.assertIn("tts_failed", out[0]["flags"])
        self.assertNotIn("audio_path", out[0])
        self.assertEqual(left, [])

    def test_reference_clips_are_recut_when_the_input_changes(self):
        # --force with a new video in the same workdir reused refs/S0.wav cut from the OLD video.
        from duborchestra.stages import render as render_mod
        cuts = []

        def fake_cut(src, dst, start, dur, sr=16000):
            cuts.append((str(src), round(float(start), 2)))
            Path(dst).write_bytes(b"RIFF" + b"\x00" * 200)

        turns = [{"speaker": "S0", "start": 1.0, "end": 9.0}]
        lines = [{"id": 0, "speaker": "S0", "start": 1.0, "end": 4.0, "text": "a"},
                 {"id": 1, "speaker": "S0", "start": 4.0, "end": 8.0, "text": "b"}]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "in.mp4"
            src.write_bytes(b"a" * 100)
            with mock.patch.object(render_mod, "separate_stems", lambda *a, **k: {"bed": None, "vocals": None}), \
                 mock.patch.object(tts_mod, "cut_audio", fake_cut):
                refs = tts_mod.build_refs(turns, lines, Config({"tts": {}}), d / "work", src)
                tts_mod.build_refs(turns, lines, Config({"tts": {}}), d / "work", src)     # same input -> cached
                self.assertEqual(len(cuts), 1)
                src.write_bytes(b"b" * 250)                                               # input replaced
                tts_mod.build_refs(turns, lines, Config({"tts": {}}), d / "work", src)
        self.assertEqual(len(cuts), 2)
        self.assertEqual(refs["S0"]["text"], "a b")

    def test_reference_transcript_only_uses_the_turn_speakers_lines(self):
        # prompt_text must match the reference audio: another speaker's line inside the window pulls
        # the cloned voice away from the person.
        turns = [{"speaker": "S0", "start": 0.0, "end": 10.0}]
        lines = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 4.0, "text": "Merhaba"},
                 {"id": 1, "speaker": "S1", "start": 4.0, "end": 8.0, "text": "Nasilsin"},
                 {"id": 2, "speaker": "S0", "start": 8.0, "end": 10.0, "text": "Gule gule"}]
        refs = tts_mod.pick_refs(turns, lines, Config({"tts": {}}))
        self.assertEqual(refs["S0"]["text"], "Merhaba Gule gule")

    def _build_refs_with_stems(self, stems):
        from duborchestra.stages import render as render_mod
        cuts = []

        def fake_cut(src, dst, start, dur, sr=16000):
            cuts.append(str(src))
            Path(dst).write_bytes(b"RIFF" + b"\x00" * 200)

        turns = [{"speaker": "S0", "start": 1.0, "end": 9.0}]
        lines = [{"id": 0, "speaker": "S0", "start": 1.0, "end": 4.0, "text": "a"},
                 {"id": 1, "speaker": "S0", "start": 4.0, "end": 8.0, "text": "b"}]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "in.mp4"
            src.write_bytes(b"a" * 100)
            clean = d / "work" / "vocals_demucs.wav"
            clean.parent.mkdir(parents=True, exist_ok=True)
            clean.write_bytes(b"RIFF" + b"\x00" * 200)
            result = {"bed": None, "vocals": str(clean) if stems else None}
            with mock.patch.object(render_mod, "separate_stems", lambda *a, **k: result), \
                 mock.patch.object(tts_mod, "cut_audio", fake_cut):
                tts_mod.build_refs(turns, lines, Config({"tts": {}}), d / "work", src)
            return cuts, str(src), str(clean)

    def test_reference_clips_use_the_isolated_speech_when_demucs_gives_one(self):
        cuts, _raw, clean = self._build_refs_with_stems(stems=True)
        self.assertEqual(cuts, [clean])

    def test_reference_clips_fall_back_to_the_original_mix_without_isolated_speech(self):
        cuts, raw, _clean = self._build_refs_with_stems(stems=False)
        self.assertEqual(cuts, [raw])


class TestVoxCpmBackendKwargs(unittest.TestCase):
    """Regression (Kaggle log): older voxcpm builds raise TypeError
    'VoxCPM._generate() got an unexpected keyword argument seed' -> every line failed -> 0/N -> job aborted."""

    def _backend(self, fake, seeds):
        b = object.__new__(tts_mod.VoxCPMBackend)
        b.cfg = Config({"tts": {"seed": 7, "cfg_value": 2.0, "inference_timesteps": 4}})
        b.model = fake
        b.sr = 16000
        b._unsupported = set()
        b._n_lines = 0
        b._seed_everything = lambda s: seeds.append(s)
        return b

    def _synth(self, backend, td, name="line_0000.wav", ref=None):
        out = Path(td) / name
        # soundfile is an optional backend dep (installed with voxcpm, absent in the base CI install):
        # fake it like the other backend tests so this regression test needs no optional package.
        fake_sf = types.ModuleType("soundfile")
        fake_sf.write = lambda path, data, sr: Path(path).write_bytes(b"RIFF" + b"\x00" * 64)
        with mock.patch.dict(sys.modules, {"soundfile": fake_sf}):
            backend.synth("नमस्ते", out, ref)
        return out

    def test_unsupported_seed_is_dropped_once_and_rngs_seeded(self):
        import numpy as np

        class FakeModel:
            def __init__(self):
                self.calls = []

            def generate(self, **kw):
                self.calls.append(dict(kw))
                if "seed" in kw:
                    raise TypeError("VoxCPM._generate() got an unexpected keyword argument 'seed'")
                return np.zeros(1600, dtype=np.float32)

        fake, seeds = FakeModel(), []
        b = self._backend(fake, seeds)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as buf:
            out1 = self._synth(b, d, "line_0000.wav", {"audio": "refs/S0.wav", "text": "Merhaba"})
            out2 = self._synth(b, d, "line_0001.wav", {"audio": "refs/S0.wav", "text": "Merhaba"})
            sizes = (out1.stat().st_size, out2.stat().st_size)
        self.assertGreater(sizes[0], 0)
        self.assertGreater(sizes[1], 0)
        self.assertEqual(b._unsupported, {"seed"})
        self.assertEqual(len(fake.calls), 3)                      # 1 failed with seed, then 1 + 1 without
        self.assertNotIn("seed", fake.calls[1])
        self.assertEqual(fake.calls[1]["prompt_text"], "Merhaba")
        self.assertEqual(fake.calls[1]["reference_wav_path"], "refs/S0.wav")
        self.assertNotIn("seed", fake.calls[2])
        self.assertEqual(seeds, [7, 8])                           # per-line seed applied globally
        self.assertIn("does not accept 'seed'", buf.getvalue())

    def test_reference_kwarg_is_dropped_when_the_build_does_not_know_it(self):
        import numpy as np

        class FakeModel:
            def __init__(self):
                self.calls = []

            def generate(self, **kw):
                self.calls.append(dict(kw))
                if "reference_wav_path" in kw:
                    raise TypeError("VoxCPM._generate() got an unexpected keyword argument 'reference_wav_path'")
                return np.zeros(1600, dtype=np.float32)

        fake, seeds = FakeModel(), []
        b = self._backend(fake, seeds)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            out = self._synth(b, d, ref={"audio": "refs/S1.wav", "text": "Nasilsin"})
            size = out.stat().st_size
        self.assertGreater(size, 0)
        self.assertEqual(b._unsupported, {"reference_wav_path"})
        self.assertEqual(fake.calls[-1]["prompt_wav_path"], "refs/S1.wav")
        self.assertNotIn("reference_wav_path", fake.calls[-1])

    def test_prompt_pair_is_retried_without_prompt_on_other_errors(self):
        import numpy as np

        class FakeModel:
            def __init__(self):
                self.calls = []

            def generate(self, **kw):
                self.calls.append(dict(kw))
                if "prompt_text" in kw or "prompt_wav_path" in kw:
                    raise ValueError("prompt audio and prompt text do not match")
                return np.zeros(1600, dtype=np.float32)

        fake, seeds = FakeModel(), []
        b = self._backend(fake, seeds)
        with tempfile.TemporaryDirectory() as d:
            out = self._synth(b, d, ref={"audio": "refs/S2.wav", "text": "Merhaba"})
            size = out.stat().st_size
        self.assertGreater(size, 0)
        self.assertEqual(len(fake.calls), 2)
        self.assertIn("prompt_text", fake.calls[0])
        self.assertNotIn("prompt_text", fake.calls[1])
        self.assertNotIn("prompt_wav_path", fake.calls[1])
        self.assertEqual(fake.calls[1]["reference_wav_path"], "refs/S2.wav")


# --------------------------------------------------------------------------- translate (English pass)
def _items_from(prompt: str) -> list[dict]:
    return json.loads(prompt.split("Segments JSON:\n", 1)[1])


class _FakeTranslator:
    def __init__(self, fail_english=False):
        self.prompts: list[str] = []
        self.fail_english = fail_english

    def chat(self, prompt: str) -> str:
        self.prompts.append(prompt)
        english = " to English." in prompt
        if english and self.fail_english:
            return "not json at all"
        tag = "EN" if english else "HI"
        return json.dumps([{"id": it["id"], "text": f"{tag}:{it['text']}"} for it in _items_from(prompt)])


def _tlines():
    return [{"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": []},
            {"id": 1, "speaker": "S1", "start": 2.0, "end": 4.0, "text": "Nasilsin", "flags": []}]


class TestEnglishSubtitlesTranslate(unittest.TestCase):
    def _run(self, cfg, fake, sink=None):
        sink = sink if sink is not None else io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tr_mod, "make_translator", lambda c: fake), \
             contextlib.redirect_stdout(sink):
            out = tr_mod.run_translate(_tlines(), cfg, Path(d) / "05_translate.json")
            saved = json.loads((Path(d) / "05_translate.json").read_text(encoding="utf-8"))
        return out, saved

    def test_english_subtitles_add_a_second_pass(self):
        fake = _FakeTranslator()
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "subtitles": {"language": "english"},
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        out, saved = self._run(cfg, fake)
        self.assertEqual(len(fake.prompts), 2)
        self.assertIn("Turkish to Hindi.", fake.prompts[0])
        self.assertIn("Turkish to English.", fake.prompts[1])
        self.assertEqual(out[0]["translation"], "HI:Merhaba")
        self.assertEqual(out[0]["translation_en"], "EN:Merhaba")
        self.assertEqual(saved[0]["translation_en"], "EN:Merhaba")
        self.assertEqual(out[1]["translation_en"], "EN:Nasilsin")
        self.assertEqual(out[0]["flags"], [])

    def test_no_english_pass_unless_requested(self):
        fake = _FakeTranslator()
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "subtitles": {"language": "target"},
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        out, _saved = self._run(cfg, fake)
        self.assertEqual(len(fake.prompts), 1)
        self.assertNotIn("translation_en", out[0])

    def test_english_source_is_reused_without_extra_pass(self):
        fake = _FakeTranslator()
        cfg = Config({"source_lang": "en", "target_lang": "hi", "subtitles": {"language": "english"},
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        out, _saved = self._run(cfg, fake)
        self.assertEqual(len(fake.prompts), 1)
        self.assertEqual(out[0]["translation_en"], "Merhaba")
        self.assertEqual(out[0]["translation"], "HI:Merhaba")

    def test_english_dub_reuses_translation(self):
        fake = _FakeTranslator()
        cfg = Config({"source_lang": "tr", "target_lang": "en", "subtitles": {"language": "english"},
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        out, _saved = self._run(cfg, fake)
        self.assertEqual(len(fake.prompts), 1)
        self.assertEqual(out[0]["translation_en"], out[0]["translation"])

    def test_identity_backend_sets_english_text(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "subtitles": {"language": "english"},
                      "translate": {"backend": "identity"}})
        out, _saved = self._run(cfg, None)
        self.assertEqual(out[0]["translation_en"], "Merhaba")
        self.assertEqual(out[0]["translation"], "Merhaba")

    def test_failed_english_pass_falls_back_to_source_text_and_flags(self):
        fake = _FakeTranslator(fail_english=True)
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "subtitles": {"language": "english"},
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        buf = io.StringIO()
        out, _saved = self._run(cfg, fake, sink=buf)
        self.assertEqual(out[0]["translation_en"], "Merhaba")
        self.assertIn("en_translate_failed", out[0]["flags"])
        self.assertNotIn("translate_failed", out[0]["flags"])
        self.assertIn("second pass", buf.getvalue())


class _PlainOnlyTranslator:
    """Hy-MT3-style model: ignores the JSON batch prompt, answers Hy-MT3's native plain prompt."""

    def __init__(self, plain="नमस्ते दोस्त"):
        self.prompts: list[str] = []
        self.plain = plain

    def chat(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "Segments JSON:" in prompt:
            return "Here is the translation: नमस्ते"          # not a JSON array -> parse fails
        return self.plain


class TestTranslateRobustness(unittest.TestCase):
    """Regression: the dub must never silently speak the source text with a cloned voice."""

    def test_plain_text_fallback_when_model_does_not_answer_json(self):
        fake = _PlainOnlyTranslator("नमस्ते दोस्त")
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "subtitles": {"language": "none"},
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tr_mod, "make_translator", lambda c: fake), \
             contextlib.redirect_stdout(io.StringIO()):
            out = tr_mod.run_translate(_tlines(), cfg, Path(d) / "06_translate.json")
        self.assertEqual([ln["translation"] for ln in out], ["नमस्ते दोस्त", "नमस्ते दोस्त"])
        self.assertEqual(out[0]["flags"], [])
        plain_prompts = [p for p in fake.prompts if "Segments JSON:" not in p]
        self.assertEqual(len(plain_prompts), 2)
        self.assertIn("Translate the following text into Hindi.", plain_prompts[0])
        self.assertIn("Merhaba", plain_prompts[0])

    def test_main_translation_failure_raises_instead_of_dubbing_source_text(self):
        class Broken:
            def chat(self, prompt: str) -> str:
                raise RuntimeError("llama_decode failed")

        cfg = Config({"source_lang": "tr", "target_lang": "hi", "translate": {"backend": "llama_cpp"}})
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tr_mod, "make_translator", lambda c: Broken()), \
             contextlib.redirect_stdout(buf):
            with self.assertRaises(RuntimeError) as cm:
                tr_mod.run_translate(_tlines(), cfg, Path(d) / "06_translate.json")
        self.assertIn("translation failed for 2/2 line(s)", str(cm.exception))
        self.assertIn("refusing to dub untranslated text", str(cm.exception))
        self.assertIn("[translate] line 0 failed", buf.getvalue())

    def test_clean_reply_strips_fences_prefix_and_quotes(self):
        self.assertEqual(tr_mod.clean_reply("```\nनमस्ते\n```"), "नमस्ते")
        self.assertEqual(tr_mod.clean_reply('Translation: "नमस्ते"'), "नमस्ते")
        self.assertEqual(tr_mod.clean_reply("  नमस्ते   दोस्त \n"), "नमस्ते दोस्त")

    def test_translation_identical_to_source_is_flagged(self):
        class Echo:
            def chat(self, prompt: str) -> str:
                return json.dumps([{"id": it["id"], "text": it["text"]} for it in _items_from(prompt)])

        cfg = Config({"source_lang": "tr", "target_lang": "hi",
                      "translate": {"backend": "llama_cpp", "style": "literal"}})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tr_mod, "make_translator", lambda c: Echo()):
            out = tr_mod.run_translate(_tlines(), cfg, Path(d) / "06_translate.json")
        self.assertEqual([ln["flags"] for ln in out], [["same_as_source"], ["same_as_source"]])

    def test_llama_chat_falls_back_to_plain_completion(self):
        calls = {"chat": 0, "raw": 0}

        class FakeLLM:
            def create_chat_completion(self, **kw):
                calls["chat"] += 1
                raise RuntimeError("This model does not support chat completions")

            def __call__(self, prompt, **kw):
                calls["raw"] += 1
                return {"choices": [{"text": " नमस्ते "}]}

        t = object.__new__(tr_mod.LlamaCppTranslator)
        t.cfg = Config({"translate": {"backend": "llama_cpp"}})
        t.llm = FakeLLM()
        t._raw = False
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(t.chat("prompt one"), " नमस्ते ")
            self.assertEqual(t.chat("prompt two"), " नमस्ते ")
        self.assertEqual(calls, {"chat": 1, "raw": 2})          # chat tried once, then plain forever
        self.assertIn("plain text", buf.getvalue())

    def test_llama_chat_prefers_chat_completion(self):
        class FakeLLM:
            def create_chat_completion(self, **kw):
                return {"choices": [{"message": {"content": "नमस्ते"}}]}

            def __call__(self, prompt, **kw):
                raise AssertionError("plain completion used although chat works")

        t = object.__new__(tr_mod.LlamaCppTranslator)
        t.cfg = Config({"translate": {"backend": "llama_cpp"}})
        t.llm = FakeLLM()
        t._raw = False
        self.assertEqual(t.chat("x"), "नमस्ते")


class TestPipelineGates(unittest.TestCase):
    """Fail-closed gates: a job must stop loudly instead of shipping an undubbed video."""

    def _pipe(self, d, cfg):
        from duborchestra import pipeline as pl
        p = object.__new__(pl.Pipeline)
        p.cfg = cfg
        p.workdir = Path(d)
        p.log = lambda m: None
        p.speaker_bank = None
        return p

    def test_same_source_and_target_language_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._pipe(d, Config({"source_lang": "hi", "target_lang": "hi"}))
            with self.assertRaises(RuntimeError) as cm:
                p._stage_translate()
        self.assertIn("nothing to translate", str(cm.exception))

    def test_tts_stage_refuses_zero_synthesized_lines(self):
        from duborchestra import pipeline as pl
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d)
            save_json(wd / "01_extract.json", {"input": "x.mp4", "meta": {"duration": 1.0}, "source_wav": "s.wav"})
            save_json(wd / "04_diarize.json", {"turns": []})
            save_json(wd / "06_translate.json", [{
                "id": 0, "speaker": "S0", "start": 0.0, "end": 1.0, "text": "Merhaba",
                "translation": "नमस्ते", "flags": ["tts_failed"],
            }])
            p = self._pipe(d, Config({"target_lang": "hi", "tts": {"backend": "voxcpm"}}))
            fake_out = [{
                "id": 0, "speaker": "S0", "start": 0.0, "end": 1.0, "text": "Merhaba",
                "translation": "नमस्ते", "flags": ["tts_failed"],
            }]
            with mock.patch.object(pl.tts, "build_refs", lambda *a, **k: {}), \
                 mock.patch.object(pl.tts, "run_tts", lambda *a, **k: fake_out):
                with self.assertRaises(RuntimeError) as cm:
                    p._stage_tts()
        self.assertIn("no speech was synthesized", str(cm.exception))

    def test_render_refuses_a_timeline_without_dubbed_audio(self):
        tl = _timeline()
        for ln in tl["lines"]:
            ln.pop("audio_path", None)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError) as cm:
                render_mod.run_render("in.mp4", {"width": 1920, "height": 1080}, tl,
                                      Config({"render": {"bed": "none"}}), Path(d) / "out", Path(d))
        self.assertIn("refusing to write a video", str(cm.exception))

    def test_render_report_carries_qa_summary(self):
        tl = _timeline()
        tl["lines"][1]["flags"] = ["tts_failed"]
        tl["lines"][1].pop("audio_path")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def fake_audio(*a, **k):
                info = k.get("info")
                if info is not None:
                    info.update({"bed": "separated", "bed_requested": "separated", "bed_fallback": False,
                                 "dubbed_lines": 1})
                return d / "a.wav"

            with mock.patch.object(render_mod, "retime_video", lambda *a, **k: d / "v.mp4"), \
                 mock.patch.object(render_mod, "build_audio", fake_audio), \
                 mock.patch.object(render_mod, "mux", lambda v, a, f: Path(f).write_bytes(b"m")), \
                 mock.patch.object(render_mod, "probe", lambda p: {"duration": 4.0}):
                out = render_mod.run_render("in.mp4", {"width": 1920, "height": 1080}, tl,
                                            Config({"subtitles": {"language": "none"}, "render": {"bed": "separated"}}),
                                            d / "out", d)
            qa = json.loads((d / "out" / "timing_report.json").read_text(encoding="utf-8"))["qa"]
        self.assertEqual(qa["lines"], 2)
        self.assertEqual(qa["dubbed_lines"], 1)
        self.assertEqual(qa["silent_lines"], 1)
        self.assertEqual(qa["tts_failed"], 1)
        self.assertEqual(qa["bed"], "separated")
        self.assertFalse(qa["ok"])
        self.assertTrue(any("silent gaps" in w for w in qa["warnings"]))
        self.assertEqual(out["report"]["qa"], qa)

    def test_render_qa_counts_same_as_source_and_translate_failed(self):
        tl = _timeline()
        tl["lines"][0]["flags"] = ["over_budget", "same_as_source"]
        tl["lines"][1]["flags"] = ["translate_failed"]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def fake_audio(*a, **k):
                info = k.get("info")
                if info is not None:
                    info.update({"bed": "separated", "bed_requested": "separated", "bed_fallback": False,
                                 "dubbed_lines": 2})
                return d / "a.wav"

            with mock.patch.object(render_mod, "retime_video", lambda *a, **k: d / "v.mp4"), \
                 mock.patch.object(render_mod, "build_audio", fake_audio), \
                 mock.patch.object(render_mod, "mux", lambda v, a, f: Path(f).write_bytes(b"m")), \
                 mock.patch.object(render_mod, "probe", lambda p: {"duration": 4.0}):
                out = render_mod.run_render("in.mp4", {"width": 1920, "height": 1080}, tl,
                                            Config({"subtitles": {"language": "none"}, "render": {"bed": "separated"}}),
                                            d / "out", d)
            qa = json.loads((d / "out" / "timing_report.json").read_text(encoding="utf-8"))["qa"]
        self.assertEqual(qa["same_as_source"], 1)
        self.assertEqual(qa["translate_failed"], 1)
        self.assertFalse(qa["ok"])
        self.assertTrue(any("identical to the source" in w for w in qa["warnings"]))
        self.assertTrue(any("source-language text" in w for w in qa["warnings"]))
        self.assertEqual(out["report"]["qa"]["same_as_source"], 1)

    def test_render_qa_warns_when_the_video_is_not_as_long_as_the_dub_timeline(self):
        # Kaggle log: retimed video 36.47 s vs dub timeline 42.95 s (slowed shot was truncated) ->
        # A/V drift and the dub tail cut off by mux -shortest. The QA block must say so.
        tl = _timeline()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def fake_audio(*a, **k):
                info = k.get("info")
                if info is not None:
                    info.update({"bed": "none", "bed_requested": "none", "bed_fallback": False, "dubbed_lines": 2})
                return d / "a.wav"

            with mock.patch.object(render_mod, "retime_video", lambda *a, **k: d / "v.mp4"), \
                 mock.patch.object(render_mod, "build_audio", fake_audio), \
                 mock.patch.object(render_mod, "mux", lambda v, a, f: Path(f).write_bytes(b"m")), \
                 mock.patch.object(render_mod, "probe", lambda p: {"duration": 2.0}):
                out = render_mod.run_render("in.mp4", {"width": 1920, "height": 1080}, tl,
                                            Config({"subtitles": {"language": "none"}, "render": {"bed": "none"}}),
                                            d / "out", d)
        qa = out["report"]["qa"]
        self.assertFalse(qa["ok"])
        self.assertTrue(any("out of sync" in w and "4.00s" in w for w in qa["warnings"]))
        self.assertEqual(out["report"]["final_duration"], 2.0)


# --------------------------------------------------------------------------- subtitles + render modes
def _timeline():
    lines = [
        {"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "new_start": 0.0, "new_end": 2.0,
         "text": "Merhaba", "translation": "नमस्ते", "translation_en": "Hello", "flags": [],
         "audio_path": "line_0000.wav", "audio_dur": 2.0},
        {"id": 1, "speaker": "S1", "start": 2.0, "end": 4.0, "new_start": 2.0, "new_end": 4.0,
         "text": "Nasilsin", "translation": "कैसे हो", "translation_en": "How are you", "flags": [],
         "audio_path": "line_0001.wav", "audio_dur": 2.0},
    ]
    return {"lines": lines, "shots": [{"start": 0.0, "end": 4.0, "speed": 1.0}], "total_orig": 4.0,
            "total_new": 4.0, "summary": {"lines": 2, "needs_review": 0}}


class TestSubtitleSelection(unittest.TestCase):
    def test_english_pick(self):
        from duborchestra.utils.ass import subtitle_lines
        tl = _timeline()["lines"]
        self.assertEqual([s["text"] for s in subtitle_lines(tl, "english")], ["Hello", "How are you"])
        self.assertEqual([s["text"] for s in subtitle_lines(tl, "target")], ["नमस्ते", "कैसे हो"])
        self.assertEqual([s["text"] for s in subtitle_lines(tl, "source")], ["Merhaba", "Nasilsin"])

    def test_english_has_no_fallback_to_dub_text(self):
        from duborchestra.utils.ass import subtitle_lines
        tl = [{"new_start": 0.0, "new_end": 1.0, "text": "Merhaba", "translation": "नमस्ते"}]
        self.assertEqual(subtitle_lines(tl, "english"), [])


class TestRenderSubtitleModes(unittest.TestCase):
    def _render(self, cfg, tl=None, meta=None):
        tl = tl or _timeline()
        meta = meta or {"width": 1920, "height": 1080}
        calls = {"burn": 0}

        def fake_mux(_v, _a, final):
            Path(final).write_bytes(b"muxed")

        def fake_burn(final, ass_name, burned, cwd=None, crf=18, preset="fast"):
            calls["burn"] += 1
            calls["ass"] = (Path(cwd) / ass_name).read_text(encoding="utf-8")
            Path(burned).write_bytes(b"burned")

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with mock.patch.object(render_mod, "retime_video", lambda *a, **k: d / "v.mp4"), \
                 mock.patch.object(render_mod, "build_audio", lambda *a, **k: d / "a.wav"), \
                 mock.patch.object(render_mod, "mux", fake_mux), \
                 mock.patch.object(render_mod, "burn_subtitles", fake_burn), \
                 mock.patch.object(render_mod, "probe", lambda p: {"duration": 4.0}):
                out = render_mod.run_render("in.mp4", meta, tl, cfg, d / "out", d)
            srt = Path(out["srt"]).read_text(encoding="utf-8")
            final = Path(out["final"]).read_bytes()
            ass_exists = (d / "out" / "dub.ass").exists()
        return out["report"]["subtitles"], srt, final, calls, ass_exists

    @staticmethod
    def _style(ass_text):
        for row in ass_text.splitlines():
            if row.startswith("Style: "):
                return row[len("Style: "):].split(",")
        raise AssertionError("no Style line in ASS")

    def test_srt_file_mode_does_not_burn(self):
        cfg = Config({"subtitles": {"language": "english", "burn": False}})
        info, srt, final, calls, ass_exists = self._render(cfg)
        self.assertEqual(info, {"language": "english", "burned": False, "mode": "file", "lines": 2})
        self.assertEqual(calls["burn"], 0)
        self.assertFalse(ass_exists)
        self.assertEqual(final, b"muxed")
        self.assertIn("Hello", srt)
        self.assertIn("How are you", srt)
        self.assertNotIn("नमस्ते", srt)

    def test_burn_mode_burns_chosen_language(self):
        cfg = Config({"subtitles": {"language": "english", "burn": True}})
        info, srt, final, calls, ass_exists = self._render(cfg)
        self.assertEqual(info, {"language": "english", "burned": True, "mode": "burn", "lines": 2})
        self.assertEqual(calls["burn"], 1)
        self.assertTrue(ass_exists)
        self.assertEqual(final, b"burned")
        self.assertIn("Hello", calls["ass"])
        self.assertIn("Hello", srt)                  # the delivered .srt matches the burned text

    def test_none_keeps_default_dub_srt_and_no_burn(self):
        cfg = Config({"subtitles": {"language": "none", "burn": True}})
        info, srt, final, calls, ass_exists = self._render(cfg)
        self.assertEqual(info, {"language": "none", "burned": False, "mode": "off", "lines": 0})
        self.assertEqual(calls["burn"], 0)
        self.assertFalse(ass_exists)
        self.assertEqual(final, b"muxed")
        self.assertIn("नमस्ते", srt)                  # default SRT = dub language, every line

    def test_off_alias_is_none(self):
        cfg = Config({"subtitles": {"language": "off", "burn": True}})
        info, _srt, _final, _calls, _ass = self._render(cfg)
        self.assertEqual((info["language"], info["mode"]), ("none", "off"))

    def test_burn_places_subtitles_at_three_quarter_by_default(self):
        cfg = Config({"subtitles": {"language": "english", "burn": True}})
        _info, _srt, _final, calls, _ass = self._render(cfg, meta={"width": 1080, "height": 1920})
        f = self._style(calls["ass"])
        self.assertIn("PlayResY: 1920", calls["ass"])
        self.assertEqual(f[18], "2")                     # bottom-centre anchor
        self.assertEqual(f[21], "480")                   # 25% of 1920 from the bottom -> 3/4 line (y = 1440)

    def test_burn_three_quarter_on_landscape(self):
        cfg = Config({"subtitles": {"language": "english", "burn": True}})
        _info, _srt, _final, calls, _ass = self._render(cfg)
        f = self._style(calls["ass"])
        self.assertEqual(f[18], "2")
        self.assertEqual(f[21], "270")                   # 1080 - 270 = 810 = 3/4 of 1080

    def test_burn_position_bottom_keeps_margin_v(self):
        cfg = Config({"subtitles": {"language": "english", "burn": True, "position": "bottom", "margin_v": 60}})
        _info, _srt, _final, calls, _ass = self._render(cfg)
        f = self._style(calls["ass"])
        self.assertEqual((f[18], f[21]), ("2", "60"))

    def test_burn_position_middle_and_top(self):
        cfg = Config({"subtitles": {"language": "english", "burn": True, "position": "middle"}})
        _info, _srt, _final, calls, _ass = self._render(cfg)
        f = self._style(calls["ass"])
        self.assertEqual((f[18], f[21]), ("5", "0"))
        cfg = Config({"subtitles": {"language": "english", "burn": True, "position": "top", "margin_v": 40}})
        _info, _srt, _final, calls, _ass = self._render(cfg)
        f = self._style(calls["ass"])
        self.assertEqual((f[18], f[21]), ("8", "40"))

    def test_burn_position_fraction(self):
        cfg = Config({"subtitles": {"language": "english", "burn": True, "position": 0.6}})
        _info, _srt, _final, calls, _ass = self._render(cfg, meta={"width": 1080, "height": 1920})
        f = self._style(calls["ass"])
        self.assertEqual((f[18], f[21]), ("2", "768"))   # 1920 * (1 - 0.6)


class TestSubtitlePlacement(unittest.TestCase):
    def test_three_quarter_is_default_on_vertical_reels(self):
        from duborchestra.utils.ass import subtitle_placement
        align, mv = subtitle_placement("three_quarter", width=1080, height=1920)
        self.assertEqual((align, mv), (2, 480))
        self.assertEqual(1920 - mv, int(round(1920 * 0.75)))   # text block bottom edge on the 3/4 line

    def test_three_quarter_on_landscape_and_720p(self):
        from duborchestra.utils.ass import subtitle_placement
        self.assertEqual(subtitle_placement("three_quarter", width=1920, height=1080), (2, 270))
        self.assertEqual(subtitle_placement("three_quarter", width=720, height=1280), (2, 320))
        self.assertEqual(subtitle_placement(None, width=1080, height=1920), (2, 480))   # None -> default

    def test_named_positions(self):
        from duborchestra.utils.ass import subtitle_placement
        self.assertEqual(subtitle_placement("bottom", width=1920, height=1080, margin_v=48, scale=1.0), (2, 48))
        self.assertEqual(subtitle_placement("bottom", width=1280, height=720, margin_v=48, scale=720 / 1080), (2, 32))
        self.assertEqual(subtitle_placement("top", width=1080, height=1920, margin_v=48, scale=1.0), (8, 48))
        self.assertEqual(subtitle_placement("middle", width=1080, height=1920), (5, 0))

    def test_aliases_and_fractions(self):
        from duborchestra.utils.ass import subtitle_placement
        for alias in ("3/4", "lower", "three-quarter", "REEL"):
            self.assertEqual(subtitle_placement(alias, width=1080, height=1920), (2, 480))
        self.assertEqual(subtitle_placement("0.6", width=1080, height=1920), (2, 768))
        self.assertEqual(subtitle_placement(0.75, width=1080, height=1920), (2, 480))
        self.assertEqual(subtitle_placement("75%", width=1080, height=1920), (2, 480))
        self.assertEqual(subtitle_placement("90", width=1080, height=1920), (2, 192))   # bare 90 -> 90%
        self.assertEqual(subtitle_placement("nonsense", width=1080, height=1920), (2, 480))  # typo -> default

    def test_write_ass_alignment_param(self):
        from duborchestra.utils.ass import write_ass
        with tempfile.TemporaryDirectory() as d:
            p = write_ass([{"start": 0.0, "end": 1.0, "text": "hi"}], Path(d) / "m.ass",
                          width=1080, height=1920, margin_v=480, alignment=5)
            style = [r for r in p.read_text(encoding="utf-8").splitlines() if r.startswith("Style: ")][0]
            self.assertIn(",1,3.0,2.0,5,40,40,480,1", style)


# --------------------------------------------------------------------------- UI wiring
class _FakeGr:
    class Error(Exception):
        pass

    @staticmethod
    def update(**kw):
        return dict(kw)


JOB_SCRIPT = (
    "import json, sys, yaml\n"
    "from pathlib import Path\n"
    "cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
    "out = Path(cfg['workdir']) / '09_render'\n"
    "out.mkdir(parents=True, exist_ok=True)\n"
    "print('[1/9] run extract')\n"
    "print('[9/9] run render')\n"
    "(out / 'final.mp4').write_bytes(b'x')\n"
    "(out / 'dub.srt').write_text('1\\n00:00:00,000 --> 00:00:01,000\\nHello\\n', encoding='utf-8')\n"
    "(out / 'timing_report.json').write_text(json.dumps({'summary': {'lines': 1, 'needs_review': 0}}), encoding='utf-8')\n"
)


class TestUiSubtitleOptions(unittest.TestCase):
    def test_subtitle_dropdown_order_and_values(self):
        self.assertEqual(list(ui_app.SUB_LANG_MAP), ["None", "English", "Original language", "Dub language"])
        self.assertEqual(list(ui_app.SUB_LANG_MAP.values()), ["none", "english", "source", "target"])
        self.assertEqual(ui_app.SUB_LANG_REVERSE["english"], "English")

    def test_grey_out_only_when_none(self):
        self.assertFalse(ui_app.subtitle_options_enabled("None"))
        for label in ("English", "Original language", "Dub language"):
            self.assertTrue(ui_app.subtitle_options_enabled(label))

    def _job(self, opts, cfg_extra=None):
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "in.mp4"
            video.write_bytes(b"x")
            cfg = Config({"workdir": td, **(cfg_extra or {})})
            frames = []
            with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(Path(td) / "Downloads")}), \
                    mock.patch.object(ui_app, "_job_command",
                                      lambda cfg_path, input_path: [sys.executable, "-c", JOB_SCRIPT, str(cfg_path)]):
                for fr in ui_app.job_stream(_FakeGr, cfg, str(video), "Auto (detect language)", "hi - Hindi", opts):
                    frames.append(fr)
            job_cfg = yaml.safe_load(next(Path(td).glob("job_*/job_config.yaml")).read_text(encoding="utf-8"))
        return frames, job_cfg

    def test_job_stream_maps_english_srt_file(self):
        frames, job_cfg = self._job({"subs_lang": "english", "srt_file": True})
        self.assertEqual(job_cfg["subtitles"]["language"], "english")
        self.assertIs(job_cfg["subtitles"]["burn"], False)         # SRT file ON -> not burned in
        self.assertEqual(len(frames[-1]), 6)
        console = frames[0][0]["value"]
        self.assertIn("--subtitles english --srt-file", console)
        self.assertIn("Done", frames[-1][1])
        self.assertIn("dub.srt", frames[-1][3])

    def test_job_stream_maps_burn_mode(self):
        frames, job_cfg = self._job({"subs_lang": "target", "srt_file": False})
        self.assertEqual(job_cfg["subtitles"]["language"], "target")
        self.assertIs(job_cfg["subtitles"]["burn"], True)          # SRT file OFF -> burned in
        console = frames[0][0]["value"]
        self.assertIn("--subtitles target", console)
        self.assertNotIn("--srt-file", console)

    def test_job_stream_defaults_and_invalid_language(self):
        _frames, job_cfg = self._job({})
        self.assertEqual(job_cfg["subtitles"]["language"], "none")
        self.assertIs(job_cfg["subtitles"]["burn"], True)
        _frames, job_cfg = self._job({"subs_lang": "klingon", "srt_file": True})
        self.assertEqual(job_cfg["subtitles"]["language"], "none")
        self.assertIs(job_cfg["subtitles"]["burn"], False)

    def test_job_stream_maps_subtitle_position(self):
        self.assertEqual(list(ui_app.SUB_POSITIONS.values()), ["three_quarter", "bottom", "middle", "top"])
        self.assertEqual(ui_app.SUB_POSITIONS["3/4 height (reels)"], "three_quarter")
        _frames, job_cfg = self._job({})
        self.assertEqual(job_cfg["subtitles"]["position"], "three_quarter")   # default: 3/4 height
        _frames, job_cfg = self._job({"subs_position": "middle"})
        self.assertEqual(job_cfg["subtitles"]["position"], "middle")
        _frames, job_cfg = self._job({"subs_position": "bogus"})
        self.assertEqual(job_cfg["subtitles"]["position"], "three_quarter")

    def test_job_stream_maps_lipsync_toggle(self):
        _frames, job_cfg = self._job({})
        self.assertIs(job_cfg["lipsync"]["enabled"], False)     # off by default
        frames, job_cfg = self._job({"lipsync": True})
        self.assertIs(job_cfg["lipsync"]["enabled"], True)
        self.assertIn("--lipsync", frames[0][0]["value"])

    def test_job_stream_maps_translation_style_and_brief(self):
        self.assertEqual(list(ui_app.TR_STYLES.values()), ["natural", "literal"])
        _frames, job_cfg = self._job({})
        self.assertEqual(job_cfg["translate"]["style"], "natural")     # default: dubbing adaptation pass
        _frames, job_cfg = self._job({"tr_style": "literal", "tr_brief": "tech podcast, casual Hinglish"})
        self.assertEqual(job_cfg["translate"]["style"], "literal")
        self.assertEqual(job_cfg["translate"]["brief"], "tech podcast, casual Hinglish")
        _frames, job_cfg = self._job({"tr_style": "bogus"})
        self.assertEqual(job_cfg["translate"]["style"], "natural")

    def test_job_stream_sets_dub_language_from_label(self):
        # Bengali and Urdu are valid dub targets (draft voices) and must reach the job config.
        for code in ("bn", "ur"):
            with tempfile.TemporaryDirectory() as td:
                video = Path(td) / "in.mp4"
                video.write_bytes(b"x")
                cfg = Config({"workdir": td})
                with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(Path(td) / "Downloads")}), \
                        mock.patch.object(ui_app, "_job_command",
                                          lambda cfg_path, input_path: [sys.executable, "-c", JOB_SCRIPT, str(cfg_path)]):
                    list(ui_app.job_stream(_FakeGr, cfg, str(video), "tr - Turkish", dub_label(code), {}))
                job_cfg = yaml.safe_load(next(Path(td).glob("job_*/job_config.yaml")).read_text(encoding="utf-8"))
            self.assertEqual(job_cfg["target_lang"], code)
            self.assertEqual(job_cfg["source_lang"], "tr")

    def test_job_stream_copies_results_to_downloads(self):
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "in.mp4"
            video.write_bytes(b"x")
            cfg = Config({"workdir": td})
            dl = Path(td) / "Downloads"
            with mock.patch.dict(os.environ, {"DUBORCHESTRA_DOWNLOADS_DIR": str(dl)}), \
                    mock.patch.object(ui_app, "_job_command",
                                      lambda cfg_path, input_path: [sys.executable, "-c", JOB_SCRIPT, str(cfg_path)]):
                frames = list(ui_app.job_stream(_FakeGr, cfg, str(video), "Auto (detect language)", "hi - Hindi", {}))
            job_name = next(Path(td).glob("job_*")).name
            dest = dl / ui_app.DOWNLOADS_SUBDIR / job_name
            self.assertEqual((dest / "final.mp4").read_bytes(), b"x")
            self.assertIn("Hello", (dest / "dub.srt").read_text(encoding="utf-8"))
            self.assertTrue((dest / "timing_report.json").is_file())
            self.assertIn(str(dest), frames[-1][1])                 # status line names the Downloads folder
            self.assertIn("saved to Downloads", frames[-1][0]["value"])   # console line
            # a new job clears the previous result (so a failed run never re-downloads an old video)
            self.assertIsNone(frames[0][2]["value"])
            self.assertIs(frames[0][5]["visible"], False)


class TestCliRunFlags(unittest.TestCase):
    """The UI console prints `duborchestra run ... --subtitles english --srt-file`; those flags are real."""

    def test_parser_defaults(self):
        args = cli.build_parser().parse_args(["run", "-i", "x.mp4"])
        self.assertIsNone(args.subtitles)
        self.assertIsNone(args.target)
        self.assertFalse(args.srt_file)
        self.assertFalse(args.remove_bg)

    def test_overrides_applied_to_config(self):
        args = cli.build_parser().parse_args([
            "run", "-i", "x.mp4", "--source", "tr", "--target", "bn", "--remove-bg",
            "--subtitles", "english", "--srt-file",
        ])
        cfg = Config()
        cli._apply_run_overrides(cfg, args)
        self.assertEqual((cfg.get("source_lang"), cfg.get("target_lang")), ("tr", "bn"))
        self.assertEqual(cfg.get("render.bed"), "none")
        self.assertEqual(cfg.get("subtitles.language"), "english")
        self.assertIs(cfg.get("subtitles.burn"), False)

    def test_without_flags_config_untouched(self):
        args = cli.build_parser().parse_args(["run", "-i", "x.mp4"])
        cfg = Config({"source_lang": "auto", "target_lang": "hi"})
        cli._apply_run_overrides(cfg, args)
        self.assertEqual(cfg.get("subtitles.language"), "none")
        self.assertIs(cfg.get("subtitles.burn"), True)
        self.assertEqual(cfg.get("render.bed"), "separated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
