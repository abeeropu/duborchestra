"""Dubbing-grade translation (translate.style: natural): draft pass + adaptation pass.

The adaptation pass is what turns a literal, "Google Translate"-sounding draft into a line that
sounds originally said in the dub language while keeping the meaning and feeling of the source.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from duborchestra.config import Config
from duborchestra.stages import translate as tr_mod
from duborchestra.stages.translate import (
    _adapt_into,
    _translate_into,
    adapt_enabled,
    build_adapt_line_prompt,
    build_adapt_prompt,
    build_prompt,
    run_translate,
)

ADAPT_MARK = "You are a native"


def _items_from(prompt: str) -> list[dict]:
    return json.loads(prompt.split("Segments JSON:\n", 1)[1])


def _lines():
    return [{"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [], "max_chars": 40},
            {"id": 1, "speaker": "S1", "start": 2.0, "end": 4.0, "text": "Nasilsin", "flags": [], "max_chars": 40}]


class _DubbingFake:
    """Draft prompt -> "D:<source>", adaptation prompt -> "N:<draft>", English pass -> "EN:<source>"."""

    def __init__(self, adapt_text=None, shrink_text=None, fail_adapt=False):
        self.prompts: list[str] = []
        self.adapt_text = adapt_text
        self.shrink_text = shrink_text
        self.fail_adapt = fail_adapt

    def chat(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt.startswith(ADAPT_MARK):
            if self.fail_adapt:
                raise RuntimeError("adaptation blew up")
            return json.dumps([{"id": it["id"], "text": self._adapt(it)} for it in _items_from(prompt)])
        if "too long for its time slot" in prompt:
            return self.shrink_text if self.shrink_text is not None else prompt.split("Draft (")[1].split(")")[0][:4]
        if "Turkish to English" in prompt:
            return json.dumps([{"id": it["id"], "text": "EN:" + it["text"]} for it in _items_from(prompt)])
        return json.dumps([{"id": it["id"], "text": "D:" + it["text"]} for it in _items_from(prompt)])

    def _adapt(self, item: dict) -> str:
        if self.adapt_text is not None:
            return self.adapt_text
        return "N:" + str(item["draft"])


class _Runner(unittest.TestCase):
    def _run(self, cfg, fake, lines=None):
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tr_mod, "make_translator", lambda c: fake), \
             contextlib.redirect_stdout(buf):
            out = tr_mod.run_translate(lines or _lines(), cfg, Path(d) / "06_translate.json")
        return out, buf.getvalue()


class TestDubbingAdaptationPass(_Runner):
    def test_natural_style_is_the_default_and_runs_draft_then_adaptation(self):
        self.assertTrue(adapt_enabled(Config({"source_lang": "tr", "target_lang": "hi"})))
        fake = _DubbingFake()
        out, log = self._run(Config({"source_lang": "tr", "target_lang": "hi"}), fake)
        self.assertEqual(len(fake.prompts), 2)                          # one draft batch + one adaptation batch
        self.assertIn("senior dubbing translator", fake.prompts[0])
        self.assertTrue(fake.prompts[1].startswith(ADAPT_MARK))
        self.assertIn("native Hindi dubbing scriptwriter", fake.prompts[1])
        self.assertIn("dubbing adaptation pass", log)
        # the adaptation prompt carries BOTH the source line and the draft translation of every line
        adapt_items = _items_from(fake.prompts[1])
        self.assertEqual([(it["source"], it["draft"]) for it in adapt_items],
                         [("Merhaba", "D:Merhaba"), ("Nasilsin", "D:Nasilsin")])
        self.assertEqual([ln["translation"] for ln in out], ["N:D:Merhaba", "N:D:Nasilsin"])
        self.assertEqual(out[0]["flags"], [])

    def test_literal_style_skips_the_adaptation_pass(self):
        self.assertFalse(adapt_enabled(Config({"translate": {"style": "literal"}})))
        fake = _DubbingFake()
        out, log = self._run(Config({"source_lang": "tr", "target_lang": "hi", "translate": {"style": "literal"}}), fake)
        self.assertEqual(len(fake.prompts), 1)
        self.assertEqual([ln["translation"] for ln in out], ["D:Merhaba", "D:Nasilsin"])
        self.assertNotIn("dubbing adaptation pass", log)

    def test_draft_prompt_asks_for_meaning_feeling_and_natural_speech(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi"})
        p = build_prompt([{"id": 0, "start": 0.0, "end": 2.0, "text": "Merhaba"}], cfg)
        self.assertIn("Translate the meaning, feeling and intent", p)
        self.assertIn("never word for word", p)
        self.assertIn("closest natural Hindi equivalent", p)
        self.assertIn("everyday spoken Hindi", p)
        # the old tests' anchors stay: source->target phrase, max_chars, the line text
        self.assertIn("Turkish to Hindi", p)
        self.assertIn("max_chars", p)
        self.assertIn("Merhaba", p)

    def test_brief_and_speaker_style_reach_both_passes(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi",
                      "translate": {"brief": "tech podcast, two friends, casual Hinglish, funny",
                                    "speaker_style": {"S0": "female host, playful, uses 'yaar'",
                                                      "S1": "male guest, polite, uses 'aap'"}}})
        draft = build_prompt(_lines(), cfg)
        adapt = build_adapt_prompt([dict(ln, translation="D:" + ln["text"]) for ln in _lines()], cfg)
        for p in (draft, adapt):
            self.assertIn("tech podcast, two friends, casual Hinglish, funny", p)
            self.assertIn("Speaker styles", p)
            self.assertIn("S0 = female host, playful, uses 'yaar'", p)
            self.assertIn("S1 = male guest, polite, uses 'aap'", p)
        # defaults: neither block appears
        bare = build_prompt(_lines(), Config({"source_lang": "tr", "target_lang": "hi"}))
        self.assertNotIn("Dubbing brief", bare)
        self.assertNotIn("Speaker styles", bare)

    def test_adapt_prompt_carries_gender_glossary_context_and_budget(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi",
                      "translate": {"glossary": {"Kanal": "Kanal"}, "keep_latin": "brand names",
                                    "speaker_genders": {"S0": "female", "S1": "male"}}})
        batch = [dict(ln, translation="D:" + ln["text"]) for ln in _lines()]
        p = build_adapt_prompt(batch, cfg, {"before": "Önceki", "after": "Sonraki"})
        self.assertIn("Speaker genders: S0 = female, S1 = male", p)
        self.assertIn("grammatical gender", p)
        self.assertIn("Glossary (use exactly):", p)
        self.assertIn("Kanal", p)
        self.assertIn("Keep these in Latin script", p)
        self.assertIn("Context for meaning only", p)
        self.assertIn("before: Önceki", p)
        self.assertIn("after: Sonraki", p)
        self.assertIn("max_chars", p)
        self.assertIn('"speaker": "S0"', p)
        self.assertIn("Do not merge, split, drop or reorder segments.", p)
        # defaults: no gender / speaker field / context
        bare = build_adapt_prompt(batch, Config({"source_lang": "tr", "target_lang": "hi"}))
        self.assertNotIn("Speaker genders", bare)
        self.assertNotIn('"speaker"', bare)
        self.assertNotIn("Context for meaning only", bare)

    def test_adaptation_failure_keeps_the_draft_translation(self):
        fake = _DubbingFake(fail_adapt=True)
        out, _log = self._run(Config({"source_lang": "tr", "target_lang": "hi"}), fake)
        self.assertEqual([ln["translation"] for ln in out], ["D:Merhaba", "D:Nasilsin"])
        self.assertEqual(out[0]["flags"], [])
        # batch attempt + 2 single-line JSON retries + 2 plain single-line prompts
        self.assertEqual(sum(1 for p in fake.prompts if p.startswith(ADAPT_MARK)), 3)

    def test_adaptation_falls_back_to_plain_single_line_prompt(self):
        class _PlainAdapt(_DubbingFake):
            def chat(self, prompt: str) -> str:
                self.prompts.append(prompt)
                if prompt.startswith(ADAPT_MARK):
                    return "sorry, no json for you"
                if prompt.startswith("Rewrite this Hindi dubbing line"):
                    return "नमस्ते दोस्त"
                return json.dumps([{"id": it["id"], "text": "D:" + it["text"]} for it in _items_from(prompt)])

        fake = _PlainAdapt()
        out, _log = self._run(Config({"source_lang": "tr", "target_lang": "hi"}), fake)
        self.assertEqual([ln["translation"] for ln in out], ["नमस्ते दोस्त", "नमस्ते दोस्त"])
        plain = [p for p in fake.prompts if p.startswith("Rewrite this Hindi dubbing line")]
        self.assertEqual(len(plain), 2)
        self.assertIn("Source (Turkish): Merhaba", plain[0])
        self.assertIn("Draft (Hindi): D:Merhaba", plain[0])
        self.assertIn("40 characters", build_adapt_line_prompt("Merhaba", "D:Merhaba", 40, Config()))

    def test_adaptation_that_overflows_the_budget_gets_one_shrink_pass(self):
        # draft is under budget (not shrunk in the draft pass because adaptation runs next), the
        # adaptation overflows -> shrink pass -> fits -> over_budget flag removed.
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "translate": {"batch_size": 8}})
        lines = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [],
                  "max_chars": 10}]
        long_hi = "यह एक बहुत ही लंबा अनुवाद है जो समय सीमा से बाहर चला जाता है"   # > 32 chars (2 s budget)
        self.assertGreater(len(long_hi), 32)
        fake = _DubbingFake(adapt_text=long_hi, shrink_text="छोटा")
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tr_mod, "make_translator", lambda c: fake), contextlib.redirect_stdout(buf):
            out = tr_mod.run_translate(lines, cfg, Path(d) / "06_translate.json")
        self.assertEqual(out[0]["translation"], "छोटा")
        self.assertNotIn("over_budget", out[0]["flags"])
        self.assertEqual(sum(1 for p in fake.prompts if "too long for its time slot" in p), 1)
        self.assertIn(f"Draft (Hindi): {long_hi}", [p for p in fake.prompts if "too long" in p][0])

        # shrink cannot make it fit -> over_budget stays flagged, adapted text kept
        lines2 = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [],
                   "max_chars": 10}]
        fake2 = _DubbingFake(adapt_text=long_hi, shrink_text=long_hi + " और भी लंबा")
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(tr_mod, "make_translator", lambda c: fake2), contextlib.redirect_stdout(io.StringIO()):
            out2 = tr_mod.run_translate(lines2, cfg, Path(d) / "06_translate.json")
        self.assertEqual(out2[0]["translation"], long_hi)
        self.assertIn("over_budget", out2[0]["flags"])

    def test_english_subtitles_are_not_adapted(self):
        fake = _DubbingFake()
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "subtitles": {"language": "english"}})
        out, _log = self._run(cfg, fake)
        self.assertEqual(out[0]["translation"], "N:D:Merhaba")
        self.assertEqual(out[0]["translation_en"], "EN:Merhaba")
        adapt_prompts = [p for p in fake.prompts if p.startswith(ADAPT_MARK)]
        self.assertEqual(len(adapt_prompts), 1)
        self.assertNotIn("to English", adapt_prompts[0])

    def test_adapt_into_directly_flags_same_as_source_once(self):
        class _Echo(_DubbingFake):
            def chat(self, prompt: str) -> str:
                self.prompts.append(prompt)
                return json.dumps([{"id": it["id"], "text": it["source"]} for it in _items_from(prompt)])

        lines = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [],
                  "max_chars": 40, "translation": "Merhaba"}]
        _adapt_into(_Echo(), lines, Config({"source_lang": "tr", "target_lang": "hi"}))
        self.assertEqual(lines[0]["translation"], "Merhaba")
        self.assertEqual(lines[0]["flags"].count("same_as_source"), 1)

    def test_draft_only_translate_into_does_not_adapt(self):
        fake = _DubbingFake()
        lines = [{"id": 0, "speaker": "S0", "start": 0.0, "end": 2.0, "text": "Merhaba", "flags": [],
                  "max_chars": 40}]
        _translate_into(fake, lines, Config({"source_lang": "tr", "target_lang": "hi"}))
        self.assertEqual(lines[0]["translation"], "D:Merhaba")
        self.assertEqual(len(fake.prompts), 1)

    def test_identity_backend_ignores_style(self):
        cfg = Config({"source_lang": "tr", "target_lang": "hi", "translate": {"backend": "identity"}})
        out, _log = self._run(cfg, None)
        self.assertEqual([ln["translation"] for ln in out], ["Merhaba", "Nasilsin"])

    def test_translate_config_keys_match_example(self):
        import yaml

        example = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.example.yaml").read_text(encoding="utf-8"))
        defaults = Config().data
        self.assertEqual(set(example["translate"]), set(defaults["translate"]))
        self.assertEqual(example["translate"]["style"], "natural")
        self.assertEqual(example["translate"]["brief"], "")
        self.assertEqual(example["translate"]["speaker_style"], {})


if __name__ == "__main__":
    unittest.main()
