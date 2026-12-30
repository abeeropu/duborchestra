"""Stage 5: translate — dubbing-grade, duration-aware translation with Hy-MT3-7B (local, Apache-2.0).

No external API: the default backend loads the official GGUF through llama.cpp
(`llama_cpp`), or talks to a local llama-server (`llama_server`). Two passes by default
(`translate.style: natural`):

  1. draft: a faithful translation with a character budget per line (so the Hindi text fits the
     original slot and the timing solver barely has to touch anything), written for speech;
  2. adaptation: a native dubbing scriptwriter rewrite of every draft (source + draft + context in
     the prompt) that keeps the meaning, feeling, humour and intent but replaces literal,
     word-for-word phrasing with what a speaker of the target language would actually say.

`translate.style: literal` skips pass 2. `translate.brief` and `translate.speaker_style` give both
passes the tone of the show and of each speaker; `translate.glossary`, `keep_latin` and
`speaker_genders` apply to both as well. Over-budget lines get one shrink pass at the end.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from ..languages import WHISPER_LANG_NAMES
from ..utils import save_json

# All 99 Whisper source languages have a display name for the translation prompt.
LANG_NAMES = dict(WHISPER_LANG_NAMES)


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code, code)


def budget_chars(duration: float, cfg) -> int:
    """Character budget so the TTS line roughly fits its original slot."""
    cps = float(cfg.get("translate.chars_per_sec", 15.0))
    tol = float(cfg.get("translate.budget_tolerance", 0.08))
    return max(8, int(round(float(duration) * cps * (1.0 + tol))))


def adapt_enabled(cfg) -> bool:
    """True for the default `translate.style: natural` (draft translation + dubbing adaptation pass).

    `literal` skips the adaptation pass and keeps the first-draft translation (the old behaviour).
    """
    style = str(cfg.get("translate.style", "natural") or "natural").strip().lower()
    return style not in ("literal", "raw", "off", "none", "false", "no", "0")


def _context_block(rules: list[str], context: dict | None) -> None:
    if not context:
        return
    before = str(context.get("before") or "").strip()
    after = str(context.get("after") or "").strip()
    if before or after:
        rules.append("Context for meaning only (do NOT translate, do NOT output):")
        if before:
            rules.append(f"  before: {before}")
        if after:
            rules.append(f"  after: {after}")


def _brief_and_styles(rules: list[str], cfg) -> None:
    """Optional dubbing brief (show, hosts, audience, tone) and per-speaker style notes."""
    brief = str(cfg.get("translate.brief", "") or "").strip()
    if brief:
        rules.append(f"Dubbing brief (context for tone, vocabulary and audience): {brief}")
    styles = cfg.get("translate.speaker_style") or {}
    if isinstance(styles, dict) and styles:
        pairs = "; ".join(f"{k} = {v}" for k, v in styles.items())
        rules.append(f"Speaker styles (match the voice, register and slang of each speaker): {pairs}")


def build_prompt(batch: list[dict], cfg, context: dict | None = None) -> str:
    src = lang_name(cfg.get("source_lang", "tr"))
    tgt = lang_name(cfg.get("target_lang", "hi"))
    keep = cfg.get("translate.keep_latin", "")
    glossary = cfg.get("translate.glossary") or {}
    genders = cfg.get("translate.speaker_genders") or {}
    if not isinstance(genders, dict):
        genders = {}
    items = []
    for ln in batch:
        slot = max(0.1, float(ln["end"]) - float(ln["start"]))
        item = {
            "id": int(ln["id"]),
            "seconds": round(slot, 2),
            "max_chars": int(ln.get("max_chars") or budget_chars(slot, cfg)),
            "text": ln["text"],
        }
        if genders and ln.get("speaker"):
            item["speaker"] = str(ln["speaker"])
        items.append(item)
    rules = [
        f"You are a senior dubbing translator and dialogue writer. Translate each segment from {src} to {tgt}. "
        "Write for a spoken dub (voice-over), not for subtitles.",
        "Output ONLY a JSON array: [{\"id\": <id>, \"text\": \"<translation>\"}]. No commentary, no markdown.",
        f"Translate the meaning, feeling and intent - never word for word. Every line must sound like the speaker "
        f"said it in {tgt}: natural, idiomatic, conversational, with the same energy, humour, sarcasm or emotion.",
        f"Replace idioms, proverbs and culture-specific phrases with the closest natural {tgt} equivalent; "
        "never translate them literally, never explain them, never add or drop information.",
        f"Use the everyday spoken {tgt} of podcasts, interviews and reels (common loanwords that speakers really "
        "use are fine); avoid stiff, formal, literary or textbook phrasing unless the speaker is formal.",
        "Each \"text\" must fit within its max_chars (count every character, including spaces). "
        "Prefer concise, natural spoken language; drop filler words; no abbreviations or symbols.",
        "The translation will be spoken by a TTS voice: write numbers as words, keep sentences speakable.",
        "Do not merge, split, drop or reorder segments. Keep the speaker's tone and intent.",
    ]
    if genders:
        pairs = ", ".join(f"{k} = {v}" for k, v in genders.items())
        rules.append(f"Speaker genders: {pairs}. Use the correct grammatical gender (verb and adjective forms) "
                     "for the speaker of each segment.")
    if keep:
        rules.append(f"Keep these in Latin script, untranslated: {keep}.")
    if glossary:
        rules.append("Glossary (use exactly): " + json.dumps(glossary, ensure_ascii=False))
    _brief_and_styles(rules, cfg)
    _context_block(rules, context)
    return "\n".join(rules) + "\n\nSegments JSON:\n" + json.dumps(items, ensure_ascii=False)


def build_adapt_prompt(batch: list[dict], cfg, context: dict | None = None) -> str:
    """Second pass (translate.style: natural): rewrite the draft so it sounds originally said in the target.

    A literal MT line reads like a translation ("Google Translate feel"); a dub needs the meaning, feeling
    and rhythm of the source in the words a native speaker would actually use. The source line travels
    with every draft so the model can check fidelity while it localises idioms and tone.
    """
    src = lang_name(cfg.get("source_lang", "tr"))
    tgt = lang_name(cfg.get("target_lang", "hi"))
    keep = cfg.get("translate.keep_latin", "")
    glossary = cfg.get("translate.glossary") or {}
    genders = cfg.get("translate.speaker_genders") or {}
    if not isinstance(genders, dict):
        genders = {}
    styles = cfg.get("translate.speaker_style") or {}
    if not isinstance(styles, dict):
        styles = {}
    items = []
    for ln in batch:
        slot = max(0.1, float(ln["end"]) - float(ln["start"]))
        item = {
            "id": int(ln["id"]),
            "seconds": round(slot, 2),
            "max_chars": int(ln.get("max_chars") or budget_chars(slot, cfg)),
            "source": ln["text"],
            "draft": str(ln.get("translation") or ""),
        }
        if genders and ln.get("speaker"):
            item["speaker"] = str(ln["speaker"])
        items.append(item)
    rules = [
        f"You are a native {tgt} dubbing scriptwriter (dialogue adaptor). Each item has a {src} source line "
        f"and a first-draft {tgt} translation of it.",
        f"Rewrite every draft so it sounds like it was ORIGINALLY said in {tgt} by that speaker: real spoken "
        "rhythm, natural wording, the same feeling, humour, sarcasm, emphasis and intent as the source line.",
        "Keep the exact meaning of the source line: do not add facts, do not drop details, do not soften or "
        "exaggerate. The rewritten line must still be a faithful dub of the source line.",
        f"Remove translation-ese: stiff, word-for-word or textbook phrasing becomes what a {tgt} speaker would "
        f"actually say; idioms become the closest natural {tgt} idiom; common loanwords speakers really use are fine.",
        "Each \"text\" must fit within its max_chars (count every character, including spaces).",
        "It will be spoken by a TTS voice: write numbers as words, keep sentences speakable.",
        "Do not merge, split, drop or reorder segments.",
        "Output ONLY a JSON array: [{\"id\": <id>, \"text\": \"<rewritten line>\"}]. No commentary, no markdown.",
    ]
    if genders:
        pairs = ", ".join(f"{k} = {v}" for k, v in genders.items())
        rules.append(f"Speaker genders: {pairs}. Use the correct grammatical gender (verb and adjective forms) "
                     "for the speaker of each segment.")
    if keep:
        rules.append(f"Keep these in Latin script, untranslated: {keep}.")
    if glossary:
        rules.append("Glossary (use exactly): " + json.dumps(glossary, ensure_ascii=False))
    _brief_and_styles(rules, cfg)
    _context_block(rules, context)
    return "\n".join(rules) + "\n\nSegments JSON:\n" + json.dumps(items, ensure_ascii=False)


def build_adapt_line_prompt(source_text: str, draft: str, max_chars: int, cfg) -> str:
    """Plain-text single-line fallback for the adaptation pass (no JSON)."""
    src = lang_name(cfg.get("source_lang", "tr"))
    tgt = lang_name(cfg.get("target_lang", "hi"))
    return (
        f"Rewrite this {tgt} dubbing line so it sounds like a native {tgt} speaker said it naturally, not like "
        f"a translation. Keep the exact meaning, tone and feeling of the {src} source line, stay within "
        f"{max_chars} characters, and output only the rewritten {tgt} line, no explanation.\n\n"
        f"Source ({src}): {source_text}\n"
        f"Draft ({tgt}): {draft}\n"
        f"Natural {tgt}:"
    )


def build_line_prompt(text: str, cfg) -> str:
    """Hy-MT3's native single-segment instruction (the model replies with the plain translated text).

    Hy-MT3 is a translation-specialised model trained on this instruction format, not on JSON output,
    so this is the fallback whenever the JSON batch prompt is not answered with a parseable array.
    """
    tgt = lang_name(cfg.get("target_lang", "hi"))
    return ("Translate the following text into " + tgt + ". Note that you should only output the "
            "translated result without any additional explanation:\n\n" + str(text))


def build_shrink_prompt(source_text: str, draft: str, max_chars: int, cfg) -> str:
    """Ask for a shorter version of an over-budget dub line: the voice stays natural, the line fits.

    A shorter translation is the cheapest timing lever: every character removed here is time the timing
    solver does not have to win back by speeding the voice up or slowing the picture down.
    """
    src = lang_name(cfg.get("source_lang", "tr"))
    tgt = lang_name(cfg.get("target_lang", "hi"))
    return (
        f"The {tgt} translation below is too long for its time slot ({len(draft)} characters, "
        f"must be at most {max_chars}). Rewrite it shorter in {tgt}, keeping the same meaning, tone and "
        "natural spoken style; drop filler words and avoid repeating ideas. Output only the translation, "
        "no explanation.\n\n"
        f"Source ({src}): {source_text}\n"
        f"Draft ({tgt}): {draft}\n"
        f"Shorter {tgt} (max {max_chars} characters):"
    )


def clean_reply(text: str) -> str:
    """Plain-text translation from the model: strip code fences / 'Translation:' / wrapping quotes."""
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t, flags=re.S).strip()
    if t.lower().startswith("translation:"):
        t = t.split(":", 1)[1].strip()
    if len(t) >= 2 and t[0] in "\"'\u201c\u2018" and t[-1] in "\"'\u201d\u2019":
        t = t[1:-1].strip()
    return " ".join(t.split())


def parse_json_array(text: str) -> list[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON array in model output")
    body = text[start:end + 1]
    try:
        arr = json.loads(body)
    except json.JSONDecodeError:
        # small local models often leave a trailing comma (`, }` / `, ]`): repair that instead of
        # discarding the whole batch and re-asking every line separately (11 extra 7B calls)
        arr = json.loads(re.sub(r",\s*([}\]])", r"\1", body))
    if not isinstance(arr, list):
        raise ValueError("model output is not a JSON array")
    return arr


class LlamaCppTranslator:
    """In-process GGUF inference through llama-cpp-python (no server, no API)."""

    def __init__(self, cfg):
        from .. import deps

        deps.preload_cuda_libs()                  # a CUDA llama.cpp wheel needs torch's bundled CUDA libs
        from llama_cpp import Llama

        self.cfg = cfg
        self._raw = False                         # True once chat completions proved unusable -> plain prompt
        kw = dict(
            n_ctx=int(cfg.get("translate.n_ctx", 8192)),
            n_gpu_layers=int(cfg.get("translate.n_gpu_layers", -1)),
            verbose=False,
        )
        model_path = cfg.get("translate.model_path")
        if model_path:
            self.llm = Llama(model_path=str(model_path), **kw)
        else:
            self.llm = Llama.from_pretrained(
                repo_id=cfg.get("translate.hf_repo", "tencent/Hy-MT3-7B-GGUF"),
                filename=cfg.get("translate.hf_file", "*Q4_K_M.gguf"),
                **kw,
            )

    def chat(self, prompt: str) -> str:
        c = self.cfg
        params = dict(
            temperature=float(c.get("translate.temperature", 0.3)),
            top_p=float(c.get("translate.top_p", 0.6)),
            top_k=int(c.get("translate.top_k", 20)),
            repeat_penalty=float(c.get("translate.repeat_penalty", 1.05)),
            max_tokens=2048,
        )
        if not self._raw:
            try:
                res = self.llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], **params)
                return res["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001 - e.g. the GGUF has no chat template for llama-cpp-python
                print(f"[translate] chat completion unavailable ({type(exc).__name__}: {exc}); "
                      "sending the prompt as plain text instead")
                self._raw = True
        res = self.llm(prompt, **params)
        return res["choices"][0]["text"]


class LlamaServerTranslator:
    """Talks to a LOCAL llama-server (still open + offline, just a separate process)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.base_url = str(cfg.get("translate.base_url", "http://127.0.0.1:8080/v1")).rstrip("/")

    def chat(self, prompt: str) -> str:
        import requests

        c = self.cfg
        res = requests.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": "local",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": float(c.get("translate.temperature", 0.3)),
                "top_p": float(c.get("translate.top_p", 0.6)),
                "max_tokens": 2048,
            },
            timeout=900,
        )
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"]


def make_translator(cfg):
    backend = cfg.get("translate.backend", "llama_cpp")
    if backend == "llama_cpp":
        return LlamaCppTranslator(cfg)
    if backend == "llama_server":
        return LlamaServerTranslator(cfg)
    raise ValueError(f"unknown translate backend: {backend}")


def wants_english_subtitles(cfg) -> bool:
    """True when the user asked for English subtitles (a second translation pass to English)."""
    return str(cfg.get("subtitles.language", "none") or "none").strip().lower() == "english"


def _items_from_output(text: str) -> list[tuple[int, str]]:
    """(id, text) pairs from a model reply. Malformed items (not an object, bad/missing id) are skipped
    one by one so a single bad entry never discards the rest of the batch."""
    out: list[tuple[int, str]] = []
    for item in parse_json_array(text):
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            continue
        try:
            i = int(item["id"])
        except (TypeError, ValueError):
            continue
        out.append((i, str(item["text"]).strip()))
    return out


def _context_for(lines: list[dict], i: int, batch: list[dict], n_ctx: int) -> dict | None:
    if not n_ctx:
        return None
    before = " ".join(str(lines[j].get("text", "")) for j in range(max(0, i - n_ctx), i)).strip()
    after = " ".join(str(lines[j].get("text", "")) for j in range(i + len(batch),
                                                               min(len(lines), i + len(batch) + n_ctx))).strip()
    return {"before": before, "after": after} if (before or after) else None


def _flag_line(ln: dict, key: str, flag_prefix: str, limit: int, flag: bool) -> None:
    """(Re)compute the over-budget / same-as-source flags of a finished dub line."""
    if not flag or flag_prefix:
        return
    flags = ln["flags"]
    if "over_budget" in flags:
        flags.remove("over_budget")
    text = str(ln.get(key) or "")
    if limit > 0 and len(text) > limit:
        flags.append("over_budget")
    if text.strip().casefold() == str(ln["text"]).strip().casefold():
        if "same_as_source" not in flags:
            flags.append("same_as_source")


def _shrink_line(translator, ln: dict, text: str, limit: int, cfg) -> str:
    """One shrink pass for an over-budget line; returns the shorter text (or the input on failure)."""
    if limit <= 0 or len(text) <= limit:
        return text
    try:
        shorter = clean_reply(translator.chat(build_shrink_prompt(ln["text"], text, limit, cfg)))
    except Exception as exc:  # noqa: BLE001 - the draft is still usable
        print(f"[translate] shrink failed for line {ln['id']} ({type(exc).__name__}: {exc})")
        return text
    if shorter and len(shorter) < len(text) and shorter.casefold() != str(ln["text"]).strip().casefold():
        return shorter
    return text


def _translate_into(translator, lines: list[dict], cfg, key: str = "translation", flag_prefix: str = "",
                    strict: bool = False, shrink: bool = True, flag: bool = True) -> None:
    """Translate `lines` with `cfg`'s source/target language into lines[i][key] (in place).

    Order per batch: JSON array prompt -> JSON single-line retry -> Hy-MT3's native plain-text prompt.
    A line that still fails is flagged; with `strict=True` (the dub pass) that is a hard error - the dub
    must never silently speak the untranslated source text with a cloned voice.
    `shrink=False`/`flag=False` let the caller run the dubbing adaptation pass first (run_translate).
    """
    batch_size = max(1, int(cfg.get("translate.batch_size", 8)))
    n_ctx = max(0, int(cfg.get("translate.context_lines", 1) or 0))
    failed: list[tuple[int, str]] = []
    for i in range(0, len(lines), batch_size):
        batch = lines[i:i + batch_size]
        ctx = _context_for(lines, i, batch, n_ctx)
        got: dict[int, str] = {}
        reason = ""
        try:
            for item_id, item_text in _items_from_output(translator.chat(build_prompt(batch, cfg, ctx))):
                got[item_id] = item_text
        except Exception as exc:  # noqa: BLE001 - retried per line below
            reason = f"{type(exc).__name__}: {exc}"
            print(f"[translate] batch {i // batch_size} failed ({reason}); retrying per line")

        for ln in batch:
            text = got.get(int(ln["id"]), "")
            if not text:
                try:
                    for item_id, item_text in _items_from_output(translator.chat(build_prompt([ln], cfg, ctx))):
                        if item_id == int(ln["id"]):
                            text = item_text
                except Exception as exc:  # noqa: BLE001
                    reason = f"{type(exc).__name__}: {exc}"
            if not text:
                try:                                   # plain prompt: no JSON, no chat wrapper
                    text = clean_reply(translator.chat(build_line_prompt(ln["text"], cfg)))
                except Exception as exc:  # noqa: BLE001
                    reason = f"{type(exc).__name__}: {exc}"
            if not text:
                print(f"[translate] line {ln['id']} failed: {reason or 'empty reply'}")
                failed.append((int(ln["id"]), reason or "empty reply"))
                text = ln["text"]
                ln["flags"].append(f"{flag_prefix}translate_failed")
            limit = int(ln.get("max_chars") or 0)
            if text and not flag_prefix and shrink and limit > 0 and len(text) > limit:
                # over budget: one shrink pass before the timing solver has to absorb the extra time
                text = _shrink_line(translator, ln, text, limit, cfg)
            ln[key] = text
            _flag_line(ln, key, flag_prefix, limit, flag)
    if failed and strict:
        ids = ", ".join(str(i) for i, _ in failed[:8]) + ("..." if len(failed) > 8 else "")
        raise RuntimeError(
            f"translation failed for {len(failed)}/{len(lines)} line(s) (ids {ids}): {failed[0][1]} - "
            "refusing to dub untranslated text; see the [translate] lines above"
        )


def _adapt_into(translator, lines: list[dict], cfg, key: str = "translation", flag_prefix: str = "",
                flag: bool = True) -> None:
    """Dubbing adaptation pass (in place): rewrite each draft line so it sounds native, meaning kept.

    Per batch: JSON array prompt (source + draft) -> single-line JSON retry -> plain single-line prompt.
    A line whose adaptation still fails keeps its draft translation - the draft is already a valid
    translation, just less natural. Over-budget lines get the usual shrink pass afterwards.
    """
    batch_size = max(1, int(cfg.get("translate.batch_size", 8)))
    n_ctx = max(0, int(cfg.get("translate.context_lines", 1) or 0))
    for i in range(0, len(lines), batch_size):
        batch = lines[i:i + batch_size]
        ctx = _context_for(lines, i, batch, n_ctx)
        got: dict[int, str] = {}
        try:
            for item_id, item_text in _items_from_output(translator.chat(build_adapt_prompt(batch, cfg, ctx))):
                got[item_id] = item_text
        except Exception as exc:  # noqa: BLE001 - retried per line below
            print(f"[translate] adaptation batch {i // batch_size} failed ({type(exc).__name__}: {exc}); "
                  "retrying per line")
        for ln in batch:
            draft = str(ln.get(key) or "")
            limit = int(ln.get("max_chars") or 0)
            text = got.get(int(ln["id"]), "")
            if not text and draft:
                try:
                    for item_id, item_text in _items_from_output(translator.chat(build_adapt_prompt([ln], cfg, ctx))):
                        if item_id == int(ln["id"]):
                            text = item_text
                except Exception as exc:  # noqa: BLE001
                    print(f"[translate] adaptation retry failed for line {ln['id']} "
                          f"({type(exc).__name__}: {exc})")
            if not text and draft:
                try:
                    text = clean_reply(translator.chat(build_adapt_line_prompt(ln["text"], draft,
                                                                               limit or 240, cfg)))
                except Exception as exc:  # noqa: BLE001 - keep the draft
                    print(f"[translate] adaptation failed for line {ln['id']} ({type(exc).__name__}: {exc}); "
                          "keeping the draft translation")
            if text:
                if not flag_prefix and limit > 0 and len(text) > limit:
                    text = _shrink_line(translator, ln, text, limit, cfg)
                ln[key] = text
            _flag_line(ln, key, flag_prefix, limit, flag)


def run_translate(lines: list[dict], cfg, out_path: str | Path) -> list[dict]:
    lines = [dict(ln) for ln in lines]
    for ln in lines:
        ln.setdefault("flags", [])
        ln["max_chars"] = budget_chars(float(ln["end"]) - float(ln["start"]), cfg)

    if cfg.get("translate.backend", "llama_cpp") == "identity":
        for ln in lines:
            ln["translation"] = ln["text"]
            if wants_english_subtitles(cfg):
                ln["translation_en"] = ln["text"]
        save_json(out_path, lines)
        return lines

    translator = make_translator(cfg)
    adapt = adapt_enabled(cfg)
    # Pass 1: faithful draft. Pass 2 (translate.style: natural, the default): dubbing adaptation -
    # rewrite the draft so it sounds originally said in the dub language (meaning + feeling kept).
    _translate_into(translator, lines, cfg, "translation", strict=True, shrink=not adapt, flag=not adapt)
    if adapt:
        print(f"[translate] dubbing adaptation pass ({lang_name(cfg.get('target_lang', 'hi'))}): "
              "rewriting the draft to sound natural, not like a translation")
        _adapt_into(translator, lines, cfg, "translation")

    # English subtitles: the dub translation is the dub language, so English needs its own pass.
    if wants_english_subtitles(cfg):
        src = str(cfg.get("source_lang", "") or "").strip().lower()
        tgt = str(cfg.get("target_lang", "") or "").strip().lower()
        if src == "en":
            for ln in lines:
                ln["translation_en"] = ln["text"]
        elif tgt == "en":
            for ln in lines:
                ln["translation_en"] = ln["translation"]
        else:
            print("[translate] English subtitles requested: translating a second pass to English")
            en_cfg = copy.deepcopy(cfg)
            en_cfg.set("target_lang", "en")
            _translate_into(translator, lines, en_cfg, "translation_en", flag_prefix="en_")

    save_json(out_path, lines)
    return lines
