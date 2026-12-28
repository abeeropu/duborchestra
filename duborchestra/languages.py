"""Language coverage of the default all-open stack.

    ASR        faster-whisper large-v3 / large-v3-turbo  ->  99 source languages
    Translate  Hy-MT3-7B (Apache-2.0)                    -> 102 languages
    TTS clone  VoxCPM2 (Apache-2.0)                      ->  30 target languages (+9 zh dialects)
    Draft TTS  Edge-TTS (no cloning)                     ->  75+ locales (fallback only; also voices
                                                            the clone-less dub targets bn + ur)

So the practical matrix is: ~99 source languages in, 30 voice-cloned target
languages + 2 draft-voice targets (Bengali, Urdu) out (any pair inside Hy-MT3's 102-language set).
"""

from __future__ import annotations

# VoxCPM2: 30 dub (target) languages. No language tag is needed at inference.
VOXCPM2_LANGS: dict[str, str] = {
    "ar": "Arabic", "my": "Burmese", "zh": "Chinese", "da": "Danish", "nl": "Dutch",
    "en": "English", "fi": "Finnish", "fr": "French", "de": "German", "el": "Greek",
    "he": "Hebrew", "hi": "Hindi", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
    "km": "Khmer", "ko": "Korean", "lo": "Lao", "ms": "Malay", "no": "Norwegian",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "es": "Spanish", "sw": "Swahili",
    "sv": "Swedish", "tl": "Tagalog", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}

# Dub (target) languages offered in the UI: the 30 VoxCPM2 clone languages + the draft-voice targets.
# VoxCPM2 (30) and Chatterbox (23) do not cover Bengali or Urdu, so bn and ur are voiced by Edge draft
# voices (bn-IN / ur-PK) instead of cloning: they show up as "(draft voice, no clone)" and
# `tts.backend: auto` picks Edge for them automatically.
DRAFT_ONLY_LANGS: dict[str, str] = {"bn": "Bengali", "ur": "Urdu"}
DUB_LANGS: dict[str, str] = {**VOXCPM2_LANGS, **DRAFT_ONLY_LANGS}

# Edge-TTS draft voices per dub language: [female, male] (checked against edge_tts.list_voices()).
EDGE_VOICES: dict[str, list[str]] = {
    "ar": ["ar-EG-SalmaNeural", "ar-EG-ShakirNeural"],
    "bn": ["bn-IN-TanishaaNeural", "bn-IN-BashkarNeural"],
    "my": ["my-MM-NilarNeural", "my-MM-ThihaNeural"],
    "zh": ["zh-CN-XiaoxiaoNeural", "zh-CN-YunjianNeural"],
    "da": ["da-DK-ChristelNeural", "da-DK-JeppeNeural"],
    "nl": ["nl-NL-ColetteNeural", "nl-NL-MaartenNeural"],
    "en": ["en-US-AvaNeural", "en-US-AndrewNeural"],
    "fi": ["fi-FI-NooraNeural", "fi-FI-HarriNeural"],
    "fr": ["fr-FR-YvetteNeural", "fr-FR-YvesNeural"],
    "de": ["de-DE-TanjaNeural", "de-DE-ChristophNeural"],
    "el": ["el-GR-AthinaNeural", "el-GR-NestorasNeural"],
    "he": ["he-IL-HilaNeural", "he-IL-AvriNeural"],
    "hi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
    "id": ["id-ID-GadisNeural", "id-ID-ArdiNeural"],
    "it": ["it-IT-IsabellaNeural", "it-IT-DiegoNeural"],
    "ja": ["ja-JP-NanamiNeural", "ja-JP-KeitaNeural"],
    "km": ["km-KH-SreymomNeural", "km-KH-PisethNeural"],
    "ko": ["ko-KR-SunHiNeural", "ko-KR-HyunsuMultilingualNeural"],
    "lo": ["lo-LA-KeomanyNeural", "lo-LA-ChanthavongNeural"],
    "ms": ["ms-MY-YasminNeural", "ms-MY-OsmanNeural"],
    "no": ["nb-NO-PernilleNeural", "nb-NO-FinnNeural"],
    "pl": ["pl-PL-ZofiaNeural", "pl-PL-MarekNeural"],
    "pt": ["pt-BR-FranciscaNeural", "pt-BR-AntonioNeural"],
    "ru": ["ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"],
    "es": ["es-ES-XimenaNeural", "es-ES-AlvaroNeural"],
    "sw": ["sw-KE-ZuriNeural", "sw-KE-RafikiNeural"],
    "sv": ["sv-SE-SofieNeural", "sv-SE-MattiasNeural"],
    "tl": ["fil-PH-BlessicaNeural", "fil-PH-AngeloNeural"],
    "th": ["th-TH-PremwadeeNeural", "th-TH-NiwatNeural"],
    "tr": ["tr-TR-EmelNeural", "tr-TR-AhmetNeural"],
    "ur": ["ur-PK-UzmaNeural", "ur-PK-AsadNeural"],
    "vi": ["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"],
}


def clone_supported(code: str) -> bool:
    """True if VoxCPM2 voice cloning covers this dub language (Bengali / Urdu are draft-only)."""
    return str(code or "").strip().lower() in VOXCPM2_LANGS


# Coqui XTTS-v2 (CPML, non-commercial): 17 clone languages, our code -> XTTS language code.
# Used in student mode (`models.license: any`) for small GPUs / CPU where VoxCPM2 does not fit.
XTTS_LANGS: dict[str, str] = {
    "ar": "ar", "cs": "cs", "de": "de", "en": "en", "es": "es", "fr": "fr", "hi": "hi", "hu": "hu",
    "it": "it", "ja": "ja", "ko": "ko", "nl": "nl", "pl": "pl", "pt": "pt", "ru": "ru", "tr": "tr",
    "zh": "zh-cn",
}

# Meta MMS-TTS (CC-BY-NC 4.0): one small VITS model per language, no cloning. Student mode uses it as
# the open, fully-local draft voice for the clone-less dub targets (Urdu, Bengali) instead of Edge.
MMS_TTS_REPOS: dict[str, str] = {
    "ur": "facebook/mms-tts-urd-script_arabic",
    "bn": "facebook/mms-tts-ben",
    "hi": "facebook/mms-tts-hin",
    "tr": "facebook/mms-tts-tur",
}


# Maya 2 Native (Apache-2.0, 2.5B, 24 kHz, 20 built-in voices + zero-shot clone): 11 Indian languages
# + English. Note `bn` is here: Maya is the only clone-capable model that covers Bengali. It does NOT
# cover Urdu (`ur`) or Turkish (`tr`). Codes are the same ISO codes as the dub targets.
MAYA_LANGS: set[str] = {"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}


def xtts_supported(code: str) -> bool:
    """True if XTTS-v2 (non-commercial student-mode clone) covers this dub language."""
    return str(code or "").strip().lower() in XTTS_LANGS


def mms_supported(code: str) -> bool:
    """True if a built-in MMS-TTS draft voice exists for this dub language."""
    return str(code or "").strip().lower() in MMS_TTS_REPOS


def maya_supported(code: str) -> bool:
    """True if Maya 2 Native (Apache-2.0, permissive clone + 20 voices) covers this dub language."""
    return str(code or "").strip().lower() in MAYA_LANGS


def dub_label(code: str) -> str:
    """Dropdown label: 'hi - Hindi', or 'ur - Urdu (draft voice, no clone)' for draft-only languages."""
    c = str(code or "").strip().lower()
    name = DUB_LANGS.get(c, c)
    return f"{c} - {name}" if clone_supported(c) else f"{c} - {name} (draft voice, no clone)"


def dub_choices() -> list[str]:
    """Dub-language dropdown choices, alphabetical by language name (Arabic, Bengali, ..., Chinese, ...)."""
    return sorted((dub_label(c) for c in DUB_LANGS), key=lambda s: s.split(" - ", 1)[1].lower())


def source_choices() -> list[str]:
    """Video-language dropdown choices (without the Auto entry), alphabetical by language name."""
    items = [f"{c} - {WHISPER_LANG_NAMES.get(c, c)}" for c in WHISPER_LANGS]
    return sorted(items, key=lambda s: s.split(" - ", 1)[1].lower())


# Whisper large-v3: 99 source languages (ISO 639-1 codes used by faster-whisper).
WHISPER_LANGS: list[str] = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs",
    "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu",
    "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka",
    "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml",
    "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt",
    "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
    "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo",
    "zh",
]

# English display names for every Whisper language (used by the translator prompt and the UI).
WHISPER_LANG_NAMES: dict[str, str] = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani",
    "ba": "Bashkir", "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan",
    "br": "Breton", "bs": "Bosnian", "ca": "Catalan", "cs": "Czech", "cy": "Welsh",
    "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fo": "Faroese",
    "fr": "French", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa", "haw": "Hawaiian",
    "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian",
    "hy": "Armenian", "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada",
    "ko": "Korean", "la": "Latin", "lb": "Luxembourgish", "ln": "Lingala", "lo": "Lao",
    "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy", "mi": "Maori", "mk": "Macedonian",
    "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
    "my": "Burmese", "ne": "Nepali", "nl": "Dutch", "nn": "Nynorsk", "no": "Norwegian",
    "oc": "Occitan", "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala",
    "sk": "Slovak", "sl": "Slovenian", "sn": "Shona", "so": "Somali", "sq": "Albanian",
    "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil",
    "te": "Telugu", "tg": "Tajik", "th": "Thai", "tk": "Turkmen", "tl": "Tagalog",
    "tr": "Turkish", "tt": "Tatar", "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek",
    "vi": "Vietnamese", "yi": "Yiddish", "yo": "Yoruba", "zh": "Chinese",
}

HYMT3_LANG_COUNT = 102


def summary() -> str:
    return (
        f"source languages (Whisper): {len(WHISPER_LANGS)} | "
        f"translation (Hy-MT3-7B): {HYMT3_LANG_COUNT} | "
        f"dub languages: {len(DUB_LANGS)} ({len(VOXCPM2_LANGS)} voice-cloned + "
        f"{len(set(DUB_LANGS) - set(VOXCPM2_LANGS))} draft voice)"
    )
