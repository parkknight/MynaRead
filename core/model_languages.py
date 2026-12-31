"""
Supported language abbreviations and normalization helpers for MynaRead ASR models.
Edit NEMOTRON_35_LANGUAGES or WHISPER_LANGUAGES if you add/change models in USER_MODELS.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional

# Standard Whisper large-v3 / large-v3-turbo ISO codes (100 codes, sorted alphabetically).
WHISPER_LANGUAGES: tuple[str, ...] = (
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo",
    "br", "bs", "ca", "cs", "cy", "da", "de", "el", "en", "es",
    "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw",
    "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja",
    "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo",
    "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt",
    "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt",
    "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
    "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl",
    "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "yue", "zh",
)

# Nemotron 3.5 0.6B streaming — Transcription-ready tier only (19 locales).
# Case is preserved to match the model's expected locale IDs (e.g. en-US).
NEMOTRON_35_LANGUAGES: tuple[str, ...] = (
    "ar-AR", "de-DE", "en-GB", "en-US", "es-ES", "es-US",
    "fr-CA", "fr-FR", "hi-IN", "it-IT", "ja-JP", "ko-KR",
    "nl-NL", "pt-BR", "pt-PT", "ru-RU", "tr-TR", "uk-UA",
    "vi-VN",
)

# Pinned right under 'auto' for Nemotron 3.5
NEMOTRON_35_PINNED: tuple[str, ...] = ("en-US", "es-US")

# Pinned right under 'auto' for Whisper
WHISPER_PINNED: tuple[str, ...] = ("en", "es")

# Full names used as hover tooltips in the language wheel.
LANGUAGE_NAMES: dict[str, str] = {
    "auto": "Auto-detect",
    # Nemotron 3.5 transcription-ready locales
    "ar-AR": "Arabic",
    "de-DE": "German",
    "en-GB": "English (UK)",
    "en-US": "English (US)",
    "es-ES": "Spanish (Spain)",
    "es-US": "Spanish (US)",
    "fr-CA": "French (Canada)",
    "fr-FR": "French (France)",
    "hi-IN": "Hindi",
    "it-IT": "Italian",
    "ja-JP": "Japanese",
    "ko-KR": "Korean",
    "nl-NL": "Dutch",
    "pt-BR": "Portuguese (Brazil)",
    "pt-PT": "Portuguese (Portugal)",
    "ru-RU": "Russian",
    "tr-TR": "Turkish",
    "uk-UA": "Ukrainian",
    "vi-VN": "Vietnamese",
    # Whisper ISO codes
    "af": "Afrikaans",
    "am": "Amharic",
    "ar": "Arabic",
    "as": "Assamese",
    "az": "Azerbaijani",
    "ba": "Bashkir",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "bo": "Tibetan",
    "br": "Breton",
    "bs": "Bosnian",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "eu": "Basque",
    "fa": "Persian",
    "fi": "Finnish",
    "fo": "Faroese",
    "fr": "French",
    "gl": "Galician",
    "gu": "Gujarati",
    "ha": "Hausa",
    "haw": "Hawaiian",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "ht": "Haitian Creole",
    "hu": "Hungarian",
    "hy": "Armenian",
    "id": "Indonesian",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "jw": "Javanese",
    "ka": "Georgian",
    "kk": "Kazakh",
    "km": "Khmer",
    "kn": "Kannada",
    "ko": "Korean",
    "la": "Latin",
    "lb": "Luxembourgish",
    "ln": "Lingala",
    "lo": "Lao",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mg": "Malagasy",
    "mi": "Maori",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mn": "Mongolian",
    "mr": "Marathi",
    "ms": "Malay",
    "mt": "Maltese",
    "my": "Myanmar",
    "ne": "Nepali",
    "nl": "Dutch",
    "nn": "Nynorsk",
    "no": "Norwegian",
    "oc": "Occitan",
    "pa": "Punjabi",
    "pl": "Polish",
    "ps": "Pashto",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sa": "Sanskrit",
    "sd": "Sindhi",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sn": "Shona",
    "so": "Somali",
    "sq": "Albanian",
    "sr": "Serbian",
    "su": "Sundanese",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "tg": "Tajik",
    "th": "Thai",
    "tk": "Turkmen",
    "tl": "Tagalog",
    "tr": "Turkish",
    "tt": "Tatar",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "yi": "Yiddish",
    "yo": "Yoruba",
    "yue": "Cantonese",
    "zh": "Chinese",
}


def sort_languages_with_pinned(
    codes: Iterable[str],
    pinned: Iterable[str] = (),
) -> list[str]:
    """
    Return ['auto', *present_pinned, *remaining_alphabetical] preserving exact casing.
    Duplicates are collapsed case-insensitively.
    """
    by_lower: dict[str, str] = {}
    for raw in codes:
        code = str(raw or "").strip()
        if code and code.lower() != "auto":
            by_lower.setdefault(code.lower(), code)

    ordered: list[str] = ["auto"]
    used: set[str] = set()

    for raw_pin in pinned:
        key = str(raw_pin or "").strip().lower()
        if key in by_lower and key not in used:
            ordered.append(by_lower[key])
            used.add(key)

    remaining = [val for key, val in by_lower.items() if key not in used]
    remaining.sort(key=lambda s: s.lower())
    ordered.extend(remaining)
    return ordered


def get_model_languages(cfg: dict[str, Any]) -> list[str]:
    """
    Resolve the list of selectable languages for a USER_MODELS entry.
    Returns [] if the model has language conditioning explicitly disabled (language=None
    and no 'languages' list configured).
    """
    pinned = cfg.get("pinned_languages")
    explicit = cfg.get("languages")
    if isinstance(explicit, (list, tuple, set)):
        return sort_languages_with_pinned(explicit, pinned or ())

    if "language" in cfg and cfg.get("language") is None:
        return []

    engine = str(cfg.get("engine") or "").lower()
    if engine in ("faster_whisper", "whisper_onnx"):
        pin_list = pinned if isinstance(pinned, (list, tuple)) else WHISPER_PINNED
        return sort_languages_with_pinned(WHISPER_LANGUAGES, pin_list)
    if engine == "sherpa_online_transducer":
        pin_list = pinned if isinstance(pinned, (list, tuple)) else NEMOTRON_35_PINNED
        return sort_languages_with_pinned(NEMOTRON_35_LANGUAGES, pin_list)

    return []


def normalize_language(raw: Any, supported: list[str], fallback: str = "auto") -> str:
    """Validate a requested language code against supported codes (case-insensitive)."""
    if not supported:
        return ""
    code = str(raw or "").strip().lower()
    allowed = {s.lower(): s for s in supported}
    if code in allowed:
        return allowed[code]
    fb = str(fallback or "auto").strip().lower()
    if fb in allowed:
        return allowed[fb]
    return supported[0]


def language_name_map(codes: Iterable[str]) -> dict[str, str]:
    """Return {code: display_name} map for UI tooltips."""
    lower_lookup = {k.lower(): v for k, v in LANGUAGE_NAMES.items()}
    out: dict[str, str] = {}
    for code in codes:
        out[code] = LANGUAGE_NAMES.get(code) or lower_lookup.get(str(code).lower(), code)
    return out


def language_for_whisper(raw: Optional[str]) -> Optional[str]:
    """Map UI language code ('auto' or '') -> None for faster-whisper."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in ("", "auto"):
        return None
    return s


# Common ISO 639-2/B 3-letter codes and name aliases mapped to base codes
_LANG_ALIASES: dict[str, str] = {
    "eng": "en",
    "jpn": "ja",
    "spa": "es",
    "fra": "fr",
    "fre": "fr",
    "deu": "de",
    "ger": "de",
    "zho": "zh",
    "chi": "zh",
    "cmn": "zh",
    "mandarin": "zh",
    "kor": "ko",
    "por": "pt",
    "rus": "ru",
    "ita": "it",
    "ara": "ar",
    "hin": "hi",
    "vie": "vi",
    "tur": "tr",
    "ukr": "uk",
    "nld": "nl",
    "dut": "nl",
    "tha": "th",
    "pol": "pl",
    "ind": "id",
    "heb": "he",
    "swe": "sv",
    "nor": "no",
    "dan": "da",
    "fin": "fi",
    "ell": "el",
    "gre": "el",
    "ces": "cs",
    "cze": "cs",
    "ron": "ro",
    "rum": "ro",
    "hun": "hu",
    "fil": "tl",
    "tgl": "tl",
    "cantonese": "yue",
}


def _build_name_to_base() -> dict[str, str]:
    out: dict[str, str] = {}
    for code, name in LANGUAGE_NAMES.items():
        if code == "auto":
            continue
        base = code.split("-", 1)[0].lower()
        out.setdefault(name.lower(), base)
        # Also map the base name before parenthetical region, e.g. "english (us)" -> "english"
        short_name = name.split("(", 1)[0].strip().lower()
        if short_name:
            out.setdefault(short_name, base)
    return out


_LANGUAGE_NAME_TO_BASE: dict[str, str] = _build_name_to_base()
_LOWER_LANGUAGE_NAMES: dict[str, str] = {k.lower(): v for k, v in LANGUAGE_NAMES.items()}


def canonical_language_base(raw: Any) -> str:
    """
    Normalize a language tag or name (e.g. 'en', 'en-US', 'en_GB', 'English', 'jpn')
    to its lowercase primary language code ('en', 'ja', ...).
    Returns '' for empty, None, 'auto', or 'any'.
    """
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned or cleaned in ("auto", "any"):
        return ""
    if cleaned in _LANG_ALIASES:
        return _LANG_ALIASES[cleaned]
    if cleaned in _LANGUAGE_NAME_TO_BASE:
        return _LANGUAGE_NAME_TO_BASE[cleaned]
    if cleaned in _LOWER_LANGUAGE_NAMES:
        return cleaned.split("-", 1)[0]
    primary = re.split(r"[-\s]+", cleaned, maxsplit=1)[0]
    if not primary or primary in ("auto", "any"):
        return ""
    if primary in _LANG_ALIASES:
        return _LANG_ALIASES[primary]
    if primary in _LANGUAGE_NAME_TO_BASE:
        return _LANGUAGE_NAME_TO_BASE[primary]
    return primary


def language_display_label(raw: str) -> str:
    """Format a human-readable language label such as 'Japanese (ja)' or 'en'."""
    code = str(raw or "").strip()
    if not code:
        return ""
    norm = code.replace("_", "-").lower()
    base = canonical_language_base(code)
    name = _LOWER_LANGUAGE_NAMES.get(norm) or (base and _LOWER_LANGUAGE_NAMES.get(base)) or ""
    if not name:
        return code
    if code.lower() == name.lower():
        return f"{name} ({base})" if base else name
    return f"{name} ({code})"


def is_english_only_model(cfg: Mapping[str, Any]) -> bool:
    """Return True if a USER_MODELS entry only supports English."""
    fixed = cfg.get("fixed_language")
    if fixed:
        return canonical_language_base(fixed) == "en"
    selectable = get_model_languages(dict(cfg))
    if not selectable:
        return True
    bases = {canonical_language_base(c) for c in selectable}
    bases.discard("")
    return bases == {"en"}


def check_dictionary_language_compatibility(
    dict_lang: Any,
    model_cfg: Mapping[str, Any],
    selected_language: str = "",
) -> Optional[str]:
    """
    Audit whether a dictionary's declared language is compatible with the active ASR model
    and (when applicable) the model's selected language. Returns a warning string if
    incompatible, or None when compatible or when no dictionary language is specified.
    """
    if not isinstance(dict_lang, str) or not dict_lang.strip():
        return None
    raw_dict_lang = dict_lang.strip()
    dict_base = canonical_language_base(raw_dict_lang)
    if not dict_base:
        return None

    model_label = str(model_cfg.get("label") or "the selected model")
    fixed_lang = model_cfg.get("fixed_language")
    selectable = get_model_languages(dict(model_cfg))
    dict_disp = language_display_label(raw_dict_lang)

    if fixed_lang or not selectable:
        fixed_base = canonical_language_base(fixed_lang) if fixed_lang else "en"
        if dict_base != fixed_base:
            if fixed_base == "en":
                return (
                    f"Dictionary language is {dict_disp}, but {model_label} is English-only — "
                    "this dictionary won't work as intended."
                )
            model_lang_disp = language_display_label(str(fixed_lang))
            return (
                f"Dictionary language is {dict_disp}, but {model_label} only supports "
                f"{model_lang_disp} — this dictionary won't work as intended."
            )
        return None

    supported_bases = {canonical_language_base(c) for c in selectable}
    supported_bases.discard("")
    if supported_bases and dict_base not in supported_bases:
        if supported_bases == {"en"}:
            return (
                f"Dictionary language is {dict_disp}, but {model_label} is English-only — "
                "this dictionary won't work as intended."
            )
        return (
            f"Dictionary language is {dict_disp}, which is not supported by {model_label} — "
            "this dictionary won't work as intended."
        )

    sel_base = canonical_language_base(selected_language)
    if sel_base and sel_base != dict_base:
        sel_disp = language_display_label(selected_language)
        return (
            f"Dictionary language is {dict_disp}, but the model language is set to {sel_disp} — "
            f"switch to auto or {dict_disp} so this dictionary works as intended."
        )

    return None