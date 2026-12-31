"""
dictionary_manager.py — Local dictionary logic for MynaRead.

Handles:
  - Unified custom JSON dictionaries:
      {
        "_meta": {
          "title": "Shōgun",
          "author": "James Clavell",
          "publication_year": "1975",
          "language": "en"
        },
        "hotwords": { "Emiko": 2.5, "gaijin": 2.5 },
        "replacements": { "Emiko": ["amiko", "amico"] }
      }
  - Backward-compatible loading of legacy flat ({ "guy jin": "gaijin" })
    and grouped ({ "Emiko": ["amiko", "amico"] }) formats
  - Safe filename sanitization & atomic JSON writes
  - Pure-Python SentencePiece BPE hotword encoding directly against tokens.txt
  - Word-boundary, case-insensitive, capitalization-preserving regex replacement
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Optional

DEFAULT_HOTWORD_WEIGHT = 2.0
MIN_HOTWORD_WEIGHT = 0.1
MAX_HOTWORD_WEIGHT = 6.0

MAX_LOCAL_DICT_BYTES = 256 * 1024   # 256 KB safety cap for local dictionary JSON files
MAX_DICTIONARY_FILES = 500          # Cap on total *.json dictionary files
MAX_DICT_ENTRIES = 500              # Cap on hotwords or replacement groups per local dictionary
MAX_HUB_HOTWORDS = 200
MAX_HUB_REPLACEMENT_GROUPS = 200
MAX_HUB_VARIANTS_PER_GROUP = 30
MAX_TERM_LEN = 64
MAX_META_STR_LEN = 80
MAX_META_YEAR_LEN = 16
MAX_META_LANG_LEN = 16
MAX_META_TAGS = 10
MAX_META_TAG_LEN = 24

_ALLOWED_HUB_TOP_KEYS = frozenset({"_meta", "hotwords", "replacements"})
_ALLOWED_HUB_META_KEYS = frozenset({"title", "author", "publication_year", "language", "tags"})
_ALLOWED_LOCAL_META_KEYS = frozenset(
    {"title", "author", "publication_year", "language", "tags", "hub_file", "hub_folder"}
)
_USER_EDITABLE_META_KEYS = ("title", "author", "publication_year", "language")
_WIN_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

# Unicode BiDi overrides/isolates & directionality marks (can spoof UI text)
_BIDI_CODEPOINTS = frozenset({
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # LRE, RLE, PDF, LRO, RLO
    0x2066, 0x2067, 0x2068, 0x2069,          # LRI, RLI, FSI, PDI
    0x200E, 0x200F, 0x061C,                  # LRM, RLM, ALM
})


def has_unsafe_chars(text: str) -> bool:
    """Linear-time check for ASCII control chars (0x00-0x1F, 0x7F) or BiDi overrides."""
    for ch in text:
        cp = ord(ch)
        if cp < 0x20 or cp == 0x7F or cp in _BIDI_CODEPOINTS:
            return True
    return False


def strip_unsafe_chars(text: str) -> str:
    """Linear-time removal of ASCII control chars (0x00-0x1F, 0x7F) and BiDi overrides."""
    return "".join(
        ch for ch in text
        if not (ord(ch) < 0x20 or ord(ch) == 0x7F or ord(ch) in _BIDI_CODEPOINTS)
    )


def _reject_json_constant(_token: str) -> Any:
    raise ValueError("Non-standard JSON numeric constants (NaN/Infinity) are not allowed.")


def parse_json_bytes_strict(raw: bytes, *, max_bytes: int) -> Any:
    """Parse UTF-8 JSON bytes with strict size, null-byte, nesting, and constant checks."""
    if len(raw) > max_bytes:
        raise ValueError(f"File exceeds {max_bytes} byte safety limit.")
    if b"\x00" in raw:
        raise ValueError("Null bytes are not allowed in JSON data.")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("File is not valid UTF-8.") from exc
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting depth is too deep.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON syntax.") from exc


def sanitize_dict_name(raw: str) -> str:
    """Turn user-typed dictionary names into safe .json filename stems (blocks traversal & reserved names)."""
    cleaned = re.sub(r"\s+", "_", str(raw or "").strip())
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", cleaned)
    stem = cleaned.strip("_-")[:48]
    if not stem or stem.upper() in _WIN_RESERVED_STEMS:
        return ""
    return stem


def clamp_hotword_weight(value: Any, default: float = DEFAULT_HOTWORD_WEIGHT) -> float:
    if isinstance(value, bool):
        w = default
    else:
        try:
            w = float(value)
        except (TypeError, ValueError):
            w = default
    if not math.isfinite(w):
        w = default
    return round(max(MIN_HOTWORD_WEIGHT, min(MAX_HOTWORD_WEIGHT, w)), 2)


def sanitize_publication_year(raw: Any) -> str:
    """Normalize an optional publication_year (string or positive int) to a clean bounded string."""
    if raw is None or isinstance(raw, bool):
        return ""
    if isinstance(raw, int):
        return str(raw) if 1 <= raw <= 9999 else ""
    if isinstance(raw, str):
        return strip_unsafe_chars(raw).strip()[:MAX_META_YEAR_LEN]
    return ""


def build_serialized_meta(meta: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Return a JSON-ready _meta dict with standard optional placeholders always present."""
    src = meta if isinstance(meta, dict) else {}
    out: dict[str, Any] = {
        "title": str(src.get("title") or ""),
        "author": str(src.get("author") or ""),
        "publication_year": str(src.get("publication_year") or ""),
        "language": str(src.get("language") or ""),
    }
    for k in ("tags", "hub_file", "hub_folder"):
        if k in src and src[k]:
            out[k] = list(src[k]) if isinstance(src[k], list) else src[k]
    return out


def sanitize_meta(raw: Any, *, allow_hub_fields: bool = True) -> dict[str, Any]:
    """Keep only allowlisted, bounded, control-char-free metadata fields."""
    if not isinstance(raw, dict):
        return {}
    allowed = _ALLOWED_LOCAL_META_KEYS if allow_hub_fields else _ALLOWED_HUB_META_KEYS
    out: dict[str, Any] = {}
    for k in ("title", "author", "hub_file", "hub_folder"):
        if k in allowed and isinstance(raw.get(k), str):
            clean = strip_unsafe_chars(raw[k]).strip()[:MAX_META_STR_LEN]
            if clean:
                out[k] = clean
    if "publication_year" in allowed:
        clean_year = sanitize_publication_year(raw.get("publication_year"))
        if clean_year:
            out["publication_year"] = clean_year
    if "language" in allowed and isinstance(raw.get("language"), str):
        clean_lang = strip_unsafe_chars(raw["language"]).strip()[:MAX_META_LANG_LEN]
        if clean_lang:
            out["language"] = clean_lang
    if "tags" in allowed and isinstance(raw.get("tags"), list):
        tags: list[str] = []
        for item in raw["tags"]:
            if not isinstance(item, str):
                continue
            clean_tag = strip_unsafe_chars(item).strip()[:MAX_META_TAG_LEN]
            if clean_tag and clean_tag not in tags:
                tags.append(clean_tag)
            if len(tags) >= MAX_META_TAGS:
                break
        if tags:
            out["tags"] = tags
    return out


def validate_hub_dictionary(
    payload: Any,
) -> tuple[dict[str, Any], dict[str, float], dict[str, list[str]]]:
    """
    Strict fail-closed allowlist verification for untrusted Dictionary Hub downloads.
    Requires the unified MynaRead format ({_meta?, hotwords?, replacements?}) and
    rejects unknown keys, type confusion, NaN/Inf/bool weights, control/BiDi chars,
    and excessive lengths/counts without echoing untrusted input in errors.
    """
    if not isinstance(payload, dict):
        raise ValueError("Invalid dictionary format: root must be a JSON object.")

    unknown_top = set(payload.keys()) - _ALLOWED_HUB_TOP_KEYS
    if unknown_top:
        raise ValueError(
            "Invalid dictionary format: only '_meta', 'hotwords', and 'replacements' keys are allowed."
        )

    # 1. Validate optional _meta
    raw_meta = payload.get("_meta")
    clean_meta: dict[str, Any] = {}
    if raw_meta is not None:
        if not isinstance(raw_meta, dict):
            raise ValueError("Invalid dictionary format: '_meta' must be an object.")
        if set(raw_meta.keys()) - _ALLOWED_HUB_META_KEYS:
            raise ValueError("Invalid dictionary format: unsupported key in '_meta'.")
        for field, max_len in (("title", MAX_META_STR_LEN), ("author", MAX_META_STR_LEN), ("language", MAX_META_LANG_LEN)):
            if field in raw_meta:
                val = raw_meta[field]
                if val is None:
                    continue
                if not isinstance(val, str):
                    raise ValueError(f"Invalid dictionary format: '_meta.{field}' must be a string.")
                if len(val) > max_len or has_unsafe_chars(val):
                    raise ValueError(f"Invalid dictionary format: '_meta.{field}' is too long or contains disallowed characters.")
                stripped = val.strip()
                if stripped:
                    clean_meta[field] = stripped
        if "publication_year" in raw_meta:
            val = raw_meta["publication_year"]
            if val is None:
                pass
            elif isinstance(val, bool):
                raise ValueError("Invalid dictionary format: '_meta.publication_year' must be a string or integer.")
            elif isinstance(val, int):
                if not (1 <= val <= 9999):
                    raise ValueError("Invalid dictionary format: '_meta.publication_year' is out of range.")
                clean_meta["publication_year"] = str(val)
            elif isinstance(val, str):
                if len(val) > MAX_META_YEAR_LEN or has_unsafe_chars(val):
                    raise ValueError(
                        "Invalid dictionary format: '_meta.publication_year' is too long or contains disallowed characters."
                    )
                stripped_year = val.strip()
                if stripped_year:
                    clean_meta["publication_year"] = stripped_year
            else:
                raise ValueError("Invalid dictionary format: '_meta.publication_year' must be a string or integer.")
        if "tags" in raw_meta:
            raw_tags = raw_meta["tags"]
            if not isinstance(raw_tags, list) or len(raw_tags) > MAX_META_TAGS:
                raise ValueError(f"Invalid dictionary format: '_meta.tags' must be a list of at most {MAX_META_TAGS} strings.")
            clean_tags: list[str] = []
            for item in raw_tags:
                if not isinstance(item, str) or len(item) > MAX_META_TAG_LEN or has_unsafe_chars(item):
                    raise ValueError("Invalid dictionary format: invalid entry in '_meta.tags'.")
                t = item.strip()
                if t and t not in clean_tags:
                    clean_tags.append(t)
            if clean_tags:
                clean_meta["tags"] = clean_tags

    # 2. Validate optional hotwords
    raw_hw = payload.get("hotwords")
    clean_hw: dict[str, float] = {}
    if raw_hw is not None:
        if not isinstance(raw_hw, dict):
            raise ValueError("Invalid dictionary format: 'hotwords' must be an object.")
        if len(raw_hw) > MAX_HUB_HOTWORDS:
            raise ValueError(f"Invalid dictionary format: too many hotwords (max {MAX_HUB_HOTWORDS}).")
        for k, v in raw_hw.items():
            if not isinstance(k, str):
                raise ValueError("Invalid dictionary format: hotword keys must be strings.")
            if len(k) > MAX_TERM_LEN or has_unsafe_chars(k) or ":" in k:
                raise ValueError("Invalid dictionary format: hotword contains disallowed characters or exceeds length limit.")
            word = re.sub(r"\s+", " ", k.strip())
            if not word:
                raise ValueError("Invalid dictionary format: empty hotword key.")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("Invalid dictionary format: hotword weight must be a number.")
            fv = float(v)
            if not math.isfinite(fv) or fv < MIN_HOTWORD_WEIGHT or fv > MAX_HOTWORD_WEIGHT:
                raise ValueError(
                    f"Invalid dictionary format: hotword weight must be between {MIN_HOTWORD_WEIGHT} and {MAX_HOTWORD_WEIGHT}."
                )
            clean_hw[word] = round(fv, 2)

    # 3. Validate optional replacements
    raw_rules = payload.get("replacements")
    clean_rules: dict[str, list[str]] = {}
    if raw_rules is not None:
        if not isinstance(raw_rules, dict):
            raise ValueError("Invalid dictionary format: 'replacements' must be an object.")
        if len(raw_rules) > MAX_HUB_REPLACEMENT_GROUPS:
            raise ValueError(
                f"Invalid dictionary format: too many replacement groups (max {MAX_HUB_REPLACEMENT_GROUPS})."
            )
        for right, wrongs in raw_rules.items():
            if not isinstance(right, str):
                raise ValueError("Invalid dictionary format: replacement keys must be strings.")
            if len(right) > MAX_TERM_LEN or has_unsafe_chars(right):
                raise ValueError("Invalid dictionary format: replacement target contains disallowed characters or exceeds length limit.")
            clean_right = right.strip()
            if not clean_right:
                raise ValueError("Invalid dictionary format: empty replacement target.")
            if not isinstance(wrongs, list) or not wrongs or len(wrongs) > MAX_HUB_VARIANTS_PER_GROUP:
                raise ValueError(
                    f"Invalid dictionary format: each replacement must be a non-empty list (max {MAX_HUB_VARIANTS_PER_GROUP} variants)."
                )
            clean_wrongs: list[str] = []
            for w in wrongs:
                if not isinstance(w, str) or len(w) > MAX_TERM_LEN or has_unsafe_chars(w):
                    raise ValueError("Invalid dictionary format: replacement variant contains disallowed characters or exceeds length limit.")
                cw = w.strip()
                if not cw:
                    raise ValueError("Invalid dictionary format: empty replacement variant.")
                clean_wrongs.append(cw)
            clean_rules[clean_right] = clean_wrongs

    norm_hw = normalize_hotwords(clean_hw)
    norm_rules = normalize_dict_rules({"replacements": clean_rules}) if clean_rules else {}
    if not norm_hw and not norm_rules:
        raise ValueError("Invalid dictionary format: dictionary must contain at least one hotword or replacement rule.")

    return clean_meta, norm_hw, norm_rules


def normalize_hotwords(raw: Any) -> dict[str, float]:
    """Normalize hotwords into {phrase: clamped_float_weight}, deduped case-insensitively."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    seen: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        # Strip control/BiDi characters and characters that would break sherpa-onnx's "tokens :weight" line format
        word = strip_unsafe_chars(re.sub(r"[\r\n:]+", " ", k)).strip()
        word = re.sub(r"\s+", " ", word)[:MAX_TERM_LEN].strip()
        if not word:
            continue
        low = word.lower()
        weight = clamp_hotword_weight(v)
        if low in seen:
            out[seen[low]] = weight
        else:
            if len(out) >= MAX_DICT_ENTRIES:
                break
            seen[low] = word
            out[word] = weight
    return out


def normalize_dict_rules(raw: Any) -> dict[str, list[str]]:
    """
    Normalize replacement rules into {correct_word: [wrong1, wrong2, ...]}.
    Supports:
      - Unified format:     {"replacements": {"Emiko": ["amiko", "amico"]}, ...}
      - Grouped format:     {"Emiko": ["amiko", "amico"]}
      - Legacy flat format: {"guy jin": "gaijin"}
    """
    if not isinstance(raw, dict):
        return {}

    source = raw.get("replacements", {}) if ("replacements" in raw or "hotwords" in raw) else raw
    if not isinstance(source, dict):
        return {}

    grouped: dict[str, list[str]] = {}
    right_lookup: dict[str, str] = {}
    seen_wrongs: set[str] = set()

    def _add(right: str, wrong: str) -> None:
        r = strip_unsafe_chars(right).strip()[:MAX_TERM_LEN].strip()
        w = strip_unsafe_chars(wrong).strip()[:MAX_TERM_LEN].strip()
        if not r or not w:
            return
        w_low = w.lower()
        if w_low in seen_wrongs:
            return
        canon_key = r.lower()
        if canon_key not in right_lookup and len(grouped) >= MAX_DICT_ENTRIES:
            return
        seen_wrongs.add(w_low)
        canon = right_lookup.setdefault(canon_key, r)
        grouped.setdefault(canon, []).append(w)

    for k, v in source.items():
        if not isinstance(k, str) or k in ("_meta", "hotwords"):
            continue
        if isinstance(v, list):
            for w in v:
                if isinstance(w, str):
                    _add(k, w)
        elif isinstance(v, str):
            _add(v, k)

    return grouped


def normalize_dict_data(raw: Any) -> tuple[dict[str, Any], dict[str, float], dict[str, list[str]]]:
    """Return (meta, hotwords, replacements) from unified, grouped, or legacy flat JSON."""
    if not isinstance(raw, dict):
        return {}, {}, {}
    meta = sanitize_meta(raw.get("_meta"), allow_hub_fields=True)
    hotwords = normalize_hotwords(raw.get("hotwords"))
    replacements = normalize_dict_rules(raw)
    return meta, hotwords, replacements


def load_tokens_vocab(tokens_path: str | Path) -> set[str]:
    """Load the token strings from a sherpa-onnx tokens.txt file."""
    path = Path(tokens_path)
    if not path.exists():
        return set()
    vocab: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if " " in line:
            tok = line.rsplit(" ", 1)[0]
            if tok:
                vocab.add(tok)
    return vocab


def encode_hotword_bpe(word: str, vocab: set[str], prefix: str = "\u2581") -> str:
    """
    Encode a hotword/phrase into space-separated SentencePiece subwords using tokens.txt.
    Uses greedy longest-match (no bpe.model required). Returns '' if unencodable.
    """
    raw = re.sub(r"[\r\n:]+", " ", str(word or "")).strip()
    if not raw or not vocab:
        return ""
    normalized = prefix + re.sub(r"\s+", prefix, raw)

    def _greedy(text: str) -> str:
        pieces: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            matched: Optional[str] = None
            for j in range(n, i, -1):
                cand = text[i:j]
                if cand in vocab:
                    matched = cand
                    i = j
                    break
            if matched is None:
                return ""
            pieces.append(matched)
        return " ".join(pieces)

    return _greedy(normalized) or _greedy(normalized.lower())


def format_sherpa_hotwords(
    hotwords: dict[str, float],
    vocab: set[str],
    prefix: str = "\u2581",
) -> str:
    """Format {phrase: weight} into sherpa-onnx's multiline '▁E mi ko :2.5' payload."""
    if not hotwords or not vocab:
        return ""
    lines: list[str] = []
    for phrase, weight in hotwords.items():
        encoded = encode_hotword_bpe(phrase, vocab, prefix=prefix)
        if encoded:
            lines.append(f"{encoded} :{clamp_hotword_weight(weight):g}")
    return "\n".join(lines)


def compile_replacement_rules(
    rules: dict[str, list[str]],
) -> Optional[tuple[re.Pattern[str], dict[str, str]]]:
    """Compile all replacement variants into a single longest-first regex pass (prevents expansion bombs)."""
    lookup: dict[str, str] = {}
    phrases: list[str] = []
    for right, wrongs in rules.items():
        r = str(right).strip()
        if not r:
            continue
        for wrong in wrongs:
            w = str(wrong).strip()
            if not w:
                continue
            key = w.lower()
            if key not in lookup:
                lookup[key] = r
                phrases.append(w)
    if not phrases:
        return None
    phrases.sort(key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(p) for p in phrases) + r")(?!\w)",
        re.IGNORECASE,
    )
    return pattern, lookup


def apply_replacement_rules(
    text: str,
    compiled: Optional[tuple[re.Pattern[str], dict[str, str]]],
) -> str:
    if not text or not compiled:
        return text
    pat, lookup = compiled

    def _repl(m: re.Match[str]) -> str:
        matched = m.group(0)
        dst = lookup.get(matched.lower())
        if dst is None:
            return matched
        if any(c.isupper() for c in dst):
            return dst
        if matched.isupper() and len(matched) > 1:
            return dst.upper()
        if matched[:1].isupper():
            return dst[:1].upper() + dst[1:]
        return dst

    return pat.sub(_repl, text)


def default_dictionary_data() -> dict[str, Any]:
    """Return the built-in starter dictionary (Moby-Dick, 1851) for example.json."""
    return {
        "_meta": {
            "title": "Moby-Dick",
            "author": "Herman Melville",
            "publication_year": "1851",
            "language": "en",
        },
        "hotwords": {
            "Ahab": 2.5,
            "Bildad": 2.5,
            "Bulkington": 2.5,
            "Cetology": 2.5,
            "Daggoo": 2.5,
            "Fedallah": 2.5,
            "harpooneer": 2.5,
            "Ishmael": 2.5,
            "Jeroboam": 2.5,
            "Mapple": 2.5,
            "Nantucket": 2.5,
            "Peleg": 2.5,
            "Pequod": 2.5,
            "Queequeg": 2.5,
            "Starbuck": 2.5,
            "Tashtego": 2.5,
        },
        "replacements": {
            "Queequeg": ["quick wig", "queek weg", "kwee kweg", "quig weg"],
            "Pequod": ["peapod", "pee quad", "p quad"],
            "Tashtego": ["tash tego", "tosh tego", "tash to go"],
            "Daggoo": ["da goo", "dagoo"],
            "Fedallah": ["fed alla", "fay dalla", "fed ala"],
            "Bildad": ["bill dad", "build dad"],
            "Peleg": ["pee leg", "pay leg"],
            "Ishmael": ["ish mail", "ish male"],
            "Father Mapple": ["father maple", "father mapel"],
            "Jeroboam": ["jero boam", "jerry boam"],
            "harpooneer": ["harpoon ear", "harpooner"],
        },
    }


class DictionaryManager:
    def __init__(
        self,
        dictionaries_dir: Path,
        default_dict: str = "example",
    ) -> None:
        self.dictionaries_dir = Path(dictionaries_dir)
        self.dictionaries_dir.mkdir(parents=True, exist_ok=True)

        self.active_name: str = ""
        self.active_meta: dict[str, Any] = {}
        self.active_hotwords: dict[str, float] = {}
        self.active_rules: dict[str, list[str]] = {}
        self._compiled: Optional[tuple[re.Pattern[str], dict[str, str]]] = None
        self._hotwords_version = 0
        self._last_dict_file = self.dictionaries_dir / ".last_dict"
        self._default_dict = sanitize_dict_name(default_dict) if default_dict else ""

        self.ensure_default_dict()

        initial_dict: Optional[str] = None
        if self._last_dict_file.exists():
            try:
                saved = self._last_dict_file.read_text(encoding="utf-8").strip()
            except OSError:
                saved = ""
            if saved == "":
                initial_dict = ""  # User explicitly chose "None (Off)"
            else:
                safe_saved = sanitize_dict_name(saved)
                if safe_saved and self._path(safe_saved).exists():
                    initial_dict = safe_saved

        if initial_dict is None:
            if self._default_dict:
                if not self._path(self._default_dict).exists():
                    self._write_json_atomic(
                        self._path(self._default_dict),
                        self._starter_payload(self._default_dict),
                    )
                initial_dict = self._default_dict
            else:
                initial_dict = ""

        self.select(initial_dict)

    @staticmethod
    def _starter_payload(name: str) -> dict[str, Any]:
        if name == "example":
            return default_dictionary_data()
        return {"_meta": build_serialized_meta(), "hotwords": {}, "replacements": {}}

    def ensure_default_dict(self) -> None:
        """Ensure example.json exists when configured with default_dict='example'."""
        if self._default_dict != "example":
            return
        path = self._path("example")
        if not path.exists():
            self._write_json_atomic(path, default_dictionary_data())
    # ------------------------------------------------------------------
    # Internal file helpers
    # ------------------------------------------------------------------

    def _path(self, name: str) -> Path:
        safe = sanitize_dict_name(name)
        if not safe:
            raise ValueError("Invalid dictionary name")
        candidate = self.dictionaries_dir / f"{safe}.json"
        if candidate.is_symlink():
            raise ValueError("Symlinks are not allowed inside dictionaries folder")
        path = candidate.resolve()
        if path.parent != self.dictionaries_dir.resolve():
            raise ValueError("Invalid dictionary path")
        return path

    @staticmethod
    def _read_json_safe(path: Path) -> Any:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Dictionary file is not a regular file.")
        st = path.stat()
        if st.st_size > MAX_LOCAL_DICT_BYTES:
            raise ValueError(f"Dictionary file exceeds {MAX_LOCAL_DICT_BYTES // 1024} KB safety limit.")
        return parse_json_bytes_strict(path.read_bytes(), max_bytes=MAX_LOCAL_DICT_BYTES)

    @staticmethod
    def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def _save_last_dict(self, name: str) -> None:
        try:
            tmp = self._last_dict_file.with_suffix(".tmp")
            tmp.write_text(str(name or ""), encoding="utf-8")
            os.replace(tmp, self._last_dict_file)
        except OSError:
            pass

    def _serialize_active(self) -> dict[str, Any]:
        return {
            "_meta": build_serialized_meta(self.active_meta),
            "hotwords": dict(self.active_hotwords),
            "replacements": {k: list(v) for k, v in self.active_rules.items()},
        }

    def _save_active(self) -> None:
        self._write_json_atomic(self._path(self.active_name), self._serialize_active())
        self._compiled = compile_replacement_rules(self.active_rules)

    # ------------------------------------------------------------------
    # Local dictionary management
    # ------------------------------------------------------------------

    def list_dictionaries(self) -> list[str]:
        self.dictionaries_dir.mkdir(parents=True, exist_ok=True)
        base = self.dictionaries_dir.resolve()
        names: list[str] = []
        for p in self.dictionaries_dir.glob("*.json"):
            if p.is_symlink() or not p.is_file():
                continue
            try:
                if p.resolve().parent != base:
                    continue
            except OSError:
                continue
            names.append(p.stem)
        return sorted(names)

    def state_fields(self) -> dict[str, Any]:
        return {
            "dict": self.active_name,
            "dicts": self.list_dictionaries(),
            "dict_meta": build_serialized_meta(self.active_meta) if self.active_name else {},
            "dict_hotwords": dict(self.active_hotwords),
            "dict_rules": {k: list(v) for k, v in self.active_rules.items()},
        }

    def update_meta(self, meta_patch: Any) -> dict[str, Any]:
        """Update user-editable metadata fields on the active dictionary and persist to disk."""
        if not self.active_name or not isinstance(meta_patch, dict):
            return build_serialized_meta(self.active_meta) if self.active_name else {}
        merged = dict(self.active_meta)
        for key in _USER_EDITABLE_META_KEYS:
            if key not in meta_patch:
                continue
            val = meta_patch[key]
            if val is None or (isinstance(val, str) and not val.strip()):
                merged.pop(key, None)
            else:
                merged[key] = val
        self.active_meta = sanitize_meta(merged, allow_hub_fields=True)
        self._save_active()
        return build_serialized_meta(self.active_meta)

    def select(self, name: str) -> str:
        if not name:
            self.active_name = ""
            self.active_meta = {}
            self.active_hotwords = {}
            self.active_rules = {}
            self._compiled = None
            self._hotwords_version += 1
            self._save_last_dict("")
            return ""
        safe = sanitize_dict_name(name)
        if safe == "example" and self._default_dict == "example":
            self.ensure_default_dict()
        path = self._path(safe)
        if not path.exists():
            self.active_name = ""
            self.active_meta = {}
            self.active_hotwords = {}
            self.active_rules = {}
            self._compiled = None
            self._hotwords_version += 1
            self._save_last_dict("")
            return ""
        try:
            loaded = self._read_json_safe(path)
        except Exception:
            loaded = {}
        meta, hotwords, rules = normalize_dict_data(loaded)
        self.active_name = safe
        self.active_meta = meta
        self.active_hotwords = hotwords
        self.active_rules = rules
        self._compiled = compile_replacement_rules(self.active_rules)
        self._hotwords_version += 1
        self._save_last_dict(safe)
        return safe

    def _check_dict_file_quota(self, target: Path) -> None:
        if target.exists():
            return
        if len(self.list_dictionaries()) >= MAX_DICTIONARY_FILES:
            raise ValueError(f"Dictionary limit reached ({MAX_DICTIONARY_FILES} files max).")

    def create(self, name: str) -> str:
        safe = sanitize_dict_name(name)
        if not safe:
            raise ValueError("Invalid dictionary name")
        path = self._path(safe)
        if not path.exists():
            self._check_dict_file_quota(path)
            self._write_json_atomic(
                path,
                {"_meta": build_serialized_meta(), "hotwords": {}, "replacements": {}},
            )
        self.select(safe)
        return safe

    def delete(self, name: str) -> str:
        safe = sanitize_dict_name(name)
        if not safe:
            return ""
        path = self._path(safe)
        if path.exists():
            path.unlink()
        if self.active_name == safe:
            self.select("")
        if safe == "example" and self._default_dict == "example":
            self.ensure_default_dict()
        return safe

    def refresh(self) -> tuple[str, list[str]]:
        """Re-scan dictionaries_dir and reload the active dictionary from disk."""
        self.ensure_default_dict()
        if self.active_name:
            self.select(self.active_name)
        return self.active_name, self.list_dictionaries()

    # ------------------------------------------------------------------
    # Hotword CRUD & sherpa-onnx formatting
    # ------------------------------------------------------------------

    @property
    def hotwords_version(self) -> int:
        return self._hotwords_version

    def add_hotword(self, word: str, weight: Any = DEFAULT_HOTWORD_WEIGHT) -> Optional[tuple[str, float]]:
        clean = strip_unsafe_chars(re.sub(r"[\r\n:]+", " ", str(word or ""))).strip()
        clean = re.sub(r"\s+", " ", clean)[:MAX_TERM_LEN].strip()
        if not clean:
            return None
        w = clamp_hotword_weight(weight)

        if not self.active_name:
            self.create(self._default_dict or "example")

        hw = dict(self.active_hotwords)
        existing_key = next((k for k in hw if k.lower() == clean.lower()), None)
        if existing_key is not None and existing_key != clean:
            del hw[existing_key]
        hw[clean] = w
        self.active_hotwords = hw
        self._hotwords_version += 1
        self._save_active()
        return clean, w

    def remove_hotword(self, word: str) -> bool:
        target = str(word or "").strip()
        if not self.active_name or not target:
            return False
        key = next((k for k in self.active_hotwords if k.lower() == target.lower()), None)
        if key is None:
            return False
        hw = dict(self.active_hotwords)
        del hw[key]
        self.active_hotwords = hw
        self._hotwords_version += 1
        self._save_active()
        return True

    def format_sherpa_hotwords(self, vocab: set[str], prefix: str = "\u2581") -> str:
        return format_sherpa_hotwords(self.active_hotwords, vocab, prefix=prefix)

    # ------------------------------------------------------------------
    # Replacement rule CRUD
    # ------------------------------------------------------------------

    def add_rule(self, raw_wrong: Any, right: str) -> Optional[tuple[list[str], str]]:
        """Add comma-separated or list wrong variants into the grouped entry for `right`."""
        if isinstance(raw_wrong, list):
            variants = [
                strip_unsafe_chars(str(w)).strip()[:MAX_TERM_LEN].strip()
                for w in raw_wrong
                if strip_unsafe_chars(str(w)).strip()[:MAX_TERM_LEN].strip()
            ]
        else:
            variants = [
                strip_unsafe_chars(p).strip()[:MAX_TERM_LEN].strip()
                for p in str(raw_wrong).split(",")
                if strip_unsafe_chars(p).strip()[:MAX_TERM_LEN].strip()
            ]
        r = strip_unsafe_chars(str(right)).strip()[:MAX_TERM_LEN].strip()
        if not variants or not r:
            return None

        if not self.active_name:
            self.create(self._default_dict or "example")

        rules = {k: list(v) for k, v in self.active_rules.items()}
        canon_right = next((k for k in rules if k.lower() == r.lower()), r)
        new_lows = {w.lower() for w in variants}

        # Remove these wrong variants from any other group so rules never collide
        for k in list(rules.keys()):
            rules[k] = [w for w in rules[k] if w.lower() not in new_lows]
            if not rules[k] and k != canon_right:
                del rules[k]

        existing = rules.get(canon_right, [])
        existing_lows = {w.lower() for w in existing}
        for w in variants:
            if w.lower() not in existing_lows:
                existing.append(w)
                existing_lows.add(w.lower())
        rules[canon_right] = existing

        self.active_rules = rules
        self._save_active()
        return variants, canon_right

    def remove_rule(self, right: str, wrong: str) -> bool:
        r = str(right).strip()
        w = str(wrong).strip()
        if not self.active_name or r not in self.active_rules:
            return False
        rules = {k: list(v) for k, v in self.active_rules.items()}
        before = len(rules[r])
        rules[r] = [item for item in rules[r] if item != w]
        if len(rules[r]) == before:
            return False
        if not rules[r]:
            del rules[r]
        self.active_rules = rules
        self._save_active()
        return True

    def remove_group(self, right: str) -> bool:
        r = str(right).strip()
        if not self.active_name or r not in self.active_rules:
            return False
        rules = {k: list(v) for k, v in self.active_rules.items()}
        del rules[r]
        self.active_rules = rules
        self._save_active()
        return True

    def apply(self, text: str) -> str:
        return apply_replacement_rules(text, self._compiled)

    def install_dictionary(
        self,
        entry_id: str,
        r_meta: dict[str, Any],
        r_hw: dict[str, float],
        r_rules: dict[str, list[str]],
        merge: bool = True,
        select: bool = True,
    ) -> dict[str, Any]:
        """Atomically install (or merge) a dictionary into dictionaries_dir."""
        safe_id = sanitize_dict_name(entry_id)
        if not safe_id:
            raise ValueError("Invalid dictionary ID")

        target = self._path(safe_id)
        merged_meta = dict(r_meta)
        merged_hw = dict(r_hw)
        merged_rules = {k: list(v) for k, v in r_rules.items()}
        existed = target.exists()
        if not existed:
            self._check_dict_file_quota(target)

        if merge and existed:
            try:
                local_raw = self._read_json_safe(target)
                l_meta, l_hw, l_rules = normalize_dict_data(local_raw)
            except Exception:
                l_meta, l_hw, l_rules = {}, {}, {}

            merged_meta = {**r_meta, **l_meta}

            # Local hotword weights win if the user tuned them already
            combined_hw = dict(r_hw)
            hw_lower_to_key = {k.lower(): k for k in combined_hw}
            for k, v in l_hw.items():
                if k.lower() in hw_lower_to_key:
                    del combined_hw[hw_lower_to_key[k.lower()]]
                combined_hw[k] = v
            merged_hw = normalize_hotwords(combined_hw)

            combined_rules: dict[str, list[str]] = {k: list(v) for k, v in l_rules.items()}
            for right, wrongs in r_rules.items():
                combined_rules.setdefault(right, []).extend(wrongs)
            merged_rules = normalize_dict_rules({"replacements": combined_rules})

        out_obj: dict[str, Any] = {
            "_meta": build_serialized_meta(merged_meta),
            "hotwords": merged_hw,
            "replacements": merged_rules,
        }

        self._write_json_atomic(target, out_obj)
        if select:
            self.select(safe_id)

        return {
            "id": safe_id,
            "entries": len(merged_rules),
            "hotwords": len(merged_hw),
            "merged": bool(merge and existed),
        }

    def export_dictionary(self, name: str) -> tuple[dict[str, Any], dict[str, float], dict[str, list[str]]]:
        """Return (meta, hotwords, replacements) for a local dictionary by name."""
        safe = sanitize_dict_name(name)
        if safe and safe == self.active_name:
            return dict(self.active_meta), dict(self.active_hotwords), {k: list(v) for k, v in self.active_rules.items()}
        if safe and self._path(safe).exists():
            try:
                return normalize_dict_data(self._read_json_safe(self._path(safe)))
            except Exception:
                return {}, {}, {}
        return {}, {}, {}