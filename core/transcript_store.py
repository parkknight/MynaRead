"""
MynaRead — Locked Transcript Storage, Quota Enforcement & Interval Merging

Handles safe filename resolution inside transcripts/, symlink/traversal guards,
file/size quota checks, atomic saves, interval-aware autosave merging, listing,
and JSON loading validation.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional

from core.dictionary_manager import parse_json_bytes_strict, strip_unsafe_chars

# ------------------------------------------------------------------------------
# Transcript Limits & Filename Guards
# ------------------------------------------------------------------------------

TRANSCRIPTS_MAX_FILES = 10_000
TRANSCRIPTS_MAX_TOTAL_BYTES = 500 * 1024 * 1024    # 500 MB
TRANSCRIPTS_LIST_UI_LIMIT = 500                    # Max items returned to UI drawer (newest first)
TRANSCRIPTS_META_PARSE_LIMIT = 150                 # Parse title/line-count for newest N files
TRANSCRIPTS_META_MAX_BYTES = 2 * 1024 * 1024       # Skip metadata preview parse for files > 2 MB
MAX_TRANSCRIPT_FILE_BYTES = 50 * 1024 * 1024       # 50 MB per transcript file
MAX_TRANSCRIPT_CAPTIONS = 50_000                   # Cap on captions per loaded/merged transcript
MAX_TRANSCRIPT_TOTAL_CHARS = 5_000_000             # Cap on total caption text chars per transcript
MAX_TRANSCRIPT_CHAPTERS = 500                      # Cap on chapter entries
MAX_CAPTION_TEXT_LEN = 2000
MAX_CHAPTER_TITLE_LEN = 200
MAX_MODEL_NAME_LEN = 80
MAX_SOURCE_LEN = 64
AUTOSAVE_INTERVAL_SEC = 30.0

_WIN_BAD_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WIN_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def safe_filename_stem(raw: str, fallback: str = "transcript") -> str:
    cleaned = _WIN_BAD_CHARS_RE.sub(" ", str(raw or "")).strip()
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._- ")
    stem = cleaned[:64] or fallback
    if stem.split(".", 1)[0].upper() in _WIN_RESERVED_STEMS:
        return fallback
    return stem


def ranges_overlap(st1: float, et1: float, st2: float, et2: float) -> bool:
    """Return True if two [start, end] time ranges overlap."""
    if st1 == et1 or st2 == et2:
        return (et1 >= st2 - 0.05) and (st1 <= et2 + 0.05)
    return (et1 > st2) and (st1 < et2)


# ------------------------------------------------------------------------------
# Path Safety, Quotas & Directory Listing
# ------------------------------------------------------------------------------

def safe_transcript_path(
    transcripts_dir: Path,
    raw_name: str,
    allow_existing: bool = True,
) -> Path:
    """Strictly resolve a transcript filename inside transcripts_dir (blocks traversal/symlinks/reserved)."""
    name = str(raw_name or "").strip()
    if not name or "\x00" in name or "/" in name or "\\" in name or ".." in name:
        raise ValueError("Invalid filename (must stay inside transcripts folder)")
    if not name.lower().endswith(".json"):
        name = f"{name}.json"

    stem_check = name[:-5].strip()
    if not stem_check or stem_check.split(".", 1)[0].upper() in _WIN_RESERVED_STEMS:
        raise ValueError("Invalid or reserved filename")

    base = transcripts_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)

    if allow_existing:
        candidate = base / name
        if candidate.is_symlink():
            raise ValueError("Symlinks are not allowed inside transcripts folder")
        exact = candidate.resolve()
        if exact.parent == base and exact.is_file():
            return exact

    safe_stem = safe_filename_stem(stem_check, fallback="")
    if not safe_stem:
        raise ValueError("Invalid filename")
    candidate = base / f"{safe_stem}.json"
    if candidate.is_symlink():
        raise ValueError("Symlinks are not allowed inside transcripts folder")
    path = candidate.resolve()
    if path.parent != base:
        raise ValueError("Invalid transcript path")
    return path


def read_transcript_file(
    transcripts_dir: Path,
    raw_name: str,
    *,
    max_bytes: int = MAX_TRANSCRIPT_FILE_BYTES,
) -> tuple[Path, Any]:
    """Safely resolve, check size/symlinks, and strictly parse a transcript JSON file."""
    path = safe_transcript_path(transcripts_dir, raw_name, allow_existing=True)
    if path.is_symlink():
        raise ValueError("Symlinks are not allowed inside transcripts folder")
    if not path.is_file():
        raise FileNotFoundError(f"Not found: {path.name}")
    try:
        st = path.stat()
    except OSError as exc:
        raise ValueError("Could not read transcript file.") from exc
    if st.st_size > max_bytes:
        max_mb = max(1, max_bytes // (1024 * 1024))
        raise ValueError(f"Transcript file exceeds {max_mb} MB limit")
    raw_bytes = path.read_bytes()
    return path, parse_json_bytes_strict(raw_bytes, max_bytes=max_bytes)


def check_transcript_quota(
    transcripts_dir: Path,
    target: Path,
    new_bytes: int,
    *,
    max_files: int = TRANSCRIPTS_MAX_FILES,
    max_total_bytes: int = TRANSCRIPTS_MAX_TOTAL_BYTES,
) -> None:
    base = transcripts_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)

    existing_count = 0
    total_bytes = 0
    target_exists = False
    target_old_size = 0

    for p in base.glob("*.json"):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            resolved = p.resolve()
            if resolved.parent != base:
                continue
            sz = p.stat().st_size
        except OSError:
            continue
        existing_count += 1
        total_bytes += sz
        if resolved == target:
            target_exists = True
            target_old_size = sz

    projected_count = existing_count if target_exists else existing_count + 1
    projected_bytes = (total_bytes - target_old_size) + new_bytes
    if projected_count > max_files:
        raise ValueError(f"Transcript limit reached ({max_files:,} files max).")
    if projected_bytes > max_total_bytes:
        max_mb = max_total_bytes // (1024 * 1024)
        raise ValueError(f"Transcript folder size limit reached ({max_mb} MB max).")


def list_transcripts(
    transcripts_dir: Path,
    *,
    ui_limit: int = TRANSCRIPTS_LIST_UI_LIMIT,
    meta_parse_limit: int = TRANSCRIPTS_META_PARSE_LIMIT,
    max_files: int = TRANSCRIPTS_MAX_FILES,
    max_total_bytes: int = TRANSCRIPTS_MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    """List *.json files strictly inside transcripts_dir (newest first, symlinks skipped)."""
    base = transcripts_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for p in base.glob("*.json"):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            resolved = p.resolve()
            if resolved.parent != base:
                continue
            st = p.stat()
        except OSError:
            continue
        total_bytes += st.st_size
        rows.append((st.st_mtime, st.st_size, resolved))

    rows.sort(key=lambda x: x[0], reverse=True)
    total_count = len(rows)

    items: list[dict[str, Any]] = []
    for idx, (mtime, size, path) in enumerate(rows[:ui_limit]):
        title = ""
        count: Optional[int] = None
        if idx < meta_parse_limit and size <= TRANSCRIPTS_META_MAX_BYTES:
            try:
                data = parse_json_bytes_strict(path.read_bytes(), max_bytes=TRANSCRIPTS_META_MAX_BYTES)
                if isinstance(data, dict):
                    raw_title = data.get("title")
                    if isinstance(raw_title, str):
                        title = strip_unsafe_chars(raw_title).strip()[:MAX_CHAPTER_TITLE_LEN]
                    caps = data.get("captions")
                    if isinstance(caps, list):
                        count = len(caps)
            except Exception:
                continue
        items.append({
            "name": path.name,
            "title": title,
            "count": count,
            "size": size,
            "modified": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
        })

    return {
        "items": items,
        "total_count": total_count,
        "total_bytes": total_bytes,
        "truncated": total_count > ui_limit,
        "max_files": max_files,
        "max_mb": max_total_bytes // (1024 * 1024),
    }


# ------------------------------------------------------------------------------
# Serialization, Merging & Loading
# ------------------------------------------------------------------------------

def export_transcript_dict(
    *,
    captions: Iterable[Mapping[str, Any]],
    chapter_titles: Mapping[int, str],
    track_epoch: int,
    default_model: str,
    source: str,
    fallback_title: str = "",
    current_track_only: bool = False,
) -> dict[str, Any]:
    latest_title = chapter_titles.get(track_epoch, "") or fallback_title
    serialized = []
    for c in captions:
        ep = c.get("epoch", 1)
        if current_track_only and ep != track_epoch:
            continue
        entry: dict[str, Any] = {
            "id": c.get("id"),
            "epoch": ep,
            "start_time": c.get("start_time"),
            "end_time": c.get("end_time"),
            "text": c.get("text", ""),
            "model": c.get("model", default_model),
        }
        orig_raw = c.get("original_text")
        if isinstance(orig_raw, str) and orig_raw.strip():
            entry["original_text"] = orig_raw.strip()
        serialized.append(entry)
    if current_track_only:
        cur_title = chapter_titles.get(track_epoch, "")
        chapters = {str(track_epoch): cur_title} if cur_title else {}
    else:
        chapters = {str(k): v for k, v in chapter_titles.items() if v}
    return {
        "format": "mynaread_transcript",
        "version": 1,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": latest_title,
        "source": source,
        "chapters": chapters,
        "captions": serialized,
    }


def default_transcript_filename(
    *,
    chapter_titles: Mapping[int, str],
    track_epoch: int,
    fallback_stem: str = "",
) -> str:
    title = chapter_titles.get(track_epoch, "") or fallback_stem
    stem = safe_filename_stem(title, fallback="transcript")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stem}_{stamp}.json"


def _validate_transcript_header(raw: dict[str, Any]) -> None:
    if "format" in raw and raw["format"] is not None:
        if raw["format"] != "mynaread_transcript":
            raise ValueError("Unsupported transcript format.")
    if "version" in raw and raw["version"] is not None:
        if type(raw["version"]) is not int or raw["version"] != 1:
            raise ValueError("Unsupported transcript version.")


def _sanitize_chapters(raw_chapters: Any) -> dict[str, str]:
    if not isinstance(raw_chapters, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw_chapters.items():
        if isinstance(k, bool) or not isinstance(v, str):
            continue
        try:
            ek = int(k)
        except (TypeError, ValueError):
            continue
        if ek < 1 or ek > 100_000:
            continue
        title = strip_unsafe_chars(v).strip()[:MAX_CHAPTER_TITLE_LEN]
        if title:
            out[str(ek)] = title
        if len(out) >= MAX_TRANSCRIPT_CHAPTERS:
            break
    return out


def _clean_opt_str(val: Any, max_len: int) -> str:
    if not isinstance(val, str):
        return ""
    return strip_unsafe_chars(val).strip()[:max_len]


def _normalize_caption_entry(item: Any, default_model: str) -> Optional[dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    raw_text = item.get("text")
    if not isinstance(raw_text, str):
        return None
    text = strip_unsafe_chars(raw_text).strip()[:MAX_CAPTION_TEXT_LEN]
    if not text:
        return None
    raw_ep = item.get("epoch")
    if isinstance(raw_ep, bool):
        ep = 1
    else:
        try:
            ep = max(1, min(100_000, int(raw_ep if raw_ep is not None else 1)))
        except (TypeError, ValueError):
            ep = 1
    st_raw = item.get("start_time")
    et_raw = item.get("end_time")
    st: Optional[float] = None
    et: Optional[float] = None
    if isinstance(st_raw, (int, float)) and not isinstance(st_raw, bool) and math.isfinite(st_raw):
        st = round(max(0.0, float(st_raw)), 2)
    if isinstance(et_raw, (int, float)) and not isinstance(et_raw, bool) and math.isfinite(et_raw):
        et = round(max(0.0, float(et_raw)), 2)
        if st is not None and et < st:
            et = st
    elif st is not None:
        et = st
    model = _clean_opt_str(item.get("model"), MAX_MODEL_NAME_LEN) or _clean_opt_str(
        default_model, MAX_MODEL_NAME_LEN
    )
    out: dict[str, Any] = {
        "epoch": ep,
        "start_time": st,
        "end_time": et,
        "text": text,
        "model": model,
    }
    orig_text = _clean_opt_str(item.get("original_text"), MAX_CAPTION_TEXT_LEN)
    if orig_text:
        out["original_text"] = orig_text
    return out


def merge_transcript_dicts(existing: Any, incoming: dict[str, Any]) -> dict[str, Any]:
    """
    Append incoming captions onto an existing transcript dict, replacing only
    existing captions in the same epoch whose timestamps overlap.
    Untimestamped lines are appended unless an identical (epoch, text) already exists.
    """
    if isinstance(existing, list):
        ex_caps = existing
        ex_chapters: dict[str, str] = {}
        ex_title = ""
        ex_source = ""
    elif isinstance(existing, dict):
        _validate_transcript_header(existing)
        ex_caps = existing.get("captions")
        if not isinstance(ex_caps, list):
            raise ValueError("Existing transcript is missing a valid 'captions' list.")
        ex_chapters = _sanitize_chapters(existing.get("chapters"))
        ex_title = _clean_opt_str(existing.get("title"), MAX_CHAPTER_TITLE_LEN)
        ex_source = _clean_opt_str(existing.get("source"), MAX_SOURCE_LEN)
    else:
        raise ValueError("Existing transcript file is not valid JSON data.")

    if len(ex_caps) > MAX_TRANSCRIPT_CAPTIONS:
        raise ValueError(f"Existing transcript exceeds {MAX_TRANSCRIPT_CAPTIONS:,} caption limit.")

    default_model = _clean_opt_str(incoming.get("model"), MAX_MODEL_NAME_LEN)
    kept: list[dict[str, Any]] = []
    for raw in ex_caps:
        norm = _normalize_caption_entry(raw, default_model)
        if norm is not None:
            kept.append(norm)

    in_caps_raw = incoming.get("captions") if isinstance(incoming.get("captions"), list) else []
    if len(in_caps_raw) > MAX_TRANSCRIPT_CAPTIONS:
        raise ValueError(f"Incoming transcript exceeds {MAX_TRANSCRIPT_CAPTIONS:,} caption limit.")
    incoming_caps: list[dict[str, Any]] = []
    for raw in in_caps_raw:
        norm = _normalize_caption_entry(raw, default_model)
        if norm is not None:
            incoming_caps.append(norm)

    # Remove only existing captions that overlap an incoming caption in the same epoch
    filtered: list[dict[str, Any]] = []
    for ex in kept:
        ex_ep = ex["epoch"]
        ex_st = ex["start_time"]
        ex_et = ex["end_time"] if ex["end_time"] is not None else ex_st
        replaced = False
        for inc in incoming_caps:
            if inc["epoch"] != ex_ep:
                continue
            in_st = inc["start_time"]
            in_et = inc["end_time"] if inc["end_time"] is not None else in_st
            if ex_st is not None and in_st is not None:
                if ranges_overlap(ex_st, ex_et, in_st, in_et):  # type: ignore[arg-type]
                    replaced = True
                    break
            elif ex_st is None and in_st is None and ex["text"] == inc["text"]:
                replaced = True
                break
        if not replaced:
            filtered.append(ex)

    merged_all = filtered + incoming_caps
    if len(merged_all) > MAX_TRANSCRIPT_CAPTIONS:
        raise ValueError(f"Merged transcript exceeds {MAX_TRANSCRIPT_CAPTIONS:,} caption limit.")
    if sum(len(c["text"]) + len(c.get("original_text", "")) for c in merged_all) > MAX_TRANSCRIPT_TOTAL_CHARS:
        raise ValueError(f"Merged transcript exceeds {MAX_TRANSCRIPT_TOTAL_CHARS:,} character limit.")

    # Preserve chronological order per chapter (untimestamped items stay appended at end of epoch)
    indexed = list(enumerate(merged_all))
    indexed.sort(
        key=lambda pair: (
            pair[1]["epoch"],
            0 if pair[1]["start_time"] is not None else 1,
            pair[1]["start_time"] if pair[1]["start_time"] is not None else 0.0,
            pair[0],
        )
    )

    final_caps: list[dict[str, Any]] = []
    for new_id, (_, cap) in enumerate(indexed, start=1):
        final_caps.append({"id": new_id, **cap})

    in_chapters = _sanitize_chapters(incoming.get("chapters"))
    merged_chapters: dict[str, str] = {}
    for k, title in ex_chapters.items():
        if len(merged_chapters) >= MAX_TRANSCRIPT_CHAPTERS:
            break
        merged_chapters[k] = title
    for k, title in in_chapters.items():
        if k not in merged_chapters and len(merged_chapters) >= MAX_TRANSCRIPT_CHAPTERS:
            break
        merged_chapters[k] = title

    return {
        "format": "mynaread_transcript",
        "version": 1,
        "saved_at": _clean_opt_str(incoming.get("saved_at"), 64) or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": _clean_opt_str(incoming.get("title"), MAX_CHAPTER_TITLE_LEN) or ex_title,
        "source": _clean_opt_str(incoming.get("source"), MAX_SOURCE_LEN) or ex_source,
        "chapters": merged_chapters,
        "captions": final_caps,
    }


def write_transcript_file(
    transcripts_dir: Path,
    dest: str | Path,
    incoming: dict[str, Any],
    *,
    append: bool = False,
) -> tuple[Path, int]:
    path = safe_transcript_path(transcripts_dir, Path(dest).name, allow_existing=True)

    if append and path.is_file():
        if path.is_symlink():
            raise ValueError("Symlinks are not allowed inside transcripts folder")
        try:
            st = path.stat()
            if st.st_size > MAX_TRANSCRIPT_FILE_BYTES:
                raise ValueError("Existing transcript exceeds safety size limit.")
            existing = parse_json_bytes_strict(path.read_bytes(), max_bytes=MAX_TRANSCRIPT_FILE_BYTES)
        except ValueError as exc:
            raise ValueError(f"Cannot append to unreadable file '{path.name}': {exc}") from exc
        except OSError as exc:
            raise ValueError(f"Cannot append to unreadable file '{path.name}'.") from exc
        payload = merge_transcript_dicts(existing, incoming)
    else:
        payload = incoming

    raw_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    check_transcript_quota(transcripts_dir, path, len(raw_bytes))

    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

    captions = payload.get("captions")
    count = len(captions) if isinstance(captions, list) else 0
    return path, count


def parse_loaded_transcript(
    raw: Any,
    *,
    default_model: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Validate and normalize loaded transcript JSON into (parsed_items, clean_chapters)."""
    if isinstance(raw, list):
        raw_caps = raw
        raw_chapters: dict[str, str] = {}
    elif isinstance(raw, dict):
        _validate_transcript_header(raw)
        raw_caps = raw.get("captions")
        raw_chapters = _sanitize_chapters(raw.get("chapters"))
    else:
        raise ValueError("Transcript JSON must be an object with 'captions' or a list.")

    if not isinstance(raw_caps, list):
        raise ValueError("Transcript JSON is missing a valid 'captions' list.")
    if len(raw_caps) > MAX_TRANSCRIPT_CAPTIONS:
        raise ValueError(f"Transcript exceeds {MAX_TRANSCRIPT_CAPTIONS:,} caption limit.")

    parsed_items: list[dict[str, Any]] = []
    total_chars = 0
    for item in raw_caps:
        norm = _normalize_caption_entry(item, default_model)
        if norm is not None:
            total_chars += len(norm["text"]) + len(norm.get("original_text", ""))
            if total_chars > MAX_TRANSCRIPT_TOTAL_CHARS:
                raise ValueError(f"Transcript exceeds {MAX_TRANSCRIPT_TOTAL_CHARS:,} character limit.")
            parsed_item: dict[str, Any] = {
                "raw_epoch": norm["epoch"],
                "start_time": norm["start_time"],
                "end_time": norm["end_time"],
                "text": norm["text"],
                "model": norm["model"],
            }
            if norm.get("original_text"):
                parsed_item["original_text"] = norm["original_text"]
            parsed_items.append(parsed_item)

    if not parsed_items:
        raise ValueError("Transcript file contains no caption entries.")

    return parsed_items, raw_chapters
