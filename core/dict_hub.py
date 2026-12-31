"""
dict_hub.py — GitHub Dictionary Hub client for MynaRead.

Supports:
  - Nested repository folders (e.g. audiobooks/English/, podcasts/English/)
  - Primary catalog via raw.githubusercontent.com/<repo>/<branch>/index.json
  - Automatic fallback to GitHub Git Trees API when index.json is not present (404),
    cached in memory to stay well under unauthenticated rate limits
  - Global search across all folders & folder-scoped browsing
  - Safe path/size validation and seamless download + merge into DictionaryManager
  - Future submission link / JSON export preparation
"""

from __future__ import annotations

import json
import posixpath
import re
import time
import urllib.parse
from typing import Any, Optional

import aiohttp

from core.dictionary_manager import (
    DictionaryManager,
    MAX_META_LANG_LEN,
    MAX_META_STR_LEN,
    MAX_META_TAG_LEN,
    MAX_META_TAGS,
    parse_json_bytes_strict,
    sanitize_dict_name,
    sanitize_publication_year,
    strip_unsafe_chars,
    validate_hub_dictionary,
)

MAX_DICT_BYTES = 5 * 1024          # 5 KB limit per dictionary
MAX_INDEX_BYTES = 2 * 1024 * 1024  # 2 MB limit for index.json / tree response
MAX_INDEX_ITEMS = 5000             # Safety cap on catalog entries
CACHE_TTL_SEC = 300.0              # 5-minute in-memory cache
REQUEST_TIMEOUT_SEC = 10.0

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_BRANCH_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_FOLDER_SEG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class DictHubError(Exception):
    """User-facing error raised by GitHub Hub operations."""


def sanitize_folder_path(raw: Any) -> str:
    """
    Normalize a relative repo folder path (e.g. 'audiobooks/English').
    Returns '' for root. Rejects traversal, backslashes, hidden segments, and invalid chars.
    """
    text = str(raw or "").replace("\\", "/").strip().strip("/")
    if not text:
        return ""
    parts: list[str] = []
    for seg in text.split("/"):
        s = seg.strip()
        if not s or s in (".", "..") or s.startswith("."):
            return ""
        if not _FOLDER_SEG_RE.match(s):
            return ""
        parts.append(s)
    if len(parts) > 8:
        return ""
    return "/".join(parts)


def normalize_hub_json_path(raw: Any) -> Optional[str]:
    """
    Validate a relative path to a .json dictionary file inside the hub repo.
    Allows nested folders (e.g. 'audiobooks/English/shogun.json') while blocking traversal.
    """
    text = str(raw or "").replace("\\", "/").strip().lstrip("/")
    if not text or "\x00" in text:
        return None
    norm = posixpath.normpath(text)
    if norm.startswith("..") or norm.startswith("/") or "/../" in norm:
        return None
    parts = norm.split("/")
    if not parts or len(parts) > 9:
        return None
    for seg in parts:
        if not seg or seg in (".", "..") or seg.startswith("."):
            return None
        if not _FOLDER_SEG_RE.match(seg):
            return None
    if not parts[-1].lower().endswith(".json"):
        return None
    return "/".join(parts)


def _folder_of(rel_file: str) -> str:
    parent = posixpath.dirname(rel_file)
    return "" if parent in ("", ".") else parent


def _collect_parent_folders(folder: str, out: set[str]) -> None:
    cur = folder
    while cur:
        out.add(cur)
        parent = posixpath.dirname(cur)
        cur = "" if parent in ("", ".") else parent


def _title_from_stem(stem: str) -> str:
    clean = strip_unsafe_chars(stem.replace("_", " ").replace("-", " ")).strip()[:MAX_META_STR_LEN]
    return clean or strip_unsafe_chars(stem)[:MAX_META_STR_LEN]


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    try:
        n = int(val)
    except (TypeError, ValueError):
        return 0
    return max(0, n)


def _clean_index_str(val: Any, max_len: int) -> str:
    if not isinstance(val, str):
        return ""
    return strip_unsafe_chars(val).strip()[:max_len]


def _assign_unique_id(rel_file: str, raw_id: str, used: set[str]) -> str:
    base = sanitize_dict_name(raw_id) if raw_id else ""
    if not base:
        base = sanitize_dict_name(posixpath.splitext(posixpath.basename(rel_file))[0])
    if not base:
        base = "dictionary"
    if base not in used:
        used.add(base)
        return base

    # Disambiguate colliding stems across nested folders
    path_stem = posixpath.splitext(rel_file)[0].replace("/", "_")
    alt = sanitize_dict_name(path_stem) or base
    if alt not in used:
        used.add(alt)
        return alt

    n = 2
    while True:
        suffix = f"_{n}"
        cand = f"{base[: max(1, 48 - len(suffix))]}{suffix}"
        if cand not in used:
            used.add(cand)
            return cand
        n += 1


class DictHub:
    def __init__(
        self,
        hub_repo: str = "",
        hub_branch: str = "main",
        cache_ttl_sec: float = CACHE_TTL_SEC,
    ) -> None:
        self.hub_repo = hub_repo.strip()
        self.hub_branch = hub_branch.strip() or "main"
        self.cache_ttl_sec = float(cache_ttl_sec)
        self._cache_items: list[dict[str, Any]] = []
        self._cache_folders: list[str] = []
        self._cache_source: str = ""
        self._cache_ts = 0.0

    @property
    def repo_url(self) -> str:
        if not self.hub_repo or "YOUR_USERNAME" in self.hub_repo:
            return ""
        if not _REPO_RE.match(self.hub_repo) or ".." in self.hub_repo:
            return ""
        return f"https://github.com/{self.hub_repo}"

    def _validate_hub_repo(self) -> None:
        if not self.hub_repo or "YOUR_USERNAME" in self.hub_repo:
            raise DictHubError(
                "Set DICT_HUB_REPO in mynaread.py to your GitHub repo (e.g. 'mynaspace/mynaread-dict')."
            )
        if not _REPO_RE.match(self.hub_repo) or ".." in self.hub_repo:
            raise DictHubError(f"Invalid GitHub repo format: '{self.hub_repo}'")
        if not _BRANCH_RE.match(self.hub_branch) or ".." in self.hub_branch:
            raise DictHubError(f"Invalid GitHub branch: '{self.hub_branch}'")

    def _raw_url(self, rel_path: str) -> str:
        self._validate_hub_repo()
        norm = posixpath.normpath(rel_path.lstrip("/"))
        if norm.startswith("..") or "/../" in norm:
            raise DictHubError(f"Unsafe path in index: '{rel_path}'")
        encoded = "/".join(urllib.parse.quote(part) for part in norm.split("/"))
        return f"https://raw.githubusercontent.com/{self.hub_repo}/{self.hub_branch}/{encoded}"

    def _tree_api_url(self) -> str:
        self._validate_hub_repo()
        branch = urllib.parse.quote(self.hub_branch, safe="")
        return f"https://api.github.com/repos/{self.hub_repo}/git/trees/{branch}?recursive=1"

    async def _get_limited_json(
        self,
        url: str,
        max_bytes: int,
        headers: Optional[dict[str, str]] = None,
    ) -> tuple[int, Any]:
        req_headers = {"User-Agent": "MynaRead/2.0"}
        if headers:
            req_headers.update(headers)
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SEC)
        async with aiohttp.ClientSession(timeout=timeout, headers=req_headers) as session:
            async with session.get(url, allow_redirects=False) as resp:
                status = resp.status
                if status == 404:
                    return 404, None
                if status != 200:
                    raise DictHubError(f"GitHub returned HTTP {status} for {url}")
                cl_header = resp.headers.get("Content-Length")
                if cl_header is not None:
                    try:
                        if int(cl_header.strip()) > max_bytes:
                            raise DictHubError(
                                f"Downloaded file exceeds {max_bytes // 1024} KB safety limit."
                            )
                    except ValueError:
                        pass
                buf = bytearray()
                chunk_size = min(4096, max_bytes + 1)
                async for chunk in resp.content.iter_chunked(chunk_size):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise DictHubError(
                            f"Downloaded file exceeds {max_bytes // 1024} KB safety limit."
                        )
        try:
            return 200, parse_json_bytes_strict(bytes(buf), max_bytes=max_bytes)
        except ValueError as exc:
            raise DictHubError(str(exc)) from exc

    def _parse_index_payload(self, data: Any) -> tuple[list[dict[str, Any]], list[str]]:
        raw_items = data.get("dictionaries", []) if isinstance(data, dict) else data
        if not isinstance(raw_items, list):
            raise DictHubError("index.json must contain a list (or {'dictionaries': [...]}).")

        items: list[dict[str, Any]] = []
        folders: set[str] = set()
        used_ids: set[str] = set()

        if isinstance(data, dict) and isinstance(data.get("folders"), list):
            for f in data["folders"][:MAX_INDEX_ITEMS]:
                sf = sanitize_folder_path(f)
                if sf:
                    _collect_parent_folders(sf, folders)

        for item in raw_items[:MAX_INDEX_ITEMS]:
            if not isinstance(item, dict):
                continue
            rel_file = normalize_hub_json_path(item.get("file", ""))
            if not rel_file:
                continue
            raw_id = item.get("id") if isinstance(item.get("id"), str) else ""
            safe_id = _assign_unique_id(rel_file, raw_id.strip(), used_ids)
            folder = _folder_of(rel_file)
            _collect_parent_folders(folder, folders)

            raw_tags = item.get("tags", [])
            tags: list[str] = []
            if isinstance(raw_tags, list):
                for t in raw_tags:
                    clean_t = _clean_index_str(t, MAX_META_TAG_LEN)
                    if clean_t and clean_t not in tags:
                        tags.append(clean_t)
                    if len(tags) >= MAX_META_TAGS:
                        break
            items.append({
                "id": safe_id,
                "title": _clean_index_str(item.get("title"), MAX_META_STR_LEN) or _title_from_stem(safe_id),
                "author": _clean_index_str(item.get("author"), MAX_META_STR_LEN),
                "publication_year": sanitize_publication_year(item.get("publication_year")),
                "language": _clean_index_str(item.get("language"), MAX_META_LANG_LEN),
                "tags": tags,
                "file": rel_file,
                "folder": folder,
                "entries": _safe_nonneg_int(item.get("entries")),
                "hotwords": _safe_nonneg_int(item.get("hotwords")),
                "variants": _safe_nonneg_int(item.get("variants")),
                "size": _safe_nonneg_int(item.get("size")),
                "updated": _clean_index_str(item.get("updated"), 32),
            })

        return items, sorted(folders, key=lambda s: s.lower())

    def _parse_tree_payload(self, data: Any) -> tuple[list[dict[str, Any]], list[str]]:
        if not isinstance(data, dict) or not isinstance(data.get("tree"), list):
            raise DictHubError("Unexpected response from GitHub repository tree API.")

        items: list[dict[str, Any]] = []
        folders: set[str] = set()
        used_ids: set[str] = set()

        for node in data["tree"][:MAX_INDEX_ITEMS]:
            if not isinstance(node, dict):
                continue
            node_type = node.get("type")
            raw_path = node.get("path") if isinstance(node.get("path"), str) else ""
            if node_type == "tree":
                sf = sanitize_folder_path(raw_path)
                if sf:
                    _collect_parent_folders(sf, folders)
            elif node_type == "blob":
                if posixpath.basename(raw_path).lower() == "index.json" and "/" not in raw_path:
                    continue
                rel_file = normalize_hub_json_path(raw_path)
                if not rel_file:
                    continue
                safe_id = _assign_unique_id(rel_file, "", used_ids)
                folder = _folder_of(rel_file)
                _collect_parent_folders(folder, folders)
                stem = posixpath.splitext(posixpath.basename(rel_file))[0]
                items.append({
                    "id": safe_id,
                    "title": _title_from_stem(stem),
                    "author": "",
                    "publication_year": "",
                    "language": "",
                    "tags": [],
                    "file": rel_file,
                    "folder": folder,
                    "entries": 0,
                    "hotwords": 0,
                    "variants": 0,
                    "size": _safe_nonneg_int(node.get("size")),
                    "updated": "",
                })

        items.sort(key=lambda it: (it["folder"].lower(), it["title"].lower()))
        return items, sorted(folders, key=lambda s: s.lower())

    async def fetch_catalog(self, force: bool = False) -> dict[str, Any]:
        self._validate_hub_repo()
        now = time.monotonic()
        if not force and self._cache_source and (now - self._cache_ts) < self.cache_ttl_sec:
            return {
                "source": self._cache_source,
                "items": self._cache_items,
                "folders": self._cache_folders,
            }

        status, data = await self._get_limited_json(self._raw_url("index.json"), MAX_INDEX_BYTES)
        if status == 200:
            items, folders = self._parse_index_payload(data)
            source = "index"
        else:
            api_status, api_data = await self._get_limited_json(
                self._tree_api_url(),
                MAX_INDEX_BYTES,
                headers={"Accept": "application/vnd.github+json"},
            )
            if api_status != 200:
                raise DictHubError(f"Repository '{self.hub_repo}' (branch '{self.hub_branch}') not found.")
            items, folders = self._parse_tree_payload(api_data)
            source = "tree"

        self._cache_items = items
        self._cache_folders = folders
        self._cache_source = source
        self._cache_ts = now
        return {"source": source, "items": items, "folders": folders}

    async def search(
        self,
        query: str = "",
        folder: Optional[str] = None,
        force: bool = False,
    ) -> dict[str, Any]:
        catalog = await self.fetch_catalog(force=force)
        items: list[dict[str, Any]] = catalog["items"]
        folders: list[str] = catalog["folders"]
        clean_folder = sanitize_folder_path(folder) if folder is not None else None
        tokens = [t.lower() for t in str(query or "").split() if t.strip()]

        if tokens:
            matched: list[dict[str, Any]] = []
            for it in items:
                haystack = " ".join([
                    it["id"],
                    it["title"],
                    it["author"],
                    it.get("publication_year", ""),
                    it["language"],
                    it["folder"],
                    it["file"],
                    " ".join(it["tags"]),
                ]).lower()
                if all(tok in haystack for tok in tokens):
                    matched.append(it)
            filtered = matched[:100]
        elif clean_folder is not None:
            filtered = [it for it in items if it["folder"] == clean_folder]
        else:
            filtered = items[:100]

        folder_counts: dict[str, int] = {}
        for it in items:
            cur = it["folder"]
            while cur:
                folder_counts[cur] = folder_counts.get(cur, 0) + 1
                parent = posixpath.dirname(cur)
                cur = "" if parent in ("", ".") else parent

        return {
            "source": catalog["source"],
            "repo": self.hub_repo,
            "repo_url": self.repo_url,
            "folder": clean_folder if clean_folder is not None else "",
            "folders": folders,
            "folder_counts": folder_counts,
            "items": filtered,
            "all_count": len(items),
        }

    async def download_entry(
        self,
        dict_manager: DictionaryManager,
        entry_id: str = "",
        file_path: str = "",
        merge: bool = True,
    ) -> dict[str, Any]:
        safe_id = sanitize_dict_name(entry_id) if entry_id else ""
        norm_file = normalize_hub_json_path(file_path) if file_path else None
        if not safe_id and not norm_file:
            raise DictHubError("Invalid dictionary ID or path.")

        def _find(items_list: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
            if norm_file:
                hit = next((it for it in items_list if it["file"] == norm_file), None)
                if hit:
                    return hit
            if safe_id:
                return next((it for it in items_list if it["id"] == safe_id), None)
            return None

        catalog = await self.fetch_catalog(force=False)
        entry = _find(catalog["items"])
        if entry is None:
            catalog = await self.fetch_catalog(force=True)
            entry = _find(catalog["items"])
        if entry is None:
            label = norm_file or safe_id
            raise DictHubError(f"Dictionary '{label}' not found in hub.")

        status, payload = await self._get_limited_json(self._raw_url(entry["file"]), MAX_DICT_BYTES)
        if status != 200:
            raise DictHubError(f"Could not download '{entry['file']}' (HTTP {status}).")

        try:
            r_meta, r_hw, r_rules = validate_hub_dictionary(payload)
        except ValueError as exc:
            raise DictHubError(str(exc)) from exc

        # Attach repo provenance in _meta so future UI can show source/folder
        r_meta = {**r_meta}
        r_meta.setdefault("hub_file", entry["file"])
        if entry.get("folder"):
            r_meta.setdefault("hub_folder", entry["folder"])

        installed = dict_manager.install_dictionary(
            entry["id"],
            r_meta,
            r_hw,
            r_rules,
            merge=merge,
            select=True,
        )
        return {
            "id": installed["id"],
            "title": entry["title"],
            "file": entry["file"],
            "folder": entry["folder"],
            "language": r_meta.get("language", ""),
            "entries": installed["entries"],
            "hotwords": installed["hotwords"],
            "merged": installed["merged"],
        }

    def submit_info(self, dict_manager: DictionaryManager, name: Optional[str] = None) -> dict[str, Any]:
        self._validate_hub_repo()
        safe = sanitize_dict_name(name or dict_manager.active_name or "my_dictionary") or "my_dictionary"
        meta, hw, rules = dict_manager.export_dictionary(safe)

        export_obj: dict[str, Any] = {
            "_meta": {
                "title": meta.get("title") or safe.replace("_", " ").title(),
                "author": meta.get("author") or "",
                "publication_year": meta.get("publication_year") or "",
                "language": meta.get("language") or "en",
                "tags": meta.get("tags") if isinstance(meta.get("tags"), list) else [],
            },
            "hotwords": hw,
            "replacements": rules,
        }
        json_text = json.dumps(export_obj, indent=2, ensure_ascii=False)

        issue_title = f"Dictionary: {safe}"
        body = (
            f"### Dictionary ID\n`{safe}.json`\n\n"
            f"### JSON\n```json\n{json_text}\n```\n"
        )
        base = f"https://github.com/{self.hub_repo}/issues/new"
        full_url = f"{base}?{urllib.parse.urlencode({'template': 'submit-dictionary.yml', 'title': issue_title})}"
        if len(full_url) + len(urllib.parse.quote(body)) < 6500:
            full_url = f"{base}?{urllib.parse.urlencode({'title': issue_title, 'body': body})}"

        return {
            "url": full_url,
            "json": json_text,
            "filename": f"{safe}.json",
        }
