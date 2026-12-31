import asyncio
from pathlib import Path

import aiohttp
import pytest

from core.dict_hub import (
    DictHub,
    DictHubError,
    MAX_DICT_BYTES,
    normalize_hub_json_path,
    sanitize_folder_path,
)
from core.dictionary_manager import DictionaryManager


def test_sanitize_folder_and_path():
    assert sanitize_folder_path("audiobooks/English/") == "audiobooks/English"
    assert sanitize_folder_path("podcasts\\English") == "podcasts/English"
    assert sanitize_folder_path("") == ""
    assert sanitize_folder_path("../secret") == ""
    assert sanitize_folder_path(".github/workflows") == ""

    assert normalize_hub_json_path("audiobooks/English/shogun.json") == "audiobooks/English/shogun.json"
    assert normalize_hub_json_path("/podcasts/English/show.json") == "podcasts/English/show.json"
    assert normalize_hub_json_path("../../etc/passwd.json") is None
    assert normalize_hub_json_path("audiobooks/English/readme.md") is None
    assert normalize_hub_json_path(".hidden/dict.json") is None


def test_tree_fallback_and_folder_browsing():
    hub = DictHub(hub_repo="mynaspace/mynaread-dict", hub_branch="main")

    async def fake_get(url, max_bytes, headers=None):
        if url.endswith("/index.json"):
            return 404, None
        return 200, {
            "tree": [
                {"path": "audiobooks", "type": "tree"},
                {"path": "audiobooks/English", "type": "tree"},
                {"path": "audiobooks/English/1-placeholder.md", "type": "blob", "size": 39},
                {"path": "audiobooks/English/shogun.json", "type": "blob", "size": 512},
                {"path": "podcasts", "type": "tree"},
                {"path": "podcasts/English", "type": "tree"},
                {"path": "podcasts/English/shogun.json", "type": "blob", "size": 256},
                {"path": ".github/workflows/ci.json", "type": "blob", "size": 100},
            ]
        }

    hub._get_limited_json = fake_get  # type: ignore[method-assign]

    res = asyncio.run(hub.search(folder="audiobooks/English"))
    assert res["source"] == "tree"
    assert "audiobooks" in res["folders"]
    assert "audiobooks/English" in res["folders"]
    assert "podcasts/English" in res["folders"]
    assert res["folder_counts"]["audiobooks"] == 1
    assert res["folder_counts"]["audiobooks/English"] == 1
    assert res["folder_counts"]["podcasts/English"] == 1
    assert len(res["items"]) == 1
    assert res["items"][0]["file"] == "audiobooks/English/shogun.json"

    # Global search finds both colliding stems with unique IDs
    found = asyncio.run(hub.search(query="shogun"))
    assert len(found["items"]) == 2
    assert found["items"][0]["id"] != found["items"][1]["id"]


def test_download_merges_and_activates(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="")
    dm.create("shogun")
    dm.add_hotword("Emiko", 4.0)
    dm.add_rule("amico", "Emiko")

    hub = DictHub(hub_repo="mynaspace/mynaread-dict", hub_branch="main")

    async def fake_get(url, max_bytes, headers=None):
        if url.endswith("/index.json"):
            return 200, {
                "dictionaries": [
                    {
                        "id": "shogun",
                        "title": "Shōgun",
                        "file": "audiobooks/English/shogun.json",
                        "entries": 1,
                        "hotwords": 2,
                    }
                ]
            }
        return 200, {
            "_meta": {"title": "Shōgun"},
            "hotwords": {"Emiko": 2.0, "gaijin": 2.5},
            "replacements": {"Emiko": ["amiko"], "gaijin": ["guy jin"]},
        }

    hub._get_limited_json = fake_get  # type: ignore[method-assign]

    res = asyncio.run(hub.download_entry(dm, file_path="audiobooks/English/shogun.json", merge=True))
    assert res["merged"] is True
    assert dm.active_name == "shogun"
    assert dm.active_hotwords["Emiko"] == 4.0  # local weight preserved
    assert dm.active_hotwords["gaijin"] == 2.5
    assert dm.active_rules["Emiko"] == ["amico", "amiko"]
    assert dm.active_rules["gaijin"] == ["guy jin"]


def test_hub_max_dict_bytes_is_5kb():
    assert MAX_DICT_BYTES == 5 * 1024


@pytest.mark.parametrize("bad_payload", [
    {"guy jin": "gaijin"},  # legacy flat format not allowed from Hub
    {"hotwords": {"Emiko": 2.0}, "extra": "nope"},
    {"hotwords": {"Emiko": True}},
    {"hotwords": {"Emiko:9": 2.0}},
    {"_meta": {"title": "Spoof\u202e"}, "hotwords": {"Emiko": 2.0}},
])
def test_download_rejects_invalid_format_without_modifying_local(tmp_path: Path, bad_payload):
    dm = DictionaryManager(tmp_path, default_dict="")
    hub = DictHub(hub_repo="mynaspace/mynaread-dict", hub_branch="main")

    async def fake_get(url, max_bytes, headers=None):
        if url.endswith("/index.json"):
            return 200, {
                "dictionaries": [
                    {"id": "shogun", "title": "Shogun", "file": "audiobooks/English/shogun.json"}
                ]
            }
        assert max_bytes == MAX_DICT_BYTES
        return 200, bad_payload

    hub._get_limited_json = fake_get  # type: ignore[method-assign]

    with pytest.raises(DictHubError):
        asyncio.run(hub.download_entry(dm, file_path="audiobooks/English/shogun.json", merge=True))

    assert dm.active_name == ""
    assert not (tmp_path / "shogun.json").exists()


def test_get_limited_json_enforces_size_and_strict_json(monkeypatch):
    class FakeContent:
        def __init__(self, chunks: list[bytes]):
            self._chunks = chunks
            self.read_called = False

        async def iter_chunked(self, _size: int):
            self.read_called = True
            for chunk in self._chunks:
                yield chunk

    class FakeResp:
        def __init__(self, status: int, headers: dict[str, str], chunks: list[bytes]):
            self.status = status
            self.headers = headers
            self.content = FakeContent(chunks)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeSession:
        def __init__(self, resp: FakeResp):
            self._resp = resp

        def get(self, _url: str, allow_redirects: bool = False):
            assert allow_redirects is False
            return self._resp

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    hub = DictHub(hub_repo="mynaspace/mynaread-dict", hub_branch="main")

    # 1. Content-Length > 5 KB rejected before reading body
    resp_cl = FakeResp(200, {"Content-Length": str(MAX_DICT_BYTES + 1)}, [b"{}"])
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kw: FakeSession(resp_cl))
    with pytest.raises(DictHubError, match="5 KB"):
        asyncio.run(hub._get_limited_json("https://example.invalid/a.json", MAX_DICT_BYTES))
    assert resp_cl.content.read_called is False

    # 2. Missing/spoofed Content-Length with streamed bytes > 5 KB rejected
    resp_stream = FakeResp(200, {"Content-Length": "10"}, [b"x" * 3000, b"y" * 3000])
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kw: FakeSession(resp_stream))
    with pytest.raises(DictHubError, match="5 KB"):
        asyncio.run(hub._get_limited_json("https://example.invalid/a.json", MAX_DICT_BYTES))

    # 3. NaN rejected by strict JSON parser
    resp_nan = FakeResp(200, {}, [b'{"hotwords": {"Emiko": NaN}}'])
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kw: FakeSession(resp_nan))
    with pytest.raises(DictHubError, match="Non-standard JSON"):
        asyncio.run(hub._get_limited_json("https://example.invalid/a.json", MAX_DICT_BYTES))

    # 4. Null byte rejected by strict JSON parser
    resp_nul = FakeResp(200, {}, [b'{"hotwords": {"Emiko\x00": 2.0}}'])
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kw: FakeSession(resp_nul))
    with pytest.raises(DictHubError, match="Null bytes"):
        asyncio.run(hub._get_limited_json("https://example.invalid/a.json", MAX_DICT_BYTES))


def test_index_payload_sanitizes_metadata():
    hub = DictHub(hub_repo="mynaspace/mynaread-dict", hub_branch="main")
    items, _ = hub._parse_index_payload({
        "dictionaries": [
            {
                "id": "shogun",
                "title": "Shōgun\u202e\x07",
                "author": "James\nClavell",
                "language": "en\x1b",
                "tags": ["sci-fi\u202e", 123, "japan"],
                "file": "audiobooks/English/shogun.json",
                "entries": True,
                "size": -50,
            }
        ]
    })
    assert len(items) == 1
    assert items[0]["title"] == "Shōgun"
    assert items[0]["author"] == "JamesClavell"
    assert items[0]["language"] == "en"
    assert items[0]["tags"] == ["sci-fi", "japan"]
    assert items[0]["entries"] == 0
    assert items[0]["size"] == 0


def test_hub_index_and_submit_include_publication_year(tmp_path: Path):
    hub = DictHub(hub_repo="mynaspace/mynaread-dict", hub_branch="main")
    items, _ = hub._parse_index_payload({
        "dictionaries": [
            {
                "id": "windup_girl",
                "title": "The Windup Girl",
                "author": "Paolo Bacigalupi",
                "publication_year": 2009,
                "language": "en",
                "file": "audiobooks/English/windup_girl.json",
            }
        ]
    })
    assert items[0]["publication_year"] == "2009"

    dm = DictionaryManager(tmp_path, default_dict="")
    dm.create("windup_girl")
    dm.update_meta({
        "title": "The Windup Girl",
        "author": "Paolo Bacigalupi",
        "publication_year": "2009",
        "language": "en",
    })
    info = hub.submit_info(dm, "windup_girl")
    exported = info["json"]
    assert '"publication_year": "2009"' in exported
    assert '"language": "en"' in exported


