import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

import mynaread

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
LOCALES_DIR = STATIC_DIR / "locales"
EN_JSON_PATH = LOCALES_DIR / "en.json"

PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def _flatten_strings(obj: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in obj.items():
        if k == "_meta" and not prefix:
            continue
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_strings(v, full))
        elif isinstance(v, str):
            out[full] = v
        else:
            raise AssertionError(f"Unexpected value type at {full}: {type(v).__name__}")
    return out


def _make_request(
    *,
    path: str = "/",
    remote: str = "127.0.0.1",
    query: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    match_info: dict[str, str] | None = None,
):
    return SimpleNamespace(
        path=path,
        remote=remote,
        headers={},
        query=query or {},
        cookies=cookies or {},
        match_info=match_info or {},
    )


def test_en_locale_schema_and_non_empty_strings():
    assert EN_JSON_PATH.is_file()
    data = json.loads(EN_JSON_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    meta = data.get("_meta")
    assert isinstance(meta, dict)
    assert meta["code"] == "en"
    assert meta["name"] == "English"
    assert meta["dir"] == "ltr"

    flat = _flatten_strings(data)
    assert len(flat) >= 150
    for key, val in flat.items():
        assert isinstance(val, str) and val != "", f"Empty translation for {key}"
        assert "&" not in val, f"Unexpected ampersand in {key}: {val}"


def test_all_locales_match_en_keys_and_placeholders():
    en_data = json.loads(EN_JSON_PATH.read_text(encoding="utf-8"))
    en_flat = _flatten_strings(en_data)
    en_placeholders = {k: set(PLACEHOLDER_RE.findall(v)) for k, v in en_flat.items()}

    for path in sorted(LOCALES_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("_meta")
        assert isinstance(meta, dict), f"{path.name} missing _meta"
        assert meta.get("dir") in ("ltr", "rtl"), f"{path.name} invalid dir"
        flat = _flatten_strings(data)
        missing = set(en_flat) - set(flat)
        extra = set(flat) - set(en_flat)
        assert not missing, f"{path.name} missing keys: {sorted(missing)}"
        assert not extra, f"{path.name} extra keys: {sorted(extra)}"
        for key, val in flat.items():
            assert set(PLACEHOLDER_RE.findall(val)) == en_placeholders[key], (
                f"{path.name} placeholder mismatch at {key}"
            )


def test_all_frontend_i18n_keys_exist_in_en_json():
    en_flat = _flatten_strings(json.loads(EN_JSON_PATH.read_text(encoding="utf-8")))

    attr_re = re.compile(r'data-i18n(?:-[a-z]+)?="([a-zA-Z0-9_.]+)"')
    t_call_re = re.compile(r"\bt\(\s*'([a-zA-Z0-9_.]+)'")
    tp_call_re = re.compile(r"\btp\(\s*'([a-zA-Z0-9_.]+)'")
    key_prop_re = re.compile(r"(?:labelKey|tipKey)\s*:\s*'([a-zA-Z0-9_.]+)'")

    frontend_files = [
        STATIC_DIR / "index.html",
        STATIC_DIR / "hub.html",
        STATIC_DIR / "landing.html",
        STATIC_DIR / "advanced_panel.js",
        STATIC_DIR / "models_panel.js",
        STATIC_DIR / "hub.js",
        STATIC_DIR / "lang_wheel.js",
    ]

    referenced_direct: set[str] = set()
    referenced_plural_bases: set[str] = set()

    for path in frontend_files:
        text = path.read_text(encoding="utf-8")
        referenced_direct.update(attr_re.findall(text))
        referenced_direct.update(t_call_re.findall(text))
        referenced_direct.update(key_prop_re.findall(text))
        referenced_plural_bases.update(tp_call_re.findall(text))

    # Dynamic key selection in hub.js
    referenced_direct.add("hub.status_updated_activated")
    referenced_direct.add("hub.status_downloaded_activated")

    missing_direct = sorted(k for k in referenced_direct if k not in en_flat)
    assert not missing_direct, f"Missing direct i18n keys in en.json: {missing_direct}"

    missing_plural = sorted(
        b for b in referenced_plural_bases if f"{b}_one" not in en_flat or f"{b}_other" not in en_flat
    )
    assert not missing_plural, f"Missing plural i18n keys (_one/_other) in en.json: {missing_plural}"


def test_i18n_http_endpoints_and_path_traversal_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mynaread, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(mynaread, "DICTIONARIES_DIR", tmp_path / "dictionaries")
    monkeypatch.setattr(mynaread, "TRANSCRIPTS_DIR", tmp_path / "transcripts")
    app = mynaread.MynaRead(backend="extension")

    # /static/i18n.js
    js_resp = asyncio.run(app.http_i18n_js(_make_request(path="/static/i18n.js")))
    assert js_resp.status == 200
    assert js_resp.content_type == "application/javascript"
    assert "window.MynaReadI18n" in js_resp.text

    # /static/locales/en.json
    en_resp = asyncio.run(
        app.http_locale_json(_make_request(path="/static/locales/en.json", match_info={"lang": "en"}))
    )
    assert en_resp.status == 200
    assert en_resp.content_type == "application/json"
    assert json.loads(en_resp.text)["_meta"]["code"] == "en"

    # Path traversal and invalid locale names rejected with 404
    for bad in ("", "..", "../index", "../../settings", "en.json", "foo_bar", "nonexistent"):
        with pytest.raises(web.HTTPNotFound):
            asyncio.run(
                app.http_locale_json(_make_request(path=f"/static/locales/{bad}.json", match_info={"lang": bad}))
            )

    # /api/locales lists English
    list_resp = asyncio.run(app.http_locales_list(_make_request(path="/api/locales")))
    assert list_resp.status == 200
    payload = json.loads(list_resp.text)
    assert payload["ok"] is True
    assert payload["default"] == "en"
    assert payload["locales"][0] == {"code": "en", "name": "English", "dir": "ltr"}

    # Auth enforced for remote clients when PIN is set
    app.access_token = "123456"
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(app.http_i18n_js(_make_request(path="/static/i18n.js", remote="192.168.1.50")))
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(
            app.http_locale_json(
                _make_request(path="/static/locales/en.json", remote="192.168.1.50", match_info={"lang": "en"})
            )
        )
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(app.http_locales_list(_make_request(path="/api/locales", remote="192.168.1.50")))


def test_list_available_locales_sorts_english_first_and_filters_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    loc_dir = tmp_path / "locales"
    loc_dir.mkdir()
    monkeypatch.setattr(mynaread, "LOCALES_DIR", loc_dir)
    monkeypatch.setattr(mynaread, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(mynaread, "DICTIONARIES_DIR", tmp_path / "dictionaries")
    monkeypatch.setattr(mynaread, "TRANSCRIPTS_DIR", tmp_path / "transcripts")

    # Empty folder returns no locales (does not fabricate English)
    assert mynaread.MynaRead.list_available_locales() == []

    base_en = {
        "_meta": {"code": "en", "name": "English", "dir": "ltr"},
        "common": {"ok": "OK", "greet": "Hello {name}"},
    }
    (loc_dir / "en.json").write_text(json.dumps(base_en), encoding="utf-8")

    # Valid translations matching en.json schema
    (loc_dir / "ja.json").write_text(
        json.dumps({
            "_meta": {"code": "ja", "name": "日本語", "dir": "ltr"},
            "common": {"ok": "OK", "greet": "こんにちは {name}"},
        }),
        encoding="utf-8",
    )
    (loc_dir / "ar.json").write_text(
        json.dumps({
            "_meta": {"code": "ar", "name": "العربية", "dir": "rtl"},
            "common": {"ok": "حسناً", "greet": "مرحباً {name}"},
        }),
        encoding="utf-8",
    )

    # Invalid files that must be excluded from the UI language selector and rejected with 404
    (loc_dir / "zz.json").write_text("{broken json", encoding="utf-8")
    (loc_dir / "fr.json").write_text(
        json.dumps({
            "_meta": {"code": "de", "name": "Wrong Code", "dir": "ltr"},
            "common": {"ok": "OK", "greet": "Bonjour {name}"},
        }),
        encoding="utf-8",
    )
    (loc_dir / "de.json").write_text(
        json.dumps({
            "_meta": {"code": "de", "name": "Deutsch", "dir": "ttb"},
            "common": {"ok": "OK", "greet": "Hallo {name}"},
        }),
        encoding="utf-8",
    )
    (loc_dir / "es.json").write_text(
        json.dumps({
            "_meta": {"code": "es", "name": "Español", "dir": "ltr"},
            "common": {"ok": "OK"},  # missing key 'greet'
        }),
        encoding="utf-8",
    )
    (loc_dir / "it.json").write_text(
        json.dumps({
            "_meta": {"code": "it", "name": "Italiano", "dir": "ltr"},
            "common": {"ok": "OK", "greet": "Ciao {wrong_placeholder}"},
        }),
        encoding="utf-8",
    )
    (loc_dir / "ko.json").write_text(
        json.dumps({
            "_meta": {"code": "ko", "name": "한국어", "dir": "ltr"},
            "common": {"ok": "", "greet": "안녕 {name}"},  # empty value
        }),
        encoding="utf-8",
    )
    (loc_dir / "pt.json").write_text(
        json.dumps({
            "_meta": {"code": "pt", "name": "Português", "dir": "ltr"},
            "common": {"ok": 123, "greet": "Olá {name}"},  # non-string value
        }),
        encoding="utf-8",
    )

    locales = mynaread.MynaRead.list_available_locales()
    assert [l["code"] for l in locales] == ["en", "ar", "ja"]
    assert locales[1]["dir"] == "rtl"

    app = mynaread.MynaRead(backend="extension")
    for invalid_code in ("zz", "fr", "de", "es", "it", "ko", "pt"):
        with pytest.raises(web.HTTPNotFound):
            asyncio.run(
                app.http_locale_json(
                    _make_request(path=f"/static/locales/{invalid_code}.json", match_info={"lang": invalid_code})
                )
            )
    valid_resp = asyncio.run(
        app.http_locale_json(_make_request(path="/static/locales/ja.json", match_info={"lang": "ja"}))
    )
    assert valid_resp.status == 200
