import json
from pathlib import Path

import pytest

from core.dictionary_manager import (
    DEFAULT_HOTWORD_WEIGHT,
    DictionaryManager,
    MAX_LOCAL_DICT_BYTES,
    clamp_hotword_weight,
    encode_hotword_bpe,
    format_sherpa_hotwords,
    normalize_dict_data,
    parse_json_bytes_strict,
    sanitize_dict_name,
    validate_hub_dictionary,
)

SAMPLE_VOCAB = {
    "▁E", "mi", "ko",
    "▁ga", "ij", "in",
    "▁To", "ra", "na", "ga",
    "▁sa", "n",
}


def test_sanitize_blocks_traversal():
    assert sanitize_dict_name("../../etc/passwd") == "etcpasswd"
    assert sanitize_dict_name("Sci-Fi: Set 1!") == "Sci-Fi_Set_1"
    assert sanitize_dict_name("   ") == ""


def test_legacy_flat_migration():
    meta, hw, rules = normalize_dict_data({"guy jin": "gaijin", "amiko": "Emiko"})
    assert meta == {}
    assert hw == {}
    assert rules == {"gaijin": ["guy jin"], "Emiko": ["amiko"]}


def test_grouped_migration():
    meta, hw, rules = normalize_dict_data({"_meta": {"title": "Shogun"}, "Emiko": ["amiko", "amico"]})
    assert meta == {"title": "Shogun"}
    assert hw == {}
    assert rules == {"Emiko": ["amiko", "amico"]}


def test_unified_format_roundtrip(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="shogun")
    dm.add_hotword("Emiko", 2.5)
    dm.add_hotword("emiko", 3.0)  # case-insensitive update
    dm.add_hotword("gaijin", 99.0)  # clamped to 10.0
    dm.add_rule("amiko, amico", "Emiko")

    saved = json.loads((tmp_path / "shogun.json").read_text(encoding="utf-8"))
    assert saved["hotwords"] == {"emiko": 3.0, "gaijin": 6.0}
    assert saved["replacements"] == {"Emiko": ["amiko", "amico"]}

    dm2 = DictionaryManager(tmp_path, default_dict="shogun")
    assert dm2.active_hotwords == {"emiko": 3.0, "gaijin": 6.0}
    assert dm2.apply("Amiko met AMICO.") == "Emiko met Emiko."


def test_regex_word_boundaries_and_casing(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="custom")
    dm.add_rule("guy jin", "gaijin")
    dm.add_rule("in", "inn")

    assert dm.apply("Guy jin walked inside.") == "Gaijin walked inside."
    assert dm.apply("GUY JIN") == "GAIJIN"


def test_bpe_hotword_encoding():
    assert encode_hotword_bpe("Emiko", SAMPLE_VOCAB) == "▁E mi ko"
    assert encode_hotword_bpe("gaijin", SAMPLE_VOCAB) == "▁ga ij in"
    assert encode_hotword_bpe("Emiko san", SAMPLE_VOCAB) == "▁E mi ko ▁sa n"
    assert encode_hotword_bpe("unencodable_xyz", SAMPLE_VOCAB) == ""

    payload = format_sherpa_hotwords({"Emiko": 2.5, "gaijin": 2.0, "skip_me": 3.0}, SAMPLE_VOCAB)
    assert payload == "▁E mi ko :2.5\n▁ga ij in :2"


def test_hotword_and_rule_crud(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="test")
    v0 = dm.hotwords_version
    dm.add_hotword("Toranaga", 2.0)
    assert dm.hotwords_version == v0 + 1
    assert dm.remove_hotword("toranaga") is True
    assert dm.remove_hotword("toranaga") is False
    assert dm.active_hotwords == {}

    dm.add_rule("amiko, amico", "Emiko")
    assert dm.remove_rule("Emiko", "amiko") is True
    assert dm.active_rules == {"Emiko": ["amico"]}
    assert dm.remove_group("Emiko") is True
    assert dm.active_rules == {}


def test_path_traversal_rejected_on_create(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="")
    with pytest.raises(ValueError):
        dm.create("../../../")


def test_parse_json_bytes_strict_rejects_hazards():
    assert parse_json_bytes_strict(b'{"ok": 1}', max_bytes=128) == {"ok": 1}

    with pytest.raises(ValueError, match="safety limit"):
        parse_json_bytes_strict(b'{"a": "123456"}', max_bytes=5)

    with pytest.raises(ValueError, match="Null bytes"):
        parse_json_bytes_strict(b'{"a": "hi\x00"}', max_bytes=128)

    with pytest.raises(ValueError, match="UTF-8"):
        parse_json_bytes_strict(b"\xff\xfe", max_bytes=128)

    for bad_const in (b'{"w": NaN}', b'{"w": Infinity}', b'{"w": -Infinity}'):
        with pytest.raises(ValueError, match="Non-standard JSON"):
            parse_json_bytes_strict(bad_const, max_bytes=128)

    deep = b"[" * 2000 + b"]" * 2000
    with pytest.raises(ValueError, match="nesting depth"):
        parse_json_bytes_strict(deep, max_bytes=10_000)


def test_clamp_hotword_weight_edge_cases():
    assert clamp_hotword_weight(True) == DEFAULT_HOTWORD_WEIGHT
    assert clamp_hotword_weight(False) == DEFAULT_HOTWORD_WEIGHT
    assert clamp_hotword_weight(float("nan")) == DEFAULT_HOTWORD_WEIGHT
    assert clamp_hotword_weight(float("inf")) == DEFAULT_HOTWORD_WEIGHT
    assert clamp_hotword_weight(float("-inf")) == DEFAULT_HOTWORD_WEIGHT


def test_validate_hub_dictionary_accepts_valid_unified():
    meta, hw, rules = validate_hub_dictionary({
        "_meta": {
            "title": "Shōgun",
            "author": "James Clavell",
            "language": "en",
            "tags": ["historical", "japan"],
        },
        "hotwords": {"Emiko": 2.5, "gaijin": 2},
        "replacements": {"Emiko": ["amiko", "amico"]},
    })
    assert meta["title"] == "Shōgun"
    assert hw == {"Emiko": 2.5, "gaijin": 2.0}
    assert rules == {"Emiko": ["amiko", "amico"]}


@pytest.mark.parametrize("bad_payload", [
    [],
    {},
    {"hotwords": {}, "replacements": {}},
    {"guy jin": "gaijin"},  # legacy flat format rejected for hub downloads
    {"hotwords": {"Emiko": 2.0}, "unexpected": 1},
    {"_meta": {"hub_file": "spoof.json"}, "hotwords": {"Emiko": 2.0}},
    {"_meta": {"title": "Bad\u202eTitle"}, "hotwords": {"Emiko": 2.0}},
    {"hotwords": {"Emiko": True}},
    {"hotwords": {"Emiko": 99.0}},
    {"hotwords": {"Emiko": 0.0}},
    {"hotwords": {"Emiko:5": 2.0}},
    {"hotwords": {"Emiko\nInjection": 2.0}},
    {"hotwords": {"\x1b[31mRed": 2.0}},
    {"hotwords": {"a" * 65: 2.0}},
    {"replacements": {"Emiko": "amiko"}},  # must be list of strings
    {"replacements": {"Emiko": ["ok", "bad\u202e"]}},
    {"replacements": {"Emiko": ["a" * 65]}},
])
def test_validate_hub_dictionary_rejects_malicious_and_legacy(bad_payload):
    with pytest.raises(ValueError):
        validate_hub_dictionary(bad_payload)


def test_local_dictionary_hardening(tmp_path: Path):
    # Oversized local dictionary is skipped safely without crashing
    big = tmp_path / "oversized.json"
    big.write_bytes(b" " * (MAX_LOCAL_DICT_BYTES + 64))

    # NaN JSON is rejected safely
    nan_file = tmp_path / "bad_nan.json"
    nan_file.write_text('{"hotwords": {"Emiko": NaN}}', encoding="utf-8")

    # Control and BiDi characters are stripped on load
    dirty = tmp_path / "dirty.json"
    dirty.write_text(
        json.dumps({
            "_meta": {"title": "Book\x1b[31m\u202eTitle"},
            "hotwords": {"Emi\u202eko": 2.5},
            "replacements": {"Emi\x07ko": ["ami\u202eko"]},
        }),
        encoding="utf-8",
    )

    dm = DictionaryManager(tmp_path, default_dict="dirty")
    assert dm.active_name == "dirty"
    assert dm.active_hotwords == {"Emiko": 2.5}
    assert dm.active_rules == {"Emiko": ["amiko"]}
    assert dm.active_meta["title"] == "Book[31mTitle"

    # Selecting oversized or NaN file safely yields empty active rules/hotwords
    dm.select("oversized")
    assert dm.active_hotwords == {}
    assert dm.active_rules == {}

    dm.select("bad_nan")
    assert dm.active_hotwords == {}
    assert dm.active_rules == {}


def test_replacement_single_pass_blocks_expansion_bomb(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="bomb")
    dm.add_rule("because", "aaaaaa aaaaaa aaaaaa aaaaaa")
    dm.add_rule("aaaaaa", "aaaaa aaaaa aaaaa aaaaa")
    dm.add_rule("aaaaa", "aaaa aaaa aaaa aaaa")
    dm.add_rule("aaaa", "aaa aaa aaa aaa")

    # Single-pass replacement must NOT chain outputs into subsequent rules
    assert dm.apply("because") == "aaaaaa aaaaaa aaaaaa aaaaaa"

    # Longest-first alternation still wins over shorter prefix variants
    dm.add_rule("new", "knew")
    dm.add_rule("new york", "Neo-Tokyo")
    assert dm.apply("new york is new") == "Neo-Tokyo is knew"


def test_sanitize_blocks_windows_reserved_names(tmp_path: Path):
    for reserved in ("CON", "con", "PRN", "AUX", "NUL", "COM1", "com9", "LPT1", "lpt9"):
        assert sanitize_dict_name(reserved) == ""

    dm = DictionaryManager(tmp_path, default_dict="")
    with pytest.raises(ValueError):
        dm.create("CON")


def test_dictionary_file_count_quota(tmp_path: Path, monkeypatch):
    import core.dictionary_manager as dm_mod

    monkeypatch.setattr(dm_mod, "MAX_DICTIONARY_FILES", 2)
    dm = DictionaryManager(tmp_path, default_dict="")
    dm.create("one")
    dm.create("two")

    # Existing dict can still be re-selected/installed
    dm.install_dictionary("one", {}, {"Emiko": 2.0}, {}, merge=True, select=True)

    # Creating or installing a 3rd new file is rejected
    with pytest.raises(ValueError, match="Dictionary limit reached"):
        dm.create("three")
    with pytest.raises(ValueError, match="Dictionary limit reached"):
        dm.install_dictionary("three", {}, {"Emiko": 2.0}, {}, merge=True, select=True)


def test_dictionary_metadata_placeholders_and_optional_fields(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="")
    dm.create("my_book")
    raw = json.loads((tmp_path / "my_book.json").read_text(encoding="utf-8"))
    assert raw["_meta"] == {
        "title": "",
        "author": "",
        "publication_year": "",
        "language": "",
    }
    assert dm.active_meta == {}
    assert dm.state_fields()["dict_meta"] == {
        "title": "",
        "author": "",
        "publication_year": "",
        "language": "",
    }

    # Update metadata including publication_year and language
    updated = dm.update_meta({
        "title": "The Windup Girl",
        "author": "Paolo Bacigalupi",
        "publication_year": 2009,
        "language": "en",
    })
    assert updated == {
        "title": "The Windup Girl",
        "author": "Paolo Bacigalupi",
        "publication_year": "2009",
        "language": "en",
    }
    saved = json.loads((tmp_path / "my_book.json").read_text(encoding="utf-8"))
    assert saved["_meta"] == updated

    # Clearing a field leaves the empty placeholder on disk and drops it from active_meta
    dm.update_meta({"author": "", "publication_year": None})
    assert "author" not in dm.active_meta
    assert "publication_year" not in dm.active_meta
    saved_after = json.loads((tmp_path / "my_book.json").read_text(encoding="utf-8"))
    assert saved_after["_meta"] == {
        "title": "The Windup Girl",
        "author": "",
        "publication_year": "",
        "language": "en",
    }

    # Missing _meta, null fields, and wrong types load safely without crashing
    legacy_file = tmp_path / "no_meta.json"
    legacy_file.write_text(json.dumps({"hotwords": {"Emiko": 2.0}}), encoding="utf-8")
    dm.select("no_meta")
    assert dm.active_meta == {}
    assert dm.active_hotwords == {"Emiko": 2.0}

    weird_meta = tmp_path / "weird_meta.json"
    weird_meta.write_text(
        json.dumps({
            "_meta": {
                "title": None,
                "author": 12345,
                "publication_year": True,
                "language": None,
            },
            "hotwords": {"Emiko": 2.0},
        }),
        encoding="utf-8",
    )
    dm.select("weird_meta")
    assert dm.active_meta == {}
    assert dm.active_hotwords == {"Emiko": 2.0}


def test_validate_hub_dictionary_publication_year_and_null_meta():
    meta, _, _ = validate_hub_dictionary({
        "_meta": {
            "title": "The Windup Girl",
            "author": None,
            "publication_year": 2009,
            "language": "en",
        },
        "hotwords": {"Emiko": 2.5},
    })
    assert meta == {
        "title": "The Windup Girl",
        "publication_year": "2009",
        "language": "en",
    }

    meta_str, _, _ = validate_hub_dictionary({
        "_meta": {"publication_year": "1975", "language": ""},
        "hotwords": {"Emiko": 2.5},
    })
    assert meta_str == {"publication_year": "1975"}

    for bad_year in (True, 0, 10000, 2009.5, "2009\u202e", "1" * 20):
        with pytest.raises(ValueError):
            validate_hub_dictionary({
                "_meta": {"publication_year": bad_year},
                "hotwords": {"Emiko": 2.5},
            })


def test_repo_existing_dictionaries_have_expected_metadata():
    repo_root = Path(__file__).resolve().parent.parent
    example_path = repo_root / "dictionaries" / "example.json"
    assert example_path.is_file()
    data = json.loads(example_path.read_text(encoding="utf-8"))
    assert "_meta" in data
    meta = data["_meta"]
    for key in ("title", "author", "publication_year", "language"):
        assert key in meta
    assert meta["language"] == "en"


def test_dictionary_refresh_reloads_disk_edits_and_new_files(tmp_path: Path):
    dm = DictionaryManager(tmp_path, default_dict="book1")
    v0 = dm.hotwords_version

    # Drop a new dictionary file on disk and edit the active dictionary externally
    (tmp_path / "book2.json").write_text(
        json.dumps({"_meta": {"language": "ja"}, "hotwords": {"Kurosawa": 3.0}, "replacements": {}}),
        encoding="utf-8",
    )
    (tmp_path / "book1.json").write_text(
        json.dumps({
            "_meta": {"title": "Edited", "language": "es"},
            "hotwords": {"Quixote": 3.5},
            "replacements": {"Quixote": ["keyote"]},
        }),
        encoding="utf-8",
    )

    active, names = dm.refresh()
    assert active == "book1"
    assert names == ["book1", "book2"]
    assert dm.active_meta == {"title": "Edited", "language": "es"}
    assert dm.active_hotwords == {"Quixote": 3.5}
    assert dm.apply("keyote") == "Quixote"
    assert dm.hotwords_version > v0

    # External deletion of the active file safely resets to None (Off)
    (tmp_path / "book1.json").unlink()
    active2, names2 = dm.refresh()
    assert active2 == ""
    assert names2 == ["book2"]
    assert dm.active_meta == {}
    assert dm.active_hotwords == {}


def test_default_dictionary_populated_and_restored_when_missing(tmp_path: Path):
    # Empty directory -> creates example.json with Moby-Dick starter entries
    dm = DictionaryManager(tmp_path, default_dict="example")
    example_path = tmp_path / "example.json"
    assert example_path.is_file()
    assert dm.active_name == "example"
    assert dm.active_meta["title"] == "Moby-Dick"
    assert dm.active_meta["author"] == "Herman Melville"
    assert dm.active_meta["publication_year"] == "1851"
    assert dm.active_meta["language"] == "en"
    assert 1 <= len(dm.active_hotwords) <= 20
    assert all(w == 2.5 for w in dm.active_hotwords.values())
    assert 1 <= len(dm.active_rules) <= 20
    assert dm.apply("Quick wig sailed on the peapod.") == "Queequeg sailed on the Pequod."

    # Passes Hub validation schema as well
    raw = json.loads(example_path.read_text(encoding="utf-8"))
    validate_hub_dictionary(raw)

    # Deleted externally + refresh() -> restored automatically
    example_path.unlink()
    active, names = dm.refresh()
    assert example_path.is_file()
    assert active == "example"
    assert "example" in names

    # Deleted via delete("example") -> restored cleanly on disk
    dm.delete("example")
    assert example_path.is_file()

    # Even if .last_dict is "" (None/Off), startup ensures example.json exists without overriding Off
    example_path.unlink()
    dm2 = DictionaryManager(tmp_path, default_dict="example")
    assert example_path.is_file()
    assert dm2.active_name == ""




