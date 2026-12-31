from pathlib import Path
import pytest

from core import transcript_store as ts


def test_safe_filename_and_traversal_blocking(tmp_path: Path):
    assert ts.safe_filename_stem("Chapter 1: Hello/World?") == "Chapter_1_Hello_World"
    assert ts.safe_filename_stem("CON") == "transcript"

    with pytest.raises(ValueError):
        ts.safe_transcript_path(tmp_path, "../escape.json")
    with pytest.raises(ValueError):
        ts.safe_transcript_path(tmp_path, "NUL.json")

    ok = ts.safe_transcript_path(tmp_path, "my_book")
    assert ok == tmp_path.resolve() / "my_book.json"


def test_write_append_merge_and_list_transcripts(tmp_path: Path):
    first = ts.export_transcript_dict(
        captions=[
            {"id": 1, "epoch": 1, "start_time": 1.0, "end_time": 3.0, "text": "Old line one"},
            {"id": 2, "epoch": 1, "start_time": 5.0, "end_time": 7.0, "text": "Kept line two"},
        ],
        chapter_titles={1: "Chapter 1"},
        track_epoch=1,
        default_model="nemotron_35_int8",
        source="extension",
    )
    path, count = ts.write_transcript_file(tmp_path, "book.json", first, append=False)
    assert path.name == "book.json"
    assert count == 2

    # Append overlapping [1.5, 2.5] (replaces "Old line one") + new [8.0, 9.0]
    incoming = ts.export_transcript_dict(
        captions=[
            {"id": 1, "epoch": 1, "start_time": 1.5, "end_time": 2.5, "text": "Updated line one"},
            {"id": 2, "epoch": 1, "start_time": 8.0, "end_time": 9.0, "text": "New line three"},
        ],
        chapter_titles={1: "Chapter 1"},
        track_epoch=1,
        default_model="nemotron_35_int8",
        source="extension",
    )
    _, merged_count = ts.write_transcript_file(tmp_path, "book.json", incoming, append=True)
    assert merged_count == 3

    listing = ts.list_transcripts(tmp_path)
    assert listing["total_count"] == 1
    assert listing["items"][0]["name"] == "book.json"
    assert listing["items"][0]["count"] == 3
    assert listing["items"][0]["title"] == "Chapter 1"


def test_parse_loaded_transcript_validation():
    items, chapters = ts.parse_loaded_transcript(
        {
            "chapters": {"1": "Intro"},
            "captions": [
                {"epoch": 1, "start_time": 2.0, "end_time": 1.0, "text": "Hello"},
                {"epoch": 1, "text": "   "},  # skipped
            ],
        },
        default_model="nemotron_35_int8",
    )
    assert chapters == {"1": "Intro"}
    assert len(items) == 1
    assert items[0]["start_time"] == 2.0
    assert items[0]["end_time"] == 2.0  # clamped >= start_time

    with pytest.raises(ValueError, match="no caption entries"):
        ts.parse_loaded_transcript({"captions": []}, default_model="nemotron_35_int8")


def test_read_transcript_file_hardening(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ts.read_transcript_file(tmp_path, "missing.json")

    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"captions": [{"text": "hi", "start_time": NaN}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON"):
        ts.read_transcript_file(tmp_path, "nan.json")

    nullbyte_file = tmp_path / "nullbyte.json"
    nullbyte_file.write_bytes(b'{"captions": [{"text": "hi\x00"}]}')
    with pytest.raises(ValueError, match="Null bytes"):
        ts.read_transcript_file(tmp_path, "nullbyte.json")

    big_file = tmp_path / "big.json"
    big_file.write_bytes(b'{"captions": []}' + b" " * 200)
    with pytest.raises(ValueError, match="limit"):
        ts.read_transcript_file(tmp_path, "big.json", max_bytes=64)


def test_parse_loaded_transcript_hardening():
    with pytest.raises(ValueError, match="Unsupported transcript format"):
        ts.parse_loaded_transcript(
            {"format": "other_format", "captions": [{"text": "Hi"}]},
            default_model="nemotron_35_int8",
        )

    for bad_ver in (2, True, "1"):
        with pytest.raises(ValueError, match="Unsupported transcript version"):
            ts.parse_loaded_transcript(
                {"format": "mynaread_transcript", "version": bad_ver, "captions": [{"text": "Hi"}]},
                default_model="nemotron_35_int8",
            )

    items, chapters = ts.parse_loaded_transcript(
        {
            "format": "mynaread_transcript",
            "version": 1,
            "chapters": {"1": "Ch\u202e 1\x07", "bad": "skip", "-1": "neg"},
            "captions": [
                {"text": 12345},  # non-string skipped
                {
                    "epoch": True,
                    "start_time": True,
                    "end_time": False,
                    "text": "Hello\u202e\x1b world",
                    "model": "mod\x00el",
                },
            ],
        },
        default_model="nemotron_35_int8",
    )
    assert chapters == {"1": "Ch 1"}
    assert len(items) == 1
    assert items[0]["raw_epoch"] == 1
    assert items[0]["start_time"] is None
    assert items[0]["end_time"] is None
    assert items[0]["text"] == "Hello world"
    assert items[0]["model"] == "model"

    # Caption count cap enforced
    too_many = [{"text": "x"} for _ in range(ts.MAX_TRANSCRIPT_CAPTIONS + 1)]
    with pytest.raises(ValueError, match="caption limit"):
        ts.parse_loaded_transcript({"captions": too_many}, default_model="nemotron_35_int8")


def test_transcript_total_chars_cap(monkeypatch):
    monkeypatch.setattr(ts, "MAX_TRANSCRIPT_TOTAL_CHARS", 50)
    with pytest.raises(ValueError, match="character limit"):
        ts.parse_loaded_transcript(
            {"captions": [{"text": "a" * 30}, {"text": "b" * 30}]},
            default_model="nemotron_35_int8",
        )

    existing = {"captions": [{"epoch": 1, "start_time": 0.0, "end_time": 1.0, "text": "a" * 30}]}
    incoming = {"captions": [{"epoch": 1, "start_time": 5.0, "end_time": 6.0, "text": "b" * 30}]}
    with pytest.raises(ValueError, match="character limit"):
        ts.merge_transcript_dicts(existing, incoming)


def test_export_transcript_dict_current_track_only_vs_all_tracks():
    captions = [
        {"id": 1, "epoch": 1, "start_time": 0.0, "end_time": 1.0, "text": "Track one"},
        {"id": 2, "epoch": 2, "start_time": 0.0, "end_time": 1.5, "text": "Track two"},
    ]
    chapters = {1: "Chapter 1", 2: "Chapter 2"}

    cur_only = ts.export_transcript_dict(
        captions=captions,
        chapter_titles=chapters,
        track_epoch=2,
        default_model="nemotron_35_int8",
        source="extension",
        current_track_only=True,
    )
    assert cur_only["title"] == "Chapter 2"
    assert cur_only["chapters"] == {"2": "Chapter 2"}
    assert [c["text"] for c in cur_only["captions"]] == ["Track two"]

    all_tracks = ts.export_transcript_dict(
        captions=captions,
        chapter_titles=chapters,
        track_epoch=2,
        default_model="nemotron_35_int8",
        source="extension",
        current_track_only=False,
    )
    assert all_tracks["chapters"] == {"1": "Chapter 1", "2": "Chapter 2"}
    assert [c["text"] for c in all_tracks["captions"]] == ["Track one", "Track two"]


def test_bilingual_original_text_preserved_across_export_merge_and_load(tmp_path: Path):
    first = ts.export_transcript_dict(
        captions=[
            {
                "id": 1,
                "epoch": 1,
                "start_time": 0.5,
                "end_time": 2.0,
                "text": "Good morning",
                "original_text": "おはようございます",
            },
            {
                "id": 2,
                "epoch": 1,
                "start_time": 3.0,
                "end_time": 4.0,
                "text": "Plain caption",
            },
        ],
        chapter_titles={1: "Episode 1"},
        track_epoch=1,
        default_model="kotoba_whisper_bilingual_int8",
        source="extension",
    )
    assert first["captions"][0]["original_text"] == "おはようございます"
    assert "original_text" not in first["captions"][1]

    ts.write_transcript_file(tmp_path, "bilingual.json", first, append=False)

    incoming = ts.export_transcript_dict(
        captions=[
            {
                "id": 3,
                "epoch": 1,
                "start_time": 5.0,
                "end_time": 6.5,
                "text": "See you later",
                "original_text": "またね",
            },
        ],
        chapter_titles={1: "Episode 1"},
        track_epoch=1,
        default_model="kotoba_whisper_bilingual_int8",
        source="extension",
    )
    _, merged_count = ts.write_transcript_file(tmp_path, "bilingual.json", incoming, append=True)
    assert merged_count == 3

    _, loaded_raw = ts.read_transcript_file(tmp_path, "bilingual.json")
    items, chapters = ts.parse_loaded_transcript(
        loaded_raw, default_model="kotoba_whisper_bilingual_int8"
    )
    assert chapters == {"1": "Episode 1"}
    assert [i["text"] for i in items] == ["Good morning", "Plain caption", "See you later"]
    assert items[0]["original_text"] == "おはようございます"
    assert "original_text" not in items[1]
    assert items[2]["original_text"] == "またね"



