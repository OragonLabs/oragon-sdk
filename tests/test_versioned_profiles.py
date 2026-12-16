"""Quirk profiles by runtime version: what holds for which release."""

from __future__ import annotations

import json
import logging

import pytest

from oragon.runtimes import Server, _profiles, profile
from oragon.runtimes._profiles import parse_version


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ORAGON_RUNTIME_PROFILES", raising=False)
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.mark.parametrize("text,numbers", [
    ("0.32.6", (0, 32, 6)),
    ("v0.32.6", (0, 32, 6)),
    ("0.32.6-rc1", (0, 32, 6)),
    ("0.11.0+cu128", (0, 11)),
    ("0.4.0 (build 3)", (0, 4)),
    ("0.5", (0, 5)),
    ("0.5.0", (0, 5)),
    ("10", (10,)),
    ("0", (0,)),
    ("release-2", (2,)),
])
def test_versions_are_read_by_their_numbers(text, numbers):
    assert parse_version(text) == numbers


@pytest.mark.parametrize("text", [None, "", "latest", "dev", 3, ["0.1"]])
def test_a_version_without_numbers_is_none(text):
    assert parse_version(text) is None


def test_order_is_numeric_not_textual():
    assert parse_version("0.32.6") > parse_version("0.4.0")
    assert parse_version("0.15.5") < parse_version("0.32.6") < parse_version("0.40.19")


def _with_profile(tmp_path, monkeypatch, raw):
    folder = tmp_path / "profiles"
    folder.mkdir(exist_ok=True)
    (folder / f"{raw['id']}.json").write_text(json.dumps(raw))
    monkeypatch.setenv("ORAGON_RUNTIME_PROFILES", str(folder))
    _profiles._reset_for_tests()
    return profile(raw["id"])


RAW = {
    "id": "mine",
    "features": {"finish_length": None, "stream_usage": True, "json_schema": True},
    "reasoning_fields": ["reasoning"],
    "notes": "Base note.",
    "versions": [
        {"from": None, "until": "1.2", "features": {"finish_length": False, "stream_usage": False}, "notes": "Old."},
        {"from": "1.2", "until": None, "features": {"finish_length": True}},
        {"from": "1.5.0", "until": "2.0", "features": {"json_schema": False}, "reasoning_fields": ["reasoning_content"],
         "notes": "Middle."},
        {"from": "1.5.0", "features": {"json_schema": True}},
    ],
}


def test_overrides_apply_on_top_of_the_base(tmp_path, monkeypatch):
    base = _with_profile(tmp_path, monkeypatch, RAW)
    old = base.for_version("1.1.9")
    assert old.supports("finish_length") is False and old.supports("stream_usage") is False
    assert old.notes == "Base note. Old."
    new = base.for_version("1.2.0")
    assert new.supports("finish_length") is True and new.supports("stream_usage") is True
    assert new.notes == "Base note."


def test_until_is_exclusive_and_later_entries_win(tmp_path, monkeypatch):
    base = _with_profile(tmp_path, monkeypatch, RAW)
    middle = base.for_version("1.7")
    # Both 1.5 entries hold; the later one sets json_schema back.
    assert middle.supports("json_schema") is True
    assert middle.reasoning_fields == ("reasoning_content",)
    assert "Middle." in middle.notes
    assert base.for_version("2.0").reasoning_fields == ("reasoning",)


def test_an_unknown_version_gets_the_base_profile(tmp_path, monkeypatch):
    base = _with_profile(tmp_path, monkeypatch, RAW)
    for version in (None, "", "nightly"):
        assert base.for_version(version) is base
    assert base.supports("finish_length") is None


def test_bad_entries_are_skipped_with_a_warning(tmp_path, monkeypatch, caplog):
    raw = {
        "id": "messy",
        "features": {"json_schema": True},
        "versions": [
            "not an entry",
            {"from": "soon", "features": {"json_schema": False}},
            {"from": 1.5, "features": {"json_schema": False}},
            {"from": "1.0", "features": {"json_schema": "no", "bogus": True, "tool_choice": False},
             "reasoning_fields": "reasoning", "notes": 7},
            {"until": "0.5", "features": None},
        ],
    }
    with caplog.at_level(logging.WARNING, logger="oragon"):
        prof = _with_profile(tmp_path, monkeypatch, raw)
    assert len(prof.versions) == 2
    later = prof.for_version("1.1")
    assert later.supports("json_schema") is True  # "no" is not a feature value
    assert later.supports("tool_choice") is False
    assert "bogus" not in later.features
    assert sum("version entry" in r.getMessage() for r in caplog.records) == 3


@pytest.mark.parametrize("versions", [None, "x", {}, 3])
def test_versions_of_the_wrong_type_mean_none(tmp_path, monkeypatch, versions):
    prof = _with_profile(tmp_path, monkeypatch, {"id": "odd", "versions": versions})
    assert prof.versions == () and prof.for_version("1.0") is prof


def test_a_server_sees_its_own_version_of_the_profile():
    old = Server("ollama", "Ollama", "http://127.0.0.1:11434/v1", "http://127.0.0.1:11434", version="0.30.0")
    new = Server("ollama", "Ollama", "http://127.0.0.1:11434/v1", "http://127.0.0.1:11434", version="0.40.19")
    unknown = Server("ollama", "Ollama", "http://127.0.0.1:11434/v1", "http://127.0.0.1:11434")
    assert old.profile.supports("finish_length") is False
    assert old.profile.supports("stream_usage") is False
    assert new.profile.supports("finish_length") is True
    assert new.profile.supports("stream_usage") is True
    assert unknown.profile.supports("finish_length") is None


def test_ollama_entries_carry_the_documented_changes():
    ollama = profile("ollama")
    assert ollama.address_env == "OLLAMA_HOST"
    assert ollama.supports("json_schema") is True and ollama.supports("tool_choice") is False
    assert "stateless" in ollama.notes
    assert "GPU memory" in ollama.for_version("0.15.5").notes
    assert "GPU memory" not in ollama.for_version("0.15.4").notes
    assert "refused rather than cut" in ollama.for_version("0.31.0").notes


def test_every_shipped_profile_reads_cleanly(caplog):
    with caplog.at_level(logging.WARNING, logger="oragon"):
        _profiles._reset_for_tests()
        known = _profiles.profiles()
    assert not [r for r in caplog.records if "profile" in r.getMessage() or "version entry" in r.getMessage()]
    assert {"ollama", "lmstudio", "vllm", "llamacpp", "generic", "foundry-local"} <= set(known)


def test_a_versioned_profile_is_reused_not_rebuilt():
    ollama = profile("ollama")
    assert ollama.for_version("0.40.19") is ollama.for_version("0.40.19")
