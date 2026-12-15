"""The opt-in JSONL request log: one line per request, never content."""

from __future__ import annotations

import json

from oragon import _observability


def _record(**kw):
    base = {"request_id": "r1", "engine": "remote:ollama", "model": "m", "prompt_tokens": 5,
                "completion_tokens": 2, "ttft_ms": 12.0, "total_ms": 40.0, "finish": "stop"}
    base.update(kw)
    _observability.record_request(**base)


def test_off_by_default_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("ORAGON_REQUEST_LOG", raising=False)
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    assert _observability.request_log_path() is None
    _record()
    assert not list(tmp_path.iterdir())


def test_a_named_file_gets_one_line_per_request_without_content(tmp_path, monkeypatch):
    log = tmp_path / "req.jsonl"
    monkeypatch.setenv("ORAGON_REQUEST_LOG", str(log))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _record(request_id="a")
    _record(request_id="b", finish="error", error_code="overloaded")
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["id"] for line in lines] == ["a", "b"]
    assert lines[1]["error_code"] == "overloaded"
    assert set(lines[0]) == {"ts", "id", "engine", "runtime", "server", "model", "runtime_version",
                             "prompt_tokens", "completion_tokens", "ttft_ms", "total_ms", "finish", "error_code"}


def test_the_log_is_bounded(tmp_path, monkeypatch):
    log = tmp_path / "req.jsonl"
    monkeypatch.setenv("ORAGON_REQUEST_LOG", str(log))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    monkeypatch.setattr(_observability, "_LOG_MAX_BYTES", 400)
    for i in range(20):
        _record(request_id=f"r{i}")
    assert log.stat().st_size <= 400
    assert (tmp_path / "req.jsonl.1").exists()
