"""`python -m oragon stats` with requests to other servers, grouped by
runtime, and the opt-in OpenTelemetry span per request.

The servers are `fake_openai_server.FakeServer`; OpenTelemetry is a stand-in
module recording spans, so the real package is never needed.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import Oragon, _observability, user  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("ORAGON_MODEL_DIR", raising=False)
    monkeypatch.delenv("ORAGON_OBSERVABILITY", raising=False)
    monkeypatch.delenv("ORAGON_OTEL", raising=False)
    from oragon.config import config

    monkeypatch.setattr(config, "model_dir", None)
    monkeypatch.setattr(_observability, "_otel_tracer", None)
    monkeypatch.setattr(_observability, "_otel_failed", False)
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def servers():
    made = [FakeServer(flavor="ollama", models=["qwen2.5:1.5b"]), FakeServer(flavor="lmstudio", models=["llama-8b"])]
    yield made
    for fake in made:
        fake.close()


def test_requests_to_other_servers_are_in_stats_by_runtime(servers, capsys):
    ollama, studio = servers
    ollama.reply("one", reply_id="a1", usage={"prompt_tokens": 10, "completion_tokens": 3})
    ollama.reply("two", reply_id="a2", usage={"prompt_tokens": 4, "completion_tokens": 1})
    studio.reply("three", reply_id="b1", usage={"prompt_tokens": 7, "completion_tokens": 2})
    on_ollama, on_studio = Oragon(base_url=ollama.root), Oragon(base_url=studio.root)
    on_ollama.chat.generate(messages=[user("x")])
    on_ollama.chat.generate(messages=[user("y")])
    on_studio.chat.generate(messages=[user("z")])

    data = _observability.summary(days=1)
    assert data["requests"] == 3
    runtimes = data["by_runtime"]
    assert runtimes["ollama"]["requests"] == 2
    assert runtimes["ollama"]["prompt_tokens"] == 14 and runtimes["ollama"]["completion_tokens"] == 4
    assert runtimes["lmstudio"]["requests"] == 1 and runtimes["lmstudio"]["errors"] == 0
    assert runtimes["ollama"]["latency_ms"]["p50"] is not None
    assert "qwen2.5:1.5b (remote:ollama)" in data["by_model"]

    _observability.emit_summary(data)
    out = capsys.readouterr().out
    assert "by runtime:" in out and "  ollama: 2 requests, 14 prompt / 4 completion tokens" in out
    assert "by model:" in out and "llama-8b (remote:lmstudio)" in out


def test_a_failed_request_counts_against_its_runtime(servers):
    ollama, _ = servers
    ollama.fail(400, {"error": "bad request"})
    with pytest.raises(Exception):
        Oragon(base_url=ollama.root).chat.generate(messages=[user("x")])
    row = _observability.summary(days=1)["by_runtime"]["ollama"]
    assert row["requests"] == 1 and row["errors"] == 1


def test_a_row_with_no_session_is_still_recorded():
    _observability.record_request(
        request_id="r1", engine="remote:lmstudio", model="m", prompt_tokens=1, completion_tokens=1,
        ttft_ms=None, total_ms=5.0, finish="stop", session=None,
    )
    assert _observability.summary(days=1)["by_runtime"] == {
        "lmstudio": {"requests": 1, "prompt_tokens": 1, "completion_tokens": 1, "errors": 0,
                     "latency_ms": {"p50": 5.0, "p95": 5.0}},
    }


def test_runtime_names():
    assert _observability.runtime_of("remote:ollama") == "ollama"
    assert _observability.runtime_of("embedded") == "oragon"
    assert _observability.runtime_of("shared") == "oragon"
    assert _observability.runtime_of("hosted") == "hosted"


def test_empty_stats_still_print():
    _observability.emit_summary({"days": 7.0, "requests": 0, "enabled": True})


class _Span:
    def __init__(self, name, kind, attributes, start_time):
        self.name, self.kind, self.attributes, self.start = name, kind, dict(attributes), start_time
        self.status = None
        self.end_time = None

    def set_status(self, status):
        self.status = status

    def end(self, end_time=None):
        self.end_time = end_time


@pytest.fixture
def otel(monkeypatch):
    """A stand-in `opentelemetry` package that keeps the spans it is given."""
    spans = []

    class Tracer:
        def start_span(self, name, kind=None, attributes=None, start_time=None):
            span = _Span(name, kind, attributes or {}, start_time)
            spans.append(span)
            return span

    trace = types.ModuleType("opentelemetry.trace")
    trace.get_tracer = lambda name, version=None: Tracer()
    trace.SpanKind = types.SimpleNamespace(CLIENT="client")
    trace.StatusCode = types.SimpleNamespace(ERROR="error")
    trace.Status = lambda code, description=None: (code, description)
    package = types.ModuleType("opentelemetry")
    package.trace = trace
    monkeypatch.setitem(sys.modules, "opentelemetry", package)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace)
    return spans


def test_otel_is_off_and_never_imported_by_default(servers, monkeypatch):
    monkeypatch.delitem(sys.modules, "opentelemetry", raising=False)
    monkeypatch.delitem(sys.modules, "opentelemetry.trace", raising=False)
    Oragon(base_url=servers[0].root).chat.generate(messages=[user("x")])
    assert "opentelemetry" not in sys.modules


def test_one_genai_span_per_request(servers, otel, monkeypatch):
    monkeypatch.setenv("ORAGON_OTEL", "1")
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")  # spans do not need the local store
    ollama, _ = servers
    ollama.reply("hi", usage={"prompt_tokens": 9, "completion_tokens": 4})
    Oragon(base_url=ollama.root).chat.generate(messages=[user("x")])
    (span,) = otel
    assert span.name == "chat qwen2.5:1.5b" and span.kind == "client"
    assert span.attributes["gen_ai.system"] == "ollama"
    assert span.attributes["gen_ai.request.model"] == "qwen2.5:1.5b"
    assert span.attributes["gen_ai.usage.input_tokens"] == 9
    assert span.attributes["gen_ai.usage.output_tokens"] == 4
    assert span.attributes["gen_ai.operation.name"] == "chat"
    assert span.end_time >= span.start and span.status is None


def test_a_failed_request_is_an_error_span(otel, monkeypatch):
    monkeypatch.setenv("ORAGON_OTEL", "1")
    _observability.record_request(
        request_id="e1", engine="embedded", model="m", prompt_tokens=None, completion_tokens=None,
        ttft_ms=None, total_ms=12.0, finish="error", error_code="engine_busy",
    )
    (span,) = otel
    assert span.attributes["gen_ai.system"] == "oragon" and span.attributes["error.type"] == "engine_busy"
    assert "gen_ai.usage.input_tokens" not in span.attributes
    assert span.status == ("error", "engine_busy")
    assert span.end_time - span.start == 12_000_000


def test_otel_requested_but_not_installed_warns_once_and_records_anyway(monkeypatch, caplog):
    monkeypatch.setenv("ORAGON_OTEL", "1")
    monkeypatch.setitem(sys.modules, "opentelemetry", None)  # import fails
    for n in range(2):
        _observability.record_request(
            request_id=f"n{n}", engine="remote:ollama", model="m", prompt_tokens=1, completion_tokens=1,
            ttft_ms=None, total_ms=1.0, finish="stop",
        )
    assert sum("oragon[otel]" in r.getMessage() for r in caplog.records) == 1
    assert _observability.summary(days=1)["requests"] == 2
