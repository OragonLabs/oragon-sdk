"""What an enterprise review asks of a `base_url=` client, and what a
contributor needs to report a server.

- plain http:// to a server on the internet is a warning; this machine and
  private networks stay quiet;
- opt-in fallback servers, with every switch logged and 4xx never resent;
- one structured event per request on the `oragon.requests` logger, never
  on the console unless the application asks, never with content;
- the developer's own filter over those events and the JSONL log;
- `doctor --report FILE` (and `--deep`), and one line per server on what
  Oragon's engine adds;
- `ORAGON_OTEL_SEMCONV` choosing the span attribute names.

Every server is `fake_openai_server.FakeServer` on 127.0.0.1. No engine and
no model is started.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

import oragon  # noqa: E402
from oragon import AsyncOragon, Oragon, _doctor, _doctor_servers, _logging, _observability, user  # noqa: E402
from oragon._core.api_error import ApiError  # noqa: E402
from oragon.local.errors import MalformedRequestError, ServerNotRunningError  # noqa: E402
from oragon.remote import _fallback, _network  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402

PROMPT = "the quarterly numbers for project nightingale"
ANSWER = "revenue rose by eleven percent"


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    for name in ("ORAGON_REQUEST_LOG", "ORAGON_OTEL", "ORAGON_OTEL_SEMCONV", "ORAGON_MODEL_DIR"):
        monkeypatch.delenv(name, raising=False)
    from oragon.config import config

    monkeypatch.setattr(config, "model_dir", None)
    monkeypatch.setattr(_doctor_servers, "_lan_addresses", list)
    monkeypatch.setattr(_doctor_servers, "_in_container", lambda: False)
    monkeypatch.setattr(_observability, "_otel_tracer", None)
    monkeypatch.setattr(_observability, "_otel_failed", False)
    monkeypatch.setattr(_observability, "_filter_warned", False)
    _observability._semconv_warned.clear()
    _network._reset_for_tests()
    _profiles._reset_for_tests()
    yield
    oragon.set_request_filter(None)
    _profiles._reset_for_tests()


@pytest.fixture
def fakes():
    made = []

    def make(**kw):
        fake = FakeServer(**kw)
        made.append(fake)
        return fake

    yield make
    for fake in made:
        fake.close()


def _dead_address() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _chat_posts(fake):
    return [r for r in fake.requests if r["path"].endswith("/chat/completions")]


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# -- 1. plain http on the internet ------------------------------------------


@pytest.mark.parametrize("url,where", [
    ("http://127.0.0.1:8000", "machine"),
    ("http://localhost:11434", "machine"),
    ("http://[::1]:8000", "machine"),
    ("http://host.docker.internal:8000", "machine"),
    ("http://10.1.2.3:8000", "network"),
    ("http://172.16.0.9", "network"),
    ("http://192.168.1.20:1234", "network"),
    ("http://[fd12:3456::1]:8000", "network"),
    ("http://100.64.0.7", "network"),
    ("http://8.8.8.8:8000", "internet"),
])
def test_where_a_server_is(url, where):
    assert _network.scope(url) == where


def test_plain_http_on_the_internet_warns_once(caplog):
    caplog.set_level(logging.WARNING, logger="oragon")
    _network.check_plain_http("http://8.8.8.8:8000")
    _network.check_plain_http("http://8.8.8.8:8000")
    (line,) = _warnings(caplog)
    assert "http://8.8.8.8:8000" in line and "unencrypted" in line


@pytest.mark.parametrize("url", ["https://8.8.8.8", "http://127.0.0.1:9", "http://10.0.0.2:8000", "http://[fd00::2]"])
def test_https_this_machine_and_private_networks_stay_quiet(url, caplog):
    caplog.set_level(logging.WARNING, logger="oragon")
    _network.check_plain_http(url)
    assert not _warnings(caplog)


def test_a_client_warns_when_its_server_is_on_the_internet_over_http(fakes, caplog, monkeypatch):
    fake = fakes()
    caplog.set_level(logging.WARNING, logger="oragon")
    Oragon(base_url=fake.root).chat.generate(messages=[user("x")])
    assert not any("unencrypted" in line for line in _warnings(caplog))
    # The same server, as if it were across the internet.
    monkeypatch.setattr(_network, "scope", lambda url: "internet")
    Oragon(base_url=fake.root).chat.generate(messages=[user("x")])
    assert sum("unencrypted" in line for line in _warnings(caplog)) == 1


# -- 2. fallback servers ----------------------------------------------------


def test_fallback_is_off_by_default():
    with pytest.raises(ServerNotRunningError):
        Oragon(base_url=_dead_address()).chat.generate(messages=[user("x")])


def test_fallback_urls_needs_base_url():
    with pytest.raises(ApiError):
        Oragon(fallback_urls=["http://127.0.0.1:1"])
    with pytest.raises(ApiError):
        Oragon(base_url="http://127.0.0.1:1", fallback_urls=[3])


def test_a_server_that_is_not_running_hands_over_to_the_next(fakes, caplog):
    dead, spare = _dead_address(), fakes()
    spare.reply("from the spare")
    caplog.set_level(logging.WARNING, logger="oragon")
    client = Oragon(base_url=dead, fallback_urls=[spare.root])
    answer = client.chat.generate(messages=[user("x")])
    assert answer.choices[0].message.content == "from the spare"
    assert client.server.base_url.startswith(spare.root)
    (switch,) = [line for line in _warnings(caplog) if "instead" in line]
    assert dead in switch and spare.root in switch
    # A fallback on this machine says nothing about prompts leaving it.
    assert not any("leave" in line for line in _warnings(caplog))


@pytest.mark.parametrize("status", [500, 503])
def test_a_failing_or_busy_server_hands_over_after_its_retries(fakes, status, caplog):
    first, second = fakes(), fakes()
    for _ in range(4):  # the first try and the SDK's three retries
        first.fail(status, {"error": {"message": "overloaded"}}, headers={"Retry-After": "0"})
    second.reply("second answered")
    caplog.set_level(logging.WARNING, logger="oragon")
    client = Oragon(base_url=first.root, fallback_urls=[second.root])
    assert client.chat.generate(messages=[user("x")]).choices[0].message.content == "second answered"
    assert len(_chat_posts(first)) == 4 and len(_chat_posts(second)) == 1
    assert client.server.base_url.startswith(second.root)
    assert any(first.root in line and second.root in line for line in _warnings(caplog))


def test_a_request_refused_as_invalid_is_never_sent_elsewhere(fakes):
    first, second = fakes(), fakes()
    first.fail(400, {"error": {"message": "temperature must be at most 2"}})
    client = Oragon(base_url=first.root, fallback_urls=[second.root])
    with pytest.raises(MalformedRequestError):
        client.chat.generate(messages=[user("x")])
    assert not _chat_posts(second)
    assert client.server.base_url.startswith(first.root)


def test_the_client_stays_on_the_fallback_then_tries_the_first_again(fakes, monkeypatch):
    first, second = fakes(), fakes()
    for _ in range(4):
        first.fail(500, {"error": "down"}, headers={"Retry-After": "0"})
    client = Oragon(base_url=first.root, fallback_urls=[second.root])
    client.chat.generate(messages=[user("x")])
    client.chat.generate(messages=[user("y")])
    assert len(_chat_posts(second)) == 2  # stayed on the server that answered
    monkeypatch.setattr(_fallback, "_RETURN_AFTER", 0.0)
    client.chat.generate(messages=[user("z")])
    assert client.server.base_url.startswith(first.root)
    assert len(_chat_posts(first)) == 5


def test_a_fallback_off_this_machine_says_prompts_leave_it(fakes, caplog, monkeypatch):
    spare = fakes()
    monkeypatch.setattr(_network, "leaves_machine", lambda url: True)
    caplog.set_level(logging.WARNING, logger="oragon")
    Oragon(base_url=_dead_address(), fallback_urls=[spare.root]).chat.generate(messages=[user("x")])
    assert any("prompts now leave this machine" in line and spare.root in line for line in _warnings(caplog))


def test_a_stream_hands_over_before_its_first_event(fakes):
    spare = fakes()
    spare.stream([{"content": "hel"}, {"content": "lo", "finish_reason": "stop"}])
    client = Oragon(base_url=_dead_address(), fallback_urls=[spare.root])
    parts = list(client.chat.generate(messages=[user("x")], stream=True))
    assert "".join(p for p in parts if isinstance(p, str)) == "hello"


def test_every_server_down_raises_the_typed_error():
    client = Oragon(base_url=_dead_address(), fallback_urls=[_dead_address()])
    with pytest.raises(ServerNotRunningError):
        client.chat.generate(messages=[user("x")])


def test_async_client_takes_fallback_urls(fakes):
    spare = fakes()
    spare.reply("async spare")

    async def main():
        client = AsyncOragon(base_url=_dead_address(), fallback_urls=[spare.root])
        try:
            return await client.chat.generate(messages=[user("x")])
        finally:
            await client.aclose()

    assert asyncio.run(main()).choices[0].message.content == "async spare"


def test_switchable_errors():
    from oragon.local.errors import EngineBusyError, RateLimitedError, ServerError

    assert _fallback.switchable(ServerNotRunningError(body="x"))
    assert _fallback.switchable(EngineBusyError(body="x"))
    assert _fallback.switchable(ServerError(body="x"))
    assert not _fallback.switchable(RateLimitedError(body="x"))
    assert not _fallback.switchable(MalformedRequestError(body="x"))


# -- 3. request events on `oragon.requests` ----------------------------------


class _Keep(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def events():
    keep = _Keep()
    target = logging.getLogger("oragon.requests")
    old_level = target.level
    target.addHandler(keep)
    target.setLevel(logging.INFO)
    yield keep.records
    target.removeHandler(keep)
    target.setLevel(old_level)


_EVENT_KEYS = {"ts", "id", "engine", "runtime", "server", "model", "runtime_version", "prompt_tokens",
               "completion_tokens", "ttft_ms", "total_ms", "finish", "error_code"}


def test_one_event_per_request_with_no_content(fakes, events):
    fake = fakes(flavor="ollama", models=["qwen2.5:1.5b"])
    fake.reply(ANSWER, usage={"prompt_tokens": 12, "completion_tokens": 6})
    Oragon(base_url=fake.root).chat.generate(messages=[user(PROMPT)])
    (record,) = events
    event = record.oragon_request
    assert set(event) == _EVENT_KEYS
    assert record.levelno == logging.INFO and record.name == "oragon.requests"
    assert event["runtime"] == "ollama" and event["engine"] == "remote:ollama"
    assert event["server"].startswith(fake.root) and event["runtime_version"] == "0.40.19"
    assert event["model"] == "qwen2.5:1.5b" and event["finish"] == "stop"
    assert (event["prompt_tokens"], event["completion_tokens"]) == (12, 6)
    seen = json.dumps(event) + record.getMessage()
    assert PROMPT not in seen and ANSWER not in seen


def test_a_failed_request_is_an_event_with_its_error_code(fakes, events):
    fake = fakes()
    fake.fail(400, {"error": "bad"})
    with pytest.raises(MalformedRequestError):
        Oragon(base_url=fake.root).chat.generate(messages=[user("x")])
    (record,) = events
    assert record.oragon_request["finish"] == "error" and record.oragon_request["error_code"]


def test_a_server_address_never_carries_a_password():
    assert _observability._address("http://bob:hunter2@10.0.0.2:8000/v1") == "http://10.0.0.2:8000/v1"
    assert _observability._address("http://10.0.0.2:8000/v1") == "http://10.0.0.2:8000/v1"


def test_events_attach_no_handler_and_stay_off_the_debug_console(fakes):
    assert not logging.getLogger("oragon.requests").handlers
    _logging.enable_debug(logging.INFO)
    try:
        handler = _logging._handler
        record = logging.LogRecord("oragon.requests", logging.INFO, __file__, 1, "request", (), None)
        other = logging.LogRecord("oragon.remote", logging.INFO, __file__, 1, "other", (), None)
        assert not handler.filter(record) and handler.filter(other)
    finally:
        _logging.disable_debug()


def test_nothing_is_built_when_nobody_listens(fakes):
    called = []
    oragon.set_request_filter(lambda event: called.append(event) or event)
    fake = fakes()
    Oragon(base_url=fake.root).chat.generate(messages=[user("x")])
    assert called == []  # no JSONL log, no INFO listener: no event made


# -- 4. the developer's filter ----------------------------------------------


def test_the_filter_masks_the_log_and_the_events_but_not_stats(fakes, events, tmp_path, monkeypatch):
    monkeypatch.delenv("ORAGON_OBSERVABILITY", raising=False)
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("ORAGON_REQUEST_LOG", str(log))

    def mask(event):
        return {**event, "model": "masked", "server": None}

    oragon.set_request_filter(mask)
    fake = fakes(flavor="ollama", models=["qwen2.5:1.5b"])
    Oragon(base_url=fake.root).chat.generate(messages=[user("x")])
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["model"] == "masked" and line["server"] is None
    assert events[0].oragon_request["model"] == "masked"
    assert "qwen2.5:1.5b (remote:ollama)" in _observability.summary(days=1)["by_model"]


def test_a_filter_returning_none_drops_the_event(fakes, events, tmp_path, monkeypatch):
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("ORAGON_REQUEST_LOG", str(log))
    oragon.set_request_filter(lambda event: None)
    Oragon(base_url=fakes().root).chat.generate(messages=[user("x")])
    assert not log.exists() and events == []


def test_a_filter_that_raises_drops_the_event_and_warns_once(fakes, events, caplog):
    def broken(event):
        raise KeyError("oops")

    oragon.set_request_filter(broken)
    caplog.set_level(logging.WARNING, logger="oragon")
    client = Oragon(base_url=fakes().root)
    client.chat.generate(messages=[user("x")])
    client.chat.generate(messages=[user("y")])
    assert events == []
    assert sum("request filter" in line for line in _warnings(caplog)) == 1


def test_set_request_filter_takes_a_function_or_none():
    with pytest.raises(TypeError):
        oragon.set_request_filter("mask")
    oragon.set_request_filter(None)
    assert "set_request_filter" in oragon.__all__


# -- 5 and 6. doctor --report and what Oragon's engine adds -----------------


@pytest.fixture
def no_engine(monkeypatch):
    from oragon.local import engine

    monkeypatch.setattr(engine, "_found_binary", lambda: None)


def test_doctor_says_once_what_the_engine_adds(fakes):
    fake = fakes(flavor="ollama", models=["qwen2.5:1.5b"])
    report = _doctor_servers.check(fake.root)
    entry = report["found"][0]
    # Ollama takes JSON schemas and enforces them, so enforced output is not
    # something the engine adds there.
    from oragon.runtimes._probe import TURNS_AWAY_BUSY

    assert entry["oragon_adds"] == [TURNS_AWAY_BUSY, "live speech"]
    out = _doctor_servers.lines(report)
    adds = [line for line in out if "Oragon's engine adds" in line]
    assert len(adds) == 1
    cannot = [line for line in out if "cannot:" in line]
    assert all("bounded queue" not in line for line in cannot)


def test_doctor_adds_nothing_over_oragon_itself(fakes):
    fake = fakes(flavor="oragon")
    report = _doctor_servers.check(fake.root)
    assert report["found"][0]["oragon_adds"] == []
    assert not any("Oragon's engine adds" in line for line in _doctor_servers.lines(report))


def test_doctor_report_file(no_engine, fakes, tmp_path, capsys):
    fake = fakes(flavor="ollama", models=["qwen2.5:1.5b"])
    target = tmp_path / "out" / "report.json"
    assert _doctor.run(base_url=fake.root, api_key="sk-very-secret", report_path=str(target)) == 0
    text = target.read_text()
    assert "sk-very-secret" not in text
    report = json.loads(text)
    assert report["report_version"] == 1 and report["deep"] is False
    (server,) = report["servers"]
    assert server["runtime"] == "ollama" and server["version"] == "0.40.19"
    assert server["profile"]["id"] == "ollama" and "json_schema" in server["profile"]["features"]
    assert server["probed"]["runtime"] == "ollama"
    assert server["disagreements"] == [] and "contract" not in server
    # The normal report still reaches stdout.
    assert "servers    1 found" in capsys.readouterr().out


def test_doctor_report_deep_runs_the_contract_and_shows_disagreements(no_engine, fakes, tmp_path, capsys):
    fake = fakes(flavor="vllm", models=["m"], strict_models=True)
    fake.reply("ok")  # the deep probe's one-token tools request
    fake.reply("OK")  # chat
    fake.stream([{"content": "O"}, {"content": "K", "finish_reason": "stop"}], usage={"prompt_tokens": 3, "completion_tokens": 2})
    fake.fail(400, {"error": {"message": "response_format json_schema is not supported"}})
    fake.reply(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}])
    target = tmp_path / "report.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--hash", action="store_true")
    _doctor.add_arguments(parser)
    args = parser.parse_args(["--json", "--base-url", fake.root, "--report", str(target), "--deep"])
    assert _doctor.run_from_args(args) == 0
    json.loads(capsys.readouterr().out)  # --json stays one document on stdout
    (server,) = json.loads(target.read_text())["servers"]
    checks = {c["name"]: c["status"] for c in server["contract"]["checks"]}
    assert checks["chat"] == "PASS" and checks["json_schema"] == "FAIL" and checks["unknown_model"] == "PASS"
    assert {"feature": "json_schema", "profile": True, "observed": False, "check": "json_schema"} in server["disagreements"]


# -- 7. OpenTelemetry attribute names by semantic-conventions version -------


class _Span:
    def __init__(self, name, attributes):
        self.name, self.attributes = name, dict(attributes)

    def set_status(self, status):
        pass

    def end(self, end_time=None):
        pass


@pytest.fixture
def otel(monkeypatch):
    spans = []

    class Tracer:
        def start_span(self, name, kind=None, attributes=None, start_time=None):
            spans.append(_Span(name, attributes or {}))
            return spans[-1]

    trace = types.ModuleType("opentelemetry.trace")
    trace.get_tracer = lambda name, version=None: Tracer()
    trace.SpanKind = types.SimpleNamespace(CLIENT="client")
    trace.StatusCode = types.SimpleNamespace(ERROR="error")
    trace.Status = lambda code, description=None: (code, description)
    package = types.ModuleType("opentelemetry")
    package.trace = trace
    monkeypatch.setitem(sys.modules, "opentelemetry", package)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace)
    monkeypatch.setenv("ORAGON_OTEL", "1")
    return spans


def _one_span(fakes, otel):
    fake = fakes(flavor="ollama", models=["qwen2.5:1.5b"])
    fake.reply("hi", usage={"prompt_tokens": 9, "completion_tokens": 4})
    Oragon(base_url=fake.root).chat.generate(messages=[user("x")])
    (span,) = otel
    return span.attributes


def test_default_semconv_names_are_unchanged(fakes, otel):
    attrs = _one_span(fakes, otel)
    assert attrs["gen_ai.system"] == "ollama" and attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.usage.input_tokens"] == 9 and attrs["gen_ai.usage.output_tokens"] == 4


def test_older_semconv_names(fakes, otel, monkeypatch):
    monkeypatch.setenv("ORAGON_OTEL_SEMCONV", "1.26.0")
    attrs = _one_span(fakes, otel)
    assert attrs["gen_ai.usage.prompt_tokens"] == 9 and attrs["gen_ai.usage.completion_tokens"] == 4
    assert "gen_ai.operation.name" not in attrs and "gen_ai.usage.input_tokens" not in attrs


def test_newer_semconv_names(fakes, otel, monkeypatch):
    monkeypatch.setenv("ORAGON_OTEL_SEMCONV", "v1.37")
    attrs = _one_span(fakes, otel)
    assert attrs["gen_ai.provider.name"] == "ollama" and "gen_ai.system" not in attrs


@pytest.mark.parametrize("value,system", [("1.30", "gen_ai.system"), ("1.40.0", "gen_ai.provider.name")])
def test_a_version_between_entries_uses_the_one_below(value, system, monkeypatch):
    monkeypatch.setenv("ORAGON_OTEL_SEMCONV", value)
    assert _observability.semconv_names()["system"] == system


@pytest.mark.parametrize("value", ["latest", "1.20", "2.0", "x.y"])
def test_an_unknown_semconv_warns_once_and_uses_the_default(value, monkeypatch, caplog):
    monkeypatch.setenv("ORAGON_OTEL_SEMCONV", value)
    caplog.set_level(logging.WARNING, logger="oragon")
    assert _observability.semconv_names() == _observability._SEMCONV[_observability._SEMCONV_DEFAULT]
    _observability.semconv_names()
    assert sum("ORAGON_OTEL_SEMCONV" in line for line in _warnings(caplog)) == 1
