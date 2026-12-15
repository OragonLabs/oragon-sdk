"""The contract tier: the SDK against recorded runtime behaviour.

Each file under `tests/fixtures/runtimes/<runtime>/<version>/` is one
recorded exchange with one runtime at one version ("unversioned" for a
runtime that does not report one). A stub server replays it: it answers the
runtime's own routes as recorded, so the SDK identifies the runtime and
reads its version and metadata, then serves the chat replies in order and
keeps what the SDK sent. The test runs the call and checks both halves:
what each request carried, and what the caller got back.

A fixture file holds:

- `description`: the quirk, in a sentence;
- `server`: `runtime` (the profile id the SDK must recognise), `version`
  (what it must read; absent when the runtime reports none), `models`
  (default `["tiny-model"]`) and `routes`, the native routes and their JSON
  replies, keyed "GET /api/version", "POST /api/show" and so on;
- `call`: the keyword arguments of `client.chat.generate`;
- `exchanges`: in order, each chat request's `expect` (`has`: dotted paths
  and the values they must hold, list indexes allowed, -1 for the last;
  `lacks`: paths that must be absent; `contains`: paths whose text must
  contain a string) and the `reply` to send (`status` and `body`, or
  `stream`, a list of deltas, with an optional `usage`);
- `result`: what the call must give back: `content`, `reasoning`,
  `finish_reason`, `tool_calls` (names and arguments, or null), `data` (a
  checked JSON document), `streamed` (the text a stream yielded), dotted
  `usage.*` values, or `error`, the class name of the error raised. Every
  exchange must be used, and no more.

Turning a report into a fixture. `python -m oragon doctor --report` writes
what one machine's server did: the runtime, its version, the native routes
it answered and the replies to the probe's test requests. To add a
runtime or a release:

1. make the folder `tests/fixtures/runtimes/<runtime id>/<version>/`;
2. copy the report's native routes into `server.routes`, and its runtime
   and version into `server`;
3. for the quirk the report shows, write the `call` that meets it, one
   `exchanges` entry per request it makes, with the report's reply as
   `reply`, and the request fields that matter as `expect`;
4. write the `result` a caller should get, and run this file.

A fixture that fails on the current SDK is a bug report with its own test:
fix the runtime's profile (or the SDK), and the fixture keeps it fixed.
Replies carry no prompts or answers from real users; write neutral text.
"""

from __future__ import annotations

import json
import sys
import typing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from replay_server import ReplayServer  # noqa: E402

from oragon import Oragon  # noqa: E402
from oragon.runtimes import _profiles, identify  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "runtimes"
_MISSING = object()


def _at(value: typing.Any, path: str) -> typing.Any:
    for part in path.split("."):
        if isinstance(value, list):
            try:
                value = value[int(part)]
            except (ValueError, IndexError):
                return _MISSING
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return _MISSING
    return value


def _fixtures() -> typing.List[Path]:
    return sorted(FIXTURES.glob("*/*/*.json"))


def _id(path: Path) -> str:
    return "/".join(path.relative_to(FIXTURES).with_suffix("").parts)


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    monkeypatch.delenv("ORAGON_SERVER_URL", raising=False)
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


def test_there_are_fixtures_for_every_seeded_runtime():
    runtimes = {p.relative_to(FIXTURES).parts[0] for p in _fixtures()}
    assert {"ollama", "lmstudio", "vllm", "llamacpp", "generic"} <= runtimes


@pytest.mark.parametrize("path", _fixtures(), ids=_id)
def test_fixture(path: Path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    runtime, version = path.relative_to(FIXTURES).parts[:2]
    assert fixture["server"]["runtime"] == runtime, "a fixture lives in its runtime's folder"
    if version != "unversioned":
        assert fixture["server"].get("version") == version, "a fixture lives in its version's folder"

    stub = ReplayServer(fixture)
    try:
        found = identify(stub.root)
        assert found.runtime == runtime
        assert found.version == fixture["server"].get("version")
        _run_and_check(stub, fixture)
    finally:
        stub.close()


def _run_and_check(stub: ReplayServer, fixture: typing.Mapping[str, typing.Any]) -> None:
    expected = fixture.get("result") or {}
    call = dict(fixture.get("call") or {})
    client = Oragon(base_url=stub.root)
    outcome: typing.Any = None
    streamed: typing.List[str] = []
    try:
        outcome = client.chat.generate(**call)
        if call.get("stream"):
            items = list(outcome)
            streamed = [i for i in items if isinstance(i, str)]
            outcome = items[-1]
    except Exception as exc:  # the fixture names the error it expects
        if "error" not in expected:
            raise
        assert type(exc).__name__ == expected["error"], f"{type(exc).__name__}: {exc}"
    else:
        assert "error" not in expected, f"expected {expected['error']}, got {outcome!r}"
    finally:
        client.close()

    exchanges = fixture.get("exchanges") or []
    assert len(stub.requests) == len(exchanges), [r["body"] for r in stub.requests]
    for number, (sent, exchange) in enumerate(zip(stub.requests, exchanges)):
        rule = exchange.get("expect") or {}
        body = sent["body"]
        assert sent["path"].endswith(rule.get("path", "/chat/completions"))
        for key, value in (rule.get("has") or {}).items():
            assert _at(body, key) == value, f"request {number}: {key} is {_at(body, key)!r}, not {value!r}"
        for key in rule.get("lacks") or []:
            assert _at(body, key) is _MISSING, f"request {number} carries {key}"
        for key, text in (rule.get("contains") or {}).items():
            assert text in str(_at(body, key)), f"request {number}: {key} lacks {text!r}"

    if "error" in expected:
        return
    if "data" in expected:
        assert outcome == expected["data"]
        return
    message = outcome.choices[0].message
    if "content" in expected:
        assert message.content == expected["content"]
    if "reasoning" in expected:
        assert message.reasoning == expected["reasoning"]
    if "finish_reason" in expected:
        assert outcome.choices[0].finish_reason == expected["finish_reason"]
    if "tool_calls" in expected:
        if expected["tool_calls"] is None:
            assert not message.tool_calls
        else:
            got = [{"name": c.function.name, "arguments": json.loads(c.function.arguments)} for c in message.tool_calls]
            assert got == expected["tool_calls"]
    if "streamed" in expected:
        assert "".join(streamed) == expected["streamed"]
    for key, value in expected.items():
        if key.startswith("usage."):
            assert (outcome.usage or {}).get(key.split(".", 1)[1]) == value
