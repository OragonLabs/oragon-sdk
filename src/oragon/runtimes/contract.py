"""Contract tests for a model server, for anyone adding or fixing a runtime profile.

    from oragon.runtimes import contract

    result = contract.run("http://127.0.0.1:8000/v1", model="my-model")
    for check in result.checks:
        print(check.name, check.status, check.detail)
    print(result.disagreements)   # where the profile and the server differ

Each check sends at most one small request (a few tokens) and reports PASS,
FAIL or SKIP with a line saying what it saw:

- ``models``: the server lists at least one model at ``/models``.
- ``chat``: a plain chat request answers with a message.
- ``streaming``: the same request with ``stream: true`` sends text in
  server-sent events, and says whether usage arrives at the end.
- ``json_schema``: a ``response_format`` with a JSON schema is accepted, and
  the answer is a JSON object.
- ``tools``: a request with one tool is accepted, and says whether the model
  called it.
- ``reasoning``: where the model's reasoning arrived (one of the profile's
  ``reasoning_fields``, or ``<think>`` tags in the text); SKIP when the
  model sent none.
- ``context_size``: whether the SDK can learn the context size the server
  reads for this model, or only assume one.
- ``unknown_model``: a request for a model the server does not have fails
  with a typed "model not found" error, not an answer and not a crash.

Adding a runtime profile
------------------------

A profile is a JSON file in ``oragon/runtimes/profiles/`` (or, while trying
it out, in the folder named by ``$ORAGON_RUNTIME_PROFILES``). To check one:

1. Start the runtime with a small model.
2. Run ``python -m oragon doctor --base-url URL --report report.json --deep``,
   or call ``contract.run(URL)`` as above.
3. Every check should PASS or SKIP. A FAIL names what to fix: a feature the
   profile claims that the server refused (set it to ``false``), a reasoning
   field the profile does not list, a context size that needs a native route
   (``context_source``), an error message the SDK does not yet recognise.
4. ``result.disagreements`` lists each feature the profile sets that the
   server did not bear out. Empty is the goal.
5. Attach the report file to the pull request or issue. It holds the
   runtime, its version, the profile, what probing found and these checks;
   never a key, a prompt of yours or an answer.

Nothing is sent anywhere but the server under test.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import typing

import httpx

from .._logging import logger as _root_logger
from ..local.errors import LocalEngineError, ModelNotFoundError
from ._discover import Server, _headers, identify
from ._probe import probe

log = _root_logger.getChild("runtimes")

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

#: A model name no server holds, for the unknown-model check.
_NO_SUCH_MODEL = "oragon-contract-check-no-such-model"
_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_ECHO_TOOL = {
    "type": "function",
    "function": {
        "name": "echo",
        "description": "Repeat a word back.",
        "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
    },
}
_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


@dataclasses.dataclass(frozen=True)
class ContractCheck:
    """One check: its name, PASS, FAIL or SKIP, and what was seen."""

    name: str
    status: str
    detail: str = ""
    #: The profile feature this check observed, if any ("json_schema", ...).
    feature: typing.Optional[str] = None
    #: What the server showed for that feature: True, False, or None if unclear.
    observed: typing.Optional[bool] = None
    #: How long the check took, in milliseconds.
    elapsed_ms: float = 0.0

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ContractResult:
    """Every check against one server and model."""

    base_url: str
    runtime: typing.Optional[str]
    version: typing.Optional[str]
    model: typing.Optional[str]
    checks: typing.Tuple[ContractCheck, ...] = ()
    #: Features the profile sets that the server did not bear out:
    #: ``{"feature": ..., "profile": ..., "observed": ...}``.
    disagreements: typing.Tuple[typing.Mapping[str, typing.Any], ...] = ()

    @property
    def passed(self) -> bool:
        """True when no check failed."""
        return all(check.status != FAIL for check in self.checks)

    def check(self, name: str) -> typing.Optional[ContractCheck]:
        """The check called `name`, or None."""
        return next((c for c in self.checks if c.name == name), None)

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return {
            "base_url": self.base_url,
            "runtime": self.runtime,
            "version": self.version,
            "model": self.model,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "disagreements": [dict(d) for d in self.disagreements],
        }


class _Session:
    """The server, one HTTP client and the key, for one run."""

    def __init__(self, server: Server, model: typing.Optional[str], api_key: typing.Optional[str], timeout: float):
        self.server = server
        self.model = model
        self.api_key = api_key
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=5.0), follow_redirects=True)
        self.url = server.base_url.rstrip("/") + "/chat/completions"

    def post(self, payload: typing.Dict[str, typing.Any]) -> httpx.Response:
        return self.client.post(self.url, json=payload, headers=_headers(self.api_key))

    def chat(self, **extra: typing.Any) -> typing.Dict[str, typing.Any]:
        return {"model": self.model, "messages": [{"role": "user", "content": "Reply with the word OK."}],
                "max_tokens": 16, **extra}


def _body(reply: httpx.Response) -> typing.Any:
    try:
        return reply.json()
    except ValueError:
        return None


def _message(body: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
        return None
    first = body["choices"][0]
    message = first.get("message") if isinstance(first, dict) else None
    return message if isinstance(message, dict) else None


def _refused(reply: httpx.Response) -> str:
    from ..remote._transport import _message as text_of

    return f"HTTP {reply.status_code}: {text_of(reply)[:200]}"


def _check_models(server: Server) -> ContractCheck:
    if server.models:
        shown = ", ".join(server.models[:5])
        return ContractCheck("models", PASS, f"{len(server.models)} listed: {shown}")
    return ContractCheck("models", FAIL, "lists no model at /models; load or pull one, then run again")


def _check_chat(s: _Session, seen: typing.Dict[str, typing.Any]) -> ContractCheck:
    reply = s.post(s.chat())
    if reply.status_code >= 400:
        return ContractCheck("chat", FAIL, f"refused a plain chat request ({_refused(reply)})")
    message = _message(_body(reply))
    if message is None:
        return ContractCheck("chat", FAIL, "answered without choices[0].message")
    seen["message"] = message
    content = message.get("content")
    if not isinstance(content, str) and not message.get("tool_calls"):
        if any(isinstance(message.get(f), str) and message.get(f) for f in s.server.profile.reasoning_fields):
            return ContractCheck("chat", PASS, "answered with reasoning only (the 16-token budget ran out)")
        return ContractCheck("chat", FAIL, "message.content is not text")
    return ContractCheck("chat", PASS, f"answered {len(content or '')} characters")


def _check_streaming(s: _Session) -> ContractCheck:
    payload = s.chat(stream=True, stream_options={"include_usage": True})
    pieces, usage, done, events = 0, False, False, 0
    try:
        with s.client.stream("POST", s.url, json=payload, headers=_headers(s.api_key)) as reply:
            if reply.status_code >= 400:
                reply.read()
                if reply.status_code in (400, 422):
                    # Some servers refuse stream_options: try once without.
                    return _check_streaming_plain(s)
                return ContractCheck("streaming", FAIL, f"refused a streaming request ({_refused(reply)})")
            for line in reply.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                events += 1
                if isinstance(event, dict) and isinstance(event.get("usage"), dict):
                    usage = True
                choices = event.get("choices") if isinstance(event, dict) else None
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta")
                    if isinstance(delta, dict) and any(isinstance(v, str) and v for v in delta.values()):
                        pieces += 1
    except httpx.HTTPError as exc:
        return ContractCheck("streaming", FAIL, f"the stream broke: {exc}")
    if not pieces:
        return ContractCheck("streaming", FAIL, f"{events} events, none with text in choices[0].delta",
                             feature="stream_usage", observed=usage)
    end = "ended with [DONE]" if done else "ended without [DONE]"
    return ContractCheck("streaming", PASS, f"{pieces} text events, {end}; usage at the end: {'yes' if usage else 'no'}",
                         feature="stream_usage", observed=usage)


def _check_streaming_plain(s: _Session) -> ContractCheck:
    reply = s.post(s.chat(stream=True))
    if reply.status_code >= 400:
        return ContractCheck("streaming", FAIL, f"refused a streaming request ({_refused(reply)})")
    text = reply.text
    pieces = text.count("data:")
    if not pieces:
        return ContractCheck("streaming", FAIL, "answered without server-sent events")
    return ContractCheck("streaming", PASS, f"{pieces} events; refused stream_options, so no usage at the end",
                         feature="stream_usage", observed=False)


def _check_json_schema(s: _Session) -> ContractCheck:
    fmt = {"type": "json_schema", "json_schema": {"name": "check", "schema": _SCHEMA}}
    payload = s.chat(response_format=fmt, max_tokens=32)
    payload["messages"] = [{"role": "user", "content": 'Answer with the JSON object {"ok": true}.'}]
    reply = s.post(payload)
    if reply.status_code >= 400:
        return ContractCheck("json_schema", FAIL, f"refused a JSON schema ({_refused(reply)})",
                             feature="json_schema", observed=False if reply.status_code in (400, 422, 501) else None)
    message = _message(_body(reply)) or {}
    content = message.get("content")
    try:
        data = json.loads(content) if isinstance(content, str) else None
    except ValueError:
        data = None
    if isinstance(data, dict):
        return ContractCheck("json_schema", PASS, "accepted; the answer is a JSON object", feature="json_schema", observed=True)
    return ContractCheck("json_schema", FAIL, "accepted the schema but answered something that is not a JSON object "
                         "(the SDK checks and asks again, so mark the feature null or false)",
                         feature="json_schema", observed=False)


def _check_tools(s: _Session) -> ContractCheck:
    payload = s.chat(tools=[_ECHO_TOOL], max_tokens=64)
    payload["messages"] = [{"role": "user", "content": "Call the echo tool with the word hello."}]
    reply = s.post(payload)
    if reply.status_code >= 400:
        return ContractCheck("tools", FAIL, f"refused a request with tools ({_refused(reply)})", observed=False)
    message = _message(_body(reply)) or {}
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        first = calls[0] if isinstance(calls[0], dict) else {}
        fn = first.get("function") if isinstance(first.get("function"), dict) else {}
        args = fn.get("arguments")
        shape = "a JSON string" if isinstance(args, str) else "an object" if isinstance(args, dict) else "missing"
        return ContractCheck("tools", PASS, f"called {fn.get('name')!r}; arguments arrive as {shape}", observed=True)
    content = message.get("content")
    if isinstance(content, str) and "<tool_call>" in content:
        return ContractCheck("tools", PASS, "accepted; the call arrived as <tool_call> text, which the SDK recovers",
                             observed=True)
    return ContractCheck("tools", PASS, "accepted; the model answered without calling the tool", observed=True)


def _check_reasoning(s: _Session, seen: typing.Dict[str, typing.Any]) -> ContractCheck:
    message = seen.get("message")
    if not isinstance(message, dict):
        return ContractCheck("reasoning", SKIP, "no answer from the chat check to look at")
    for field in s.server.profile.reasoning_fields:
        if isinstance(message.get(field), str) and message[field]:
            return ContractCheck("reasoning", PASS, f"reasoning arrives in message.{field}")
    for field, value in message.items():
        if field not in ("content", "role", "tool_calls") and isinstance(value, str) and value and "reason" in field:
            return ContractCheck("reasoning", FAIL, f"reasoning arrives in message.{field}, which the profile's "
                                 "reasoning_fields do not list; add it")
    content = message.get("content")
    if isinstance(content, str) and _THINK.search(content):
        return ContractCheck("reasoning", PASS, "reasoning arrives as <think> tags in the text; the SDK separates it")
    return ContractCheck("reasoning", SKIP, "the model sent no reasoning (not a reasoning model, or thinking is off)")


def _check_context(s: _Session) -> ContractCheck:
    caps = probe(s.server, s.model, api_key=s.api_key, refresh=True)
    if caps.context_source == "server" and caps.context_length:
        return ContractCheck("context_size", PASS, f"{caps.context_length:,} tokens, as the server reports")
    if caps.context_length:
        return ContractCheck("context_size", SKIP, f"only an assumed {caps.context_length:,} tokens; input past the "
                             "real size may be cut without warning")
    return ContractCheck("context_size", FAIL, "the SDK cannot learn the context size; if the runtime reports it on "
                         "a native route, add a lookup for it (see context_source)")


def _check_unknown_model(s: _Session) -> ContractCheck:
    from ..remote._transport import error_for_reply

    payload = s.chat(model=_NO_SUCH_MODEL)
    reply = s.post(payload)
    if reply.status_code < 400:
        return ContractCheck("unknown_model", FAIL, "answered a request for a model it does not have "
                             "(it may serve one model whatever the name; say so in the profile's notes)")
    error = error_for_reply(reply, s.server, _NO_SUCH_MODEL)
    if isinstance(error, ModelNotFoundError):
        return ContractCheck("unknown_model", PASS, f"HTTP {reply.status_code}, read as {type(error).__name__}")
    return ContractCheck("unknown_model", FAIL, f"HTTP {reply.status_code} was read as {type(error).__name__}, not "
                         f"ModelNotFoundError; the message was: {_refused(reply)}")


def _timed(fn: typing.Callable[..., ContractCheck], name: str, *args: typing.Any) -> ContractCheck:
    started = time.monotonic()
    try:
        check = fn(*args)
    except (httpx.HTTPError, LocalEngineError, OSError, ValueError) as exc:
        check = ContractCheck(name, FAIL, f"the check could not finish: {exc}")
    return dataclasses.replace(check, elapsed_ms=round((time.monotonic() - started) * 1000.0, 1))


def disagreements(server: Server, checks: typing.Sequence[ContractCheck]) -> typing.List[typing.Dict[str, typing.Any]]:
    """Each profile feature the checks saw the server contradict."""
    out = []
    for check in checks:
        if check.feature is None or check.observed is None:
            continue
        claimed = server.profile.supports(check.feature)
        if claimed is not None and claimed != check.observed:
            out.append({"feature": check.feature, "profile": claimed, "observed": check.observed, "check": check.name})
    return out


def run(
    base_url: str,
    model: typing.Optional[str] = None,
    api_key: typing.Optional[str] = None,
    *,
    timeout: float = 60.0,
) -> ContractResult:
    """Run every check against the server at `base_url`.

    `model` defaults to the first one the server lists. Raises
    `ServerNotRunningError` when nothing at `base_url` speaks the OpenAI API;
    every other failure is a FAIL in the result.
    """
    server = identify(base_url, api_key)
    name = model or (server.models[0] if server.models else None)
    checks: typing.List[ContractCheck] = [_timed(_check_models, "models", server)]
    if name is None:
        skipped = ("chat", "streaming", "json_schema", "tools", "reasoning", "context_size", "unknown_model")
        checks.extend(ContractCheck(n, SKIP, "no model to test with") for n in skipped)
        return ContractResult(server.base_url, server.runtime, server.version, None, tuple(checks))
    session = _Session(server, name, api_key, timeout)
    seen: typing.Dict[str, typing.Any] = {}
    try:
        checks.append(_timed(_check_chat, "chat", session, seen))
        checks.append(_timed(_check_streaming, "streaming", session))
        checks.append(_timed(_check_json_schema, "json_schema", session))
        checks.append(_timed(_check_tools, "tools", session))
        checks.append(_timed(_check_reasoning, "reasoning", session, seen))
        checks.append(_timed(_check_context, "context_size", session))
        checks.append(_timed(_check_unknown_model, "unknown_model", session))
    finally:
        session.client.close()
    return ContractResult(
        server.base_url, server.runtime, server.version, name, tuple(checks),
        tuple(disagreements(server, checks)),
    )


__all__ = ["FAIL", "PASS", "SKIP", "ContractCheck", "ContractResult", "disagreements", "run"]
