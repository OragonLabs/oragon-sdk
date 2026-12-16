"""Cactus's on-device models, in this process, with Oragon's contract.

    pip install "oragon[cactus]"

    from oragon import user
    from oragon.integrations.cactus import CactusChat

    chat = CactusChat()
    reply = chat.generate(messages=[user("Dim the living room lights")], tools=TOOLS)
    invoice = chat.generate(messages=[user(text)], response_schema=Invoice)

`CactusChat.generate` takes the same arguments as `client.chat.generate` and
returns the same objects: a `ChatCompletionResponse` whose tool calls are in
the usual shape, with the model's reasoning in `message.reasoning`, or a
checked JSON document (a Pydantic instance for a Pydantic class), checked
against the schema and asked for once more when it fails, through the same
helpers as every other backend. `act()` runs Python functions as tools.

What Cactus's models do, and what they do not:

- They call tools and fill schemas. They write no free text, so a request
  with neither tools nor a schema raises `FeatureUnsupportedError`, and the
  last turn of a tool loop has no text either: the results are the answer.
- `system=` takes facts ("locale: en-NG; device: phone"), not instructions.
- Each request starts a fresh conversation, except a tool loop's next turn,
  which carries the results of the calls the model just made.
- A checked JSON value that is not stated in the input is refused with
  `ExtractionError` (Cactus's own grounding check); `strict=False` keeps it.

Cactus sends anonymous usage counts to its makers by default. This adapter
turns that off for the whole process (`CACTUS_TELEMETRY=0`) unless it is
built with `telemetry=True`.

This adapter depends only on the Apache-2.0 package `cactus-compute`. Cactus
fetches its runtime and model weights into its own cache on first use.
"""

from __future__ import annotations

import collections
import functools
import json
import os
import threading
import time
import typing

from .. import _decide
from .._act import run_act
from .._logging import logger as _root_logger
from ..local.errors import FeatureUnsupportedError, LocalEngineError, TruncatedError
from ..remote import _json_strategy, _schema, _wire
from ..runtimes import Capabilities
from ..schema.chatresponse import ChatCompletionResponse
from ._common import need

__all__ = ["CactusChat", "TELEMETRY_ENV"]

log = _root_logger.getChild("cactus")

OMIT = typing.cast(typing.Any, ...)
#: The variable Cactus reads to turn its usage counts off ("0").
TELEMETRY_ENV = "CACTUS_TELEMETRY"
_DEFAULT_MAX_NEW_TOKENS = 512
# One Cactus agent holds one tool list; a new list needs a new agent. A few
# are kept so a loop that alternates between two lists does not rebuild.
_MAX_AGENTS = 4


class _Agent:
    """One Cactus agent and the calls it is waiting on results for."""

    def __init__(self, handle: typing.Any):
        self.handle = handle
        self.pending: typing.List[str] = []


def _tool_spec(tool: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """An OpenAI-style tool as Cactus takes it: name, description, parameters."""
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    spec: typing.Dict[str, typing.Any] = {"name": name}
    if isinstance(fn.get("description"), str):
        spec["description"] = fn["description"]
    params = fn.get("parameters")
    spec["parameters"] = params if isinstance(params, dict) else {"type": "object", "properties": {}}
    return spec


def _text_of(content: typing.Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _query(messages: typing.Sequence[typing.Any]) -> str:
    # The newest thing the person asked. A corrective round's follow-up
    # (a turn carrying a directive) is skipped: these models take no
    # instructions, so the question is asked again as it was.
    for message in reversed(list(messages)):
        if isinstance(message, dict):
            if message.get("directive") is not None:
                continue
            role, content = message.get("role"), message.get("content")
        else:
            role, content = getattr(message, "role", None), getattr(message, "content", None)
        if role == "user":
            text = _text_of(content).strip()
            if text:
                return text
    return ""


def _results_after_calls(
    wire: typing.Sequence[typing.Mapping[str, typing.Any]]
) -> typing.Optional[typing.Tuple[typing.List[str], typing.List[typing.Any]]]:
    """(names called, results in call order) when the messages end with the
    results of the last assistant turn's calls; None otherwise."""
    results: typing.Dict[str, typing.Any] = {}
    index = len(wire) - 1
    while index >= 0 and wire[index].get("role") == "tool":
        content = wire[index].get("content")
        try:
            value = json.loads(content) if isinstance(content, str) else content
        except ValueError:
            value = content
        results[str(wire[index].get("tool_call_id") or "")] = value
        index -= 1
    if not results or index < 0 or wire[index].get("role") != "assistant":
        return None
    calls = wire[index].get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return None
    names, ordered = [], []
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        call_id = call.get("id") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or call_id not in results:
            return None
        names.append(str(fn.get("name")))
        ordered.append(results[call_id])
    return names, ordered


class CactusChat:
    """Cactus's models through `generate`, in this process.

    `system` holds facts for the model; `weights` a fine-tuned model file;
    `generation` the model generation where Cactus offers more than one.
    `telemetry=True` leaves Cactus's usage counts on; by default they are
    turned off for this process. `strict=False` keeps checked JSON values the
    input does not state.
    """

    def __init__(
        self,
        *,
        system: typing.Optional[str] = None,
        weights: typing.Optional[str] = None,
        generation: typing.Optional[int] = None,
        telemetry: bool = False,
        strict: bool = True,
    ):
        if not telemetry:
            # Before Cactus is imported, and for the process: Cactus reads it
            # on every call.
            os.environ[TELEMETRY_ENV] = "0"
        self._cactus = need("cactus", "cactus", "Cactus")
        self._system = system
        self._weights = os.fspath(weights) if weights is not None else None
        self._generation = generation
        self._strict = strict
        self._agents: "collections.OrderedDict[str, _Agent]" = collections.OrderedDict()
        # Cactus runs one native conversation at a time; requests take turns.
        self._lock = threading.RLock()
        self.model = os.path.basename(self._weights) if self._weights else "cactus"

    # -- what it is --------------------------------------------------------

    @property
    def capabilities(self) -> Capabilities:
        """What this backend can do, in the shape every backend reports."""
        return Capabilities(
            runtime="cactus", model=self.model, tools=True, tool_choice=False, json_schema=True,
            json_object=False, reasoning=True, transcription=None, embeddings=None,
        )

    # -- the public call ---------------------------------------------------

    def generate(
        self,
        *,
        model: typing.Optional[str] = None,
        messages: typing.Sequence[typing.Any],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        response_schema: typing.Any = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Any = OMIT,
        stream: bool = False,
        tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]] = OMIT,
        tool_choice: typing.Optional[str] = OMIT,
        overflow: str = "error",
        directive: typing.Optional[typing.Dict[str, typing.Any]] = None,
        session: typing.Optional[str] = None,
    ) -> typing.Any:
        """Generate with Cactus. Same arguments and results as
        `client.chat.generate`; `model`, `overflow` and `session` are
        accepted for that reason and change nothing. With `stream=True` the
        whole result is the stream's one item, as these models write no text
        to stream."""
        if stream:
            return iter([self.generate(
                model=model, messages=messages, response_format=response_format, response_schema=response_schema,
                context=context, settings=settings, tools=tools, tool_choice=tool_choice, directive=directive,
            )])
        model_class = None
        if response_schema is not OMIT and response_schema is not None:
            if response_format is not OMIT and response_format is not None:
                raise LocalEngineError(body="pass response_format or response_schema, not both")
            if _schema.is_model_class(response_schema):
                model_class = response_schema
            response_format = {"type": "json_schema", "schema": _schema.schema_of(response_schema)}
        if response_format is not OMIT and response_format is not None:
            if _decide.parse_choice_format(response_format) is not None:
                raise FeatureUnsupportedError(body="Cactus's models do not answer with a label; "
                                              "declare a tool or a schema with an enum field instead")
            schema = _decide.parse_json_format(response_format)
            if not schema:
                raise FeatureUnsupportedError(body="Cactus's models need a JSON schema to write JSON; "
                                              "pass response_schema")
            result = _decide.run_json(
                functools.partial(self.generate, tools=OMIT), model=model, messages=messages,
                schema=schema, settings=settings, context=context,
            )
            if model_class is not None and not isinstance(result, ChatCompletionResponse):
                return _schema.build(model_class, result)
            return result
        return self._turn(messages, context, settings, tools, tool_choice, directive)

    def act(
        self,
        *,
        messages: typing.Union[str, typing.Sequence[typing.Any]],
        tools: typing.Sequence[typing.Any],
        settings: typing.Any = OMIT,
        context: typing.Optional[str] = OMIT,
        max_rounds: int = 8,
        on_tool: typing.Any = None,
        on_round: typing.Any = None,
    ) -> typing.Any:
        """Run Python functions (and MCP servers' tools) as the model calls
        them, until it stops calling, as `client.chat.act` does."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        generate = functools.partial(self.generate, settings=settings, context=context)
        return run_act(generate, messages=messages, tools=tools, max_rounds=max_rounds,
                       on_tool=on_tool, on_round=on_round)

    def close(self) -> None:
        """Release every Cactus agent this client holds."""
        with self._lock:
            agents, self._agents = list(self._agents.values()), collections.OrderedDict()
        for agent in agents:
            _close(agent.handle)

    def __enter__(self) -> "CactusChat":
        return self

    def __exit__(self, *exc: typing.Any) -> None:
        self.close()

    # -- one turn ----------------------------------------------------------

    def _turn(
        self,
        messages: typing.Sequence[typing.Any],
        context: typing.Any,
        settings: typing.Any,
        tools: typing.Any,
        tool_choice: typing.Any,
        directive: typing.Any,
    ) -> ChatCompletionResponse:
        wire = _wire.to_openai_messages(messages)
        schema = directive.get("schema") if isinstance(directive, dict) and directive.get("kind") == "json" else None
        if isinstance(schema, dict) and schema:
            specs = [_tool_spec(_json_strategy.channel_tool(schema))]
        elif tool_choice == "none":
            # The end of a tool loop: these models have no words to add, and
            # the results gathered are the answer.
            return self._response({}, None, [], "stop", 0.0)
        else:
            specs = [s for s in (_tool_spec(t) for t in (tools if tools is not OMIT and tools else [])) if s]
        if not specs:
            raise FeatureUnsupportedError(
                body="Cactus's models call tools and fill schemas; they write no free text. "
                "Pass tools or a response_schema, or use another backend for chat"
            )
        budget = _max_new_tokens(settings)
        started = time.monotonic()
        with self._lock:
            agent = self._agent(specs)
            follow_up = _results_after_calls(wire) if schema is None else None
            if follow_up is not None and follow_up[0] == agent.pending:
                text = json.dumps(follow_up[1], default=str)
            else:
                _reset(agent.handle)
                text = _query(messages)
                if context is not OMIT and context:
                    text = f"{context}\n\n{text}"
            envelope = agent.handle.complete(text, budget)
            if not isinstance(envelope, dict):
                raise LocalEngineError(body="Cactus answered with something that is not a result")
            calls = _calls(envelope, {s["name"] for s in specs}, schema is not None)
            agent.pending = [c["function"]["name"] for c in calls] if schema is None else []
        elapsed = (time.monotonic() - started) * 1000.0
        finish = "length" if envelope.get("error_code") == "truncated" else "stop"
        if envelope.get("success") is False and finish != "length":
            reason = envelope.get("error") if isinstance(envelope.get("error"), str) else "no reason given"
            raise LocalEngineError(body=f"Cactus could not answer: {reason}")
        reasoning = envelope.get("reasoning") if isinstance(envelope.get("reasoning"), str) else None
        if schema is not None:
            return self._document(envelope, schema, calls, reasoning, finish, elapsed)
        return self._response(envelope, reasoning, calls, finish, elapsed)

    def _document(
        self, envelope: typing.Mapping[str, typing.Any], schema: typing.Mapping[str, typing.Any],
        calls: typing.List[typing.Dict[str, typing.Any]], reasoning: typing.Optional[str], finish: str,
        elapsed: float,
    ) -> ChatCompletionResponse:
        # The document travelled as the arguments of the one declared tool,
        # as on any server's tool channel; the caller's check reads it as text.
        if finish == "length":
            raise TruncatedError(body="the JSON answer reached max_tokens before it was complete; raise max_tokens")
        text = calls[0]["function"]["arguments"] if calls else ""
        if text and schema.get("type") != "object":
            text = _json_strategy.unwrap(text)
        if text and self._strict:
            ungrounded = _ungrounded(envelope)
            if ungrounded:
                raise _decide.ExtractionError(
                    tuple(f"{path}: not stated in the input" for path in ungrounded), text)
        return self._response(envelope, reasoning, [], "stop", elapsed, content=text)

    def _response(
        self, envelope: typing.Mapping[str, typing.Any], reasoning: typing.Optional[str],
        calls: typing.List[typing.Dict[str, typing.Any]], finish: str, elapsed: float,
        content: typing.Optional[str] = None,
    ) -> ChatCompletionResponse:
        return _wire.to_response(
            {"model": self.model}, model=self.model, content=content, reasoning=reasoning,
            tool_calls=calls, finish_reason=finish, elapsed_ms=elapsed,
        )

    def _agent(self, specs: typing.List[typing.Dict[str, typing.Any]]) -> _Agent:
        key = json.dumps(specs, sort_keys=True)
        agent = self._agents.get(key)
        if agent is not None:
            self._agents.move_to_end(key)
            return agent
        options: typing.Dict[str, typing.Any] = {"tools": specs}
        if self._system:
            options["system"] = self._system
        if self._weights:
            options["weights"] = self._weights
        if self._generation is not None:
            options["generation"] = self._generation
        agent = _Agent(self._cactus.Cactus(**options))
        self._agents[key] = agent
        while len(self._agents) > _MAX_AGENTS:
            _, old = self._agents.popitem(last=False)
            _close(old.handle)
        return agent


def _max_new_tokens(settings: typing.Any) -> int:
    if settings is OMIT or settings is None:
        return _DEFAULT_MAX_NEW_TOKENS
    values = settings.dict() if hasattr(settings, "dict") else dict(settings)
    budget = values.get("max_tokens")
    return budget if isinstance(budget, int) and budget > 0 else _DEFAULT_MAX_NEW_TOKENS


def _calls(
    envelope: typing.Mapping[str, typing.Any], declared: typing.Set[str], document: bool
) -> typing.List[typing.Dict[str, typing.Any]]:
    """The calls in a Cactus result, in the SDK's shape, declared tools only.

    For a document, a call Cactus withheld (low confidence, a value missing)
    still carries the arguments to check."""
    raw = envelope.get("function_calls")
    if document and not raw:
        raw = envelope.get("suppressed_calls")
    out = [
        {"function": {"name": item["name"], "arguments": item.get("arguments") or {}}}
        for item in (raw if isinstance(raw, list) else [])
        if isinstance(item, dict) and item.get("name") in declared
    ]
    _, calls, _ = _wire.normalize_tool_calls(None, out, None)
    return calls


def _ungrounded(envelope: typing.Mapping[str, typing.Any]) -> typing.List[str]:
    validation = envelope.get("validation")
    flagged = validation.get("ungrounded") if isinstance(validation, dict) else None
    return [str(item) for item in flagged] if isinstance(flagged, list) else []


def _reset(handle: typing.Any) -> None:
    reset = getattr(handle, "reset", None)
    if callable(reset):
        reset()


def _close(handle: typing.Any) -> None:
    try:
        close = getattr(handle, "close", None)
        if callable(close):
            close()
    except Exception as exc:  # releasing an agent never fails the caller
        log.debug("could not close a Cactus agent: %s", exc)
