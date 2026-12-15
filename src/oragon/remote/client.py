"""Chat on any server that speaks the OpenAI API, with Oragon's contract.

`RemoteChatClient.generate` takes the same arguments as the engine's chat
client and returns the same objects: a `ChatCompletionResponse`, a
`Decision` for a label, checked JSON (or a Pydantic instance), or a stream of
text whose last item is the response. What differs is how much the server
can guarantee, and the SDK says so in `capabilities` rather than hiding it:
on Oragon's engine a schema is enforced while the model writes; elsewhere
the output is checked afterwards and asked for again once.
"""

from __future__ import annotations

import concurrent.futures
import functools
import json
import time
import typing
import uuid

from .. import _decide, _observability
from .._act import run_act
from .._logging import logger as _root_logger
from .._messages import warn
from ..local.errors import (
    ContextOverflowError,
    FeatureUnsupportedError,
    LocalEngineError,
    ModelNotFoundError,
    TruncatedError,
)
from ..local.tools import StreamThinkFilter, StreamToolParser
from ..runtimes import Capabilities, probe
from ..schema.chatresponse import ChatCompletionResponse
from ..types.settings import Settings
from . import _anthropic, _json_strategy, _schema, _wire
from ._transport import Transport

log = _root_logger.getChild("remote")

OMIT = typing.cast(typing.Any, ...)
# When the caller names no budget: enough for an answer, small enough that a
# runaway model does not hold the server for minutes.
_DEFAULT_RESERVE = 512


def _settings_payload(settings: typing.Any) -> typing.Dict[str, typing.Any]:
    if settings is OMIT or settings is None:
        return {}
    values = settings.dict() if hasattr(settings, "dict") else dict(settings)
    return {k: v for k, v in values.items() if v is not None}


class RemoteChatClient:
    """`client.chat` for a client built with `base_url=`."""

    def __init__(self, transport: Transport, model: typing.Optional[str] = None):
        self._transport = transport
        self._default_model = model
        self._caps: typing.Dict[typing.Tuple[str, typing.Optional[str]], Capabilities] = {}
        # The JSON mode that worked last, so a server that refused a schema is
        # not asked again on every call.
        self._json_mode: typing.Optional[str] = None
        self._warned: typing.Set[str] = set()

    # -- what the server is ------------------------------------------------

    @property
    def server(self) -> typing.Any:
        return self._transport.server

    def capabilities(self, model: typing.Optional[str] = None, *, deep: bool = False) -> Capabilities:
        """What the server can do with `model` (the client's model by default)."""
        name = self._model(model)
        server = self._transport.server
        # Per server as well as per model: a client with fallback servers
        # may be on another one by the next call.
        key = (server.base_url, name)
        if key not in self._caps or deep:
            self._caps[key] = probe(server, name, api_key=self._transport._api_key, deep=deep)
        return self._caps[key]

    def _model(self, model: typing.Optional[str]) -> str:
        name = model or self._default_model
        if name:
            return str(name)
        server = self._transport.server
        if not server.models:
            raise ModelNotFoundError(
                body=f"{server.name} at {server.base_url} lists no model. Load or pull one, "
                "or pass model= to the client"
            )
        return server.models[0]

    def _warn_once(self, key: str, code: str, message: str, *args: typing.Any) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warn(log, code, message, *args)

    # -- the public call ---------------------------------------------------

    def generate(
        self,
        *,
        model: typing.Optional[str] = None,
        messages: typing.Sequence[typing.Any],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        response_schema: typing.Any = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Optional[Settings] = OMIT,
        stream: bool = False,
        tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]] = OMIT,
        tool_choice: typing.Optional[str] = OMIT,
        overflow: str = "error",
        directive: typing.Optional[typing.Dict[str, typing.Any]] = None,
        session: typing.Optional[str] = None,
    ) -> typing.Any:
        """Generate on the server. Same arguments and results as the engine's
        `client.chat.generate`; see its documentation. `session` is accepted
        and ignored: it is a speed hint other servers have no use for.

        `response_schema` may be a JSON Schema dict or a Pydantic model class;
        with a class, the result is an instance of it.
        """
        if overflow not in ("error", "slide"):
            raise LocalEngineError(body=f"overflow={overflow!r} is not a policy; use 'error' or 'slide'")
        model_class = None
        if response_schema is not OMIT and response_schema is not None:
            if response_format is not OMIT and response_format is not None:
                raise LocalEngineError(body="pass response_format or response_schema, not both")
            if _schema.is_model_class(response_schema):
                model_class = response_schema
            response_format = {"type": "json_schema", "schema": _schema.schema_of(response_schema)}

        stream_schema: typing.Optional[typing.Dict[str, typing.Any]] = None
        passthrough_format: typing.Optional[typing.Dict[str, typing.Any]] = None
        if response_format is not OMIT and response_format is not None:
            choice_format = _decide.parse_choice_format(response_format)
            json_schema = _decide.parse_json_format(response_format)
            if choice_format is not None:
                if stream:
                    raise LocalEngineError(
                        body="stream=True with the 'choice' response_format is not supported; "
                        "the verdict is parsed from the whole reply"
                    )
                if tools is not OMIT and tools:
                    raise LocalEngineError(
                        body="the 'choice' response_format with tools is not supported; "
                        "run the tool rounds first, then the decision call"
                    )
                labels, want_reason, descriptions = choice_format
                return _decide.run(
                    functools.partial(self.generate, overflow=overflow),
                    model=model, messages=messages, choices=labels, reason=want_reason,
                    descriptions=descriptions, settings=settings, context=context,
                )
            if json_schema is not None and stream:
                stream_schema = json_schema
                directive = {"kind": "json", **({"schema": json_schema} if json_schema else {})}
            elif json_schema is not None:
                result = _decide.run_json(
                    functools.partial(self.generate, overflow=overflow, tools=tools, tool_choice=tool_choice),
                    model=model, messages=messages, schema=json_schema, settings=settings, context=context,
                )
                if model_class is not None and not isinstance(result, ChatCompletionResponse):
                    return _schema.build(model_class, result)
                return result
            else:
                # A format the SDK does not interpret (a regex, a grammar):
                # passed to the server as it is, for servers that know it.
                passthrough_format = response_format

        name = self._model(model)
        active_tools = list(tools) if tools is not OMIT and tools else None
        choice = tool_choice if tool_choice is not OMIT and tool_choice else "auto"
        if choice == "none":
            active_tools = None
        caps = self.capabilities(name)
        if active_tools and caps.tools is False:
            raise FeatureUnsupportedError(
                body=f"{self.server.name} reports that {name} cannot call tools; "
                "use a model that can, or leave tools out"
            )

        wire = _wire.to_openai_messages(messages, context=context, directive=directive)
        payload = self._payload(name, wire, settings, directive, caps, tool_channel=not stream and not active_tools)
        if passthrough_format is not None:
            payload["response_format"] = passthrough_format
        forced: typing.Optional[str] = None
        if active_tools:
            payload["tools"] = active_tools
            if choice not in ("auto", "none"):
                if caps.tool_choice is False:
                    # The server ignores a forced choice: ask in words and
                    # check the reply instead (below).
                    forced = choice
                else:
                    payload["tool_choice"] = (
                        choice if choice == "required" else {"type": "function", "function": {"name": choice}}
                    )
        estimate = self._guard_length(payload, caps, overflow, active_tools)

        if stream:
            return self._stream(payload, name, active_tools, stream_schema, estimate, model_class)

        started = time.monotonic()
        try:
            body = self._send(payload, name, directive)
            response, raw_text = self._read(body, name, active_tools, started)
            calls = response.choices[0].message.tool_calls if response.choices else None
            if active_tools and not calls and raw_text and "<tool_call>" in raw_text:
                # A call written past parsing: one round names the fault.
                response = self._retry_round(payload, raw_text, {"kind": "tool_retry"}, name, active_tools, started, directive) or response
            if forced is not None and not (response.choices[0].message.tool_calls if response.choices else None):
                again = self._retry_round(
                    payload, raw_text, {"kind": "tool_required", **({"name": forced} if forced != "required" else {})},
                    name, active_tools, started, directive,
                )
                if again is not None:
                    response = again
        except LocalEngineError as failure:
            self._record(name, started, "error", None, failure.error_code)
            raise
        self._after(response, estimate, caps, directive)
        self._record(name, started, response.choices[0].finish_reason if response.choices else "stop", response, None)
        return response

    # -- request building --------------------------------------------------

    def _payload(
        self,
        model: str,
        wire: typing.List[typing.Dict[str, typing.Any]],
        settings: typing.Any,
        directive: typing.Optional[typing.Dict[str, typing.Any]],
        caps: Capabilities,
        tool_channel: bool = False,
    ) -> typing.Dict[str, typing.Any]:
        prof = self.server.profile
        values = _settings_payload(settings)
        payload: typing.Dict[str, typing.Any] = {"model": model, "messages": wire}
        for key in ("temperature", "top_p", "seed"):
            if key in values:
                payload[key] = values[key]
        if values.get("stop"):
            payload["stop"] = list(values["stop"])
        if "top_k" in values and self.server.local:
            payload["top_k"] = values["top_k"]
        if "max_tokens" in values:
            spelling = "max_completion_tokens" if prof.supports("max_completion_tokens") else "max_tokens"
            payload[spelling] = values["max_tokens"]
        structured = directive is not None
        # Reasoning stays off for structured rounds (a label or a document),
        # as on the engine: two mechanisms on one short budget leave no room
        # for the answer. Free chat follows the caller's `thinking`.
        if (structured or values.get("thinking") is False) and prof.disable_thinking:
            payload.update(prof.disable_thinking)
        if isinstance(directive, dict) and directive.get("kind") == "json":
            # The best way this server takes a document; see _json_strategy.
            schema = directive.get("schema")
            mode = _json_strategy.choose(schema, caps, self._json_mode, tool_channel)
            _json_strategy.apply(payload, mode, schema, caps)
        return payload

    def _guard_length(
        self,
        payload: typing.Dict[str, typing.Any],
        caps: Capabilities,
        overflow: str,
        tools: typing.Any,
    ) -> int:
        """Never let a server cut the input silently.

        With the server's real context size: input that cannot fit raises
        `ContextOverflowError` (or slides, with overflow="slide"). With only an
        assumed size, a warning says the server may cut it.
        """
        estimate = _wire.estimate_tokens(payload["messages"], tools)
        size = caps.context_length
        if not size:
            return estimate
        reserve = payload.get("max_tokens") or payload.get("max_completion_tokens") or _DEFAULT_RESERVE
        if estimate + reserve <= size:
            return estimate
        if caps.context_source != "server":
            self._warn_once(
                f"assumed:{caps.model}", "input_may_be_cut",
                "about %d tokens are being sent and %s may read only %d (its default when it "
                "does not say). If answers ignore the start of the input, raise the server's "
                "context size", estimate, self.server.name, size,
            )
            return estimate
        if overflow == "slide":
            messages = payload["messages"]
            while estimate + reserve > size:
                droppable = [i for i, m in enumerate(messages[:-1]) if m.get("role") != "system"]
                if not droppable:
                    break
                del messages[droppable[0]]
                estimate = _wire.estimate_tokens(messages, tools)
            if estimate + reserve <= size:
                return estimate
        raise ContextOverflowError(
            body=f"about {estimate} tokens of input plus {reserve} for the answer do not fit the "
            f"{size}-token context {self.server.name} serves {caps.model} with. Shorten the input, "
            "pass overflow='slide' to drop the oldest turns, or raise the server's context size"
        )

    # -- sending and reading -----------------------------------------------

    def _complete(self, payload: typing.Dict[str, typing.Any], model: str, directive: typing.Any) -> typing.Any:
        try:
            return self._post_chat(payload, model)
        except FeatureUnsupportedError:
            # A server that refused the way a document was asked for: step
            # down once, keep the step for later calls, and rely on the check
            # afterwards.
            if not (isinstance(directive, dict) and directive.get("kind") == "json"):
                raise
            lower, mode = _json_strategy.step_down(payload, self.capabilities(model))
            if lower is None:
                raise
            log.debug("%s refused %s; using %s", self.server.name, _json_strategy.mode_of(payload), mode)
            self._json_mode = mode
            return self._send(lower, model, directive)

    def _send(self, payload: typing.Dict[str, typing.Any], model: str, directive: typing.Any) -> typing.Any:
        """`_complete`, with the reply read the way the request asked for it."""
        body = self._complete(payload, model, directive)
        return _json_strategy.read_reply(body, payload, self.server.profile)

    def _post_chat(self, payload: typing.Dict[str, typing.Any], model: str) -> typing.Any:
        """One chat request in the OpenAI shape, whatever API the server
        speaks; the reply comes back in the OpenAI shape too."""
        if self.server.profile.api_style == "anthropic":
            return _anthropic.complete(self._transport, payload, model)
        return self._transport.post_json("/chat/completions", payload, model)

    def _chat_events(self, payload: typing.Dict[str, typing.Any], model: str) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        """`_post_chat` for a streamed request: OpenAI-shaped chunks."""
        if self.server.profile.api_style == "anthropic":
            return _anthropic.stream(self._transport, payload, model)
        return self._transport.stream_events("/chat/completions", payload, model)

    def _read(
        self,
        body: typing.Any,
        model: str,
        tools: typing.Any,
        started: float,
    ) -> typing.Tuple[ChatCompletionResponse, str]:
        if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
            raise LocalEngineError(body=f"{self.server.name} answered without a choice")
        first = body["choices"][0] if isinstance(body["choices"][0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        reasoning, answer = _wire.take_reasoning(message, self.server.profile.reasoning_fields)
        content, calls, recovered = _wire.normalize_tool_calls(answer, message.get("tool_calls"), tools)
        if recovered:
            log.debug("recovered %d tool call(s) %s wrote as text", len(calls), model)
        response = _wire.to_response(
            body, model=model, content=content, reasoning=reasoning, tool_calls=calls,
            finish_reason=first.get("finish_reason"), elapsed_ms=(time.monotonic() - started) * 1000.0,
        )
        return response, answer

    def _retry_round(
        self,
        payload: typing.Dict[str, typing.Any],
        previous: str,
        follow_up: typing.Dict[str, typing.Any],
        model: str,
        tools: typing.Any,
        started: float,
        directive: typing.Any,
    ) -> typing.Optional[ChatCompletionResponse]:
        again = dict(payload)
        again["messages"] = _wire.to_openai_messages(
            [*payload["messages"], {"role": "assistant", "content": previous or ""}, {"role": "user", "directive": follow_up}]
        )
        try:
            response, _ = self._read(self._send(again, model, directive), model, tools, started)
        except LocalEngineError as exc:
            log.debug("corrective round failed: %s", exc)
            return None
        return response

    def _after(self, response: ChatCompletionResponse, estimate: int, caps: Capabilities, directive: typing.Any) -> None:
        if not response.choices:
            return
        choice = response.choices[0]
        message = choice.message
        if getattr(message, "reasoning", None) and not message.content and not message.tool_calls and choice.finish_reason == "length":
            warn(log, "reasoning_used_budget",
                 "the model used the whole token budget reasoning and never reached an answer; "
                 "raise max_tokens, or leave thinking off")
        if isinstance(directive, dict) and directive.get("kind") == "json" and choice.finish_reason == "length":
            raise TruncatedError(body="the JSON answer reached max_tokens before it was complete; raise max_tokens")
        read = (response.usage or {}).get("prompt_tokens") if response.usage else None
        if isinstance(read, int) and read and estimate > 1000 and read < estimate * 0.7:
            # The estimate runs low on purpose; a server that read well under
            # it dropped part of the input.
            self._warn_once(
                f"cut:{caps.model}", "input_truncated",
                "%s read %d tokens of the roughly %d sent: it probably cut the start of the input. "
                "Raise its context size for this model", self.server.name, read, estimate,
            )

    # -- streaming ---------------------------------------------------------

    def _stream(
        self,
        payload: typing.Dict[str, typing.Any],
        model: str,
        tools: typing.Any,
        schema: typing.Optional[typing.Dict[str, typing.Any]],
        estimate: int,
        model_class: typing.Any,
    ) -> typing.Iterator[typing.Any]:
        payload = {**payload, "stream": True}
        if self.server.profile.supports("stream_usage"):
            payload["stream_options"] = {"include_usage": True}
        started = time.monotonic()
        think = StreamThinkFilter()
        tool_text = StreamToolParser() if tools else None
        scan = _decide.JsonScan() if schema is not None else None
        reasoning_parts: typing.List[str] = []
        calls_by_index: typing.Dict[int, typing.Dict[str, typing.Any]] = {}
        last: typing.Dict[str, typing.Any] = {}
        usage: typing.Dict[str, typing.Any] = {}
        finish: typing.Optional[str] = None
        first_token: typing.Optional[float] = None
        fields = self.server.profile.reasoning_fields

        def visible(text: str) -> str:
            text = think.push(text)
            if tool_text is not None:
                text = tool_text.push(text)
            if scan is not None:
                text = scan.feed(text)
            return text

        try:
            for event in self._chat_events(payload, model):
                last = event
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    continue
                delta = choices[0].get("delta") if isinstance(choices[0].get("delta"), dict) else {}
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
                for field in fields:
                    piece = delta.get(field)
                    if isinstance(piece, str) and piece:
                        reasoning_parts.append(piece)
                        break
                for raw in delta.get("tool_calls") or []:
                    if not isinstance(raw, dict):
                        continue
                    slot = calls_by_index.setdefault(int(raw.get("index", len(calls_by_index)) or 0), {"function": {"name": "", "arguments": ""}})
                    if raw.get("id"):
                        slot["id"] = raw["id"]
                    fn = raw.get("function") if isinstance(raw.get("function"), dict) else {}
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        slot["function"]["name"] = fn["name"]
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        slot["function"]["arguments"] += args
                    elif isinstance(args, dict):
                        slot["function"]["arguments"] = json.dumps(args)
                text = delta.get("content")
                if isinstance(text, str) and text:
                    if first_token is None:
                        first_token = time.monotonic()
                    out = visible(text)
                    if out:
                        yield out
        except LocalEngineError as failure:
            self._record(model, started, "error", None, failure.error_code)
            raise
        tail = think.flush()
        if tool_text is not None:
            tail = tool_text.push(tail) + tool_text.flush()
        if scan is not None and tail:
            tail = scan.feed(tail)
        if tail:
            yield tail
        full = think.full
        reasoning = "".join(reasoning_parts) or think.withheld or None
        _, answer = _wire.take_reasoning({"content": full}, ())
        content, calls, _ = _wire.normalize_tool_calls(answer, list(calls_by_index.values()), tools)
        elapsed = (time.monotonic() - started) * 1000.0
        response = _wire.to_response(
            {**last, "usage": usage}, model=model, content=content, reasoning=reasoning, tool_calls=calls,
            finish_reason=finish, elapsed_ms=elapsed,
            ttft_ms=(first_token - started) * 1000.0 if first_token else None,
        )
        self._record(model, started, finish or "stop", response, None, ttft_ms=response.usage.get("prefill_ms") if response.usage else None)
        if schema is not None and not calls:
            data, errors = _decide.check_json_reply(schema, (content or "").strip())
            if errors:
                raise _decide.ExtractionError(errors, content or "")
            yield _schema.build(model_class, data) if model_class is not None else data
            return
        yield response

    # -- loops and batches -------------------------------------------------

    def act(
        self,
        *,
        model: typing.Optional[str] = None,
        messages: typing.Union[str, typing.Sequence[typing.Any]],
        tools: typing.Sequence[typing.Any],
        settings: typing.Optional[Settings] = OMIT,
        context: typing.Optional[str] = OMIT,
        max_rounds: int = 8,
        overflow: str = "error",
        session: typing.Optional[str] = None,
        on_tool: typing.Any = None,
        on_round: typing.Any = None,
    ) -> typing.Any:
        """Run Python functions (and MCP servers' tools) until the model answers.

        Same as the engine's `client.chat.act`: the model calls tools, the SDK
        runs them and feeds the results back, until there is an answer or the
        round budget is spent (then one last call without tools).
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        generate = functools.partial(
            self.generate, model=model, settings=settings, context=context, overflow=overflow
        )
        return run_act(generate, messages=messages, tools=tools, max_rounds=max_rounds, on_tool=on_tool, on_round=on_round)

    def batch(
        self,
        requests: typing.Sequence[typing.Mapping[str, typing.Any]],
        *,
        concurrency: int = 4,
        return_exceptions: bool = False,
    ) -> typing.List[typing.Any]:
        """Run many `generate` calls side by side, results in input order.

        Each request is the keyword arguments of one `generate` call. With
        `return_exceptions=True` a failed request leaves its exception in its
        place instead of stopping the batch.
        """
        def one(kwargs: typing.Mapping[str, typing.Any]) -> typing.Any:
            try:
                return self.generate(**kwargs)
            except Exception as exc:
                if return_exceptions:
                    return exc
                raise
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            return list(pool.map(one, requests))

    # -- local usage record ------------------------------------------------

    def _record(
        self,
        model: str,
        started: float,
        finish: str,
        response: typing.Optional[ChatCompletionResponse],
        error_code: typing.Optional[str],
        ttft_ms: typing.Optional[float] = None,
    ) -> None:
        usage = response.usage if response is not None else None
        try:
            server = self._transport.server
            _observability.record_request(
                # A record of our own: servers reuse response ids, and a reused
                # id would overwrite an earlier record.
                request_id=f"remote-{uuid.uuid4().hex}",
                engine=f"remote:{server.runtime}",
                server=server.base_url,
                runtime_version=server.version,
                model=model,
                prompt_tokens=usage.get("prompt_tokens") if usage else None,
                completion_tokens=usage.get("completion_tokens") if usage else None,
                ttft_ms=ttft_ms,
                total_ms=(time.monotonic() - started) * 1000.0,
                finish=finish,
                error_code=error_code,
                session="",
            )
        except Exception as exc:  # the record never fails a request
            log.debug("could not record the request: %s", exc)
