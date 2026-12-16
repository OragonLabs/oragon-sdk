"""How to ask a server that is not Oragon's engine for a JSON document.

Servers differ in what they accept, so the SDK takes the best way each one
offers, in this order:

1. `json_schema`: the server is given the schema in `response_format`;
2. the tool channel: the server is given one tool whose parameters are the
   schema, chosen for the model where the server honours `tool_choice`, and
   the tool call's arguments are taken as the document. Many servers that
   take no schema in `response_format` still check tool arguments;
3. `json_object`: the server is asked for any JSON;
4. the prompt alone.

(Oragon's own engine is above all four: it enforces the schema while the
model writes, and takes another path.) Whatever way was used, the SDK
checks the document against the schema afterwards and asks once more with
the errors; an answer cut at the token budget is reported, never retried.

A server that refuses one way is stepped down to the next once, and the
client remembers the step. The tool channel is only used when the caller
declared no tools of their own and is not streaming, and the SDK never
runs it: it only carries the document back.
"""

from __future__ import annotations

import json
import typing

#: The one tool the channel declares. A name no caller is likely to use, and
#: one a model reads as "give the answer here".
CHANNEL_TOOL = "submit_answer"
_DESCRIPTION = "Give the answer. Its arguments are the whole answer."
_WRAPPED_DESCRIPTION = "Give the answer, as `value`."

_ORDER = ("json_schema", "tools", "json_object", "prompt")


def _schema_format(schema: typing.Mapping[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    return {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}


def channel_tool(schema: typing.Mapping[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """The tool that carries the document."""
    whole = schema.get("type") == "object"
    return {
        "type": "function",
        "function": {
            "name": CHANNEL_TOOL,
            "description": _DESCRIPTION if whole else _WRAPPED_DESCRIPTION,
            "parameters": dict(schema) if whole else _wrapped(schema),
        },
    }


def _wrapped(schema: typing.Mapping[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    # Tool parameters must be an object; a schema for a list or a number is
    # carried in one field and unwrapped on the way back.
    return {"type": "object", "properties": {"value": dict(schema)}, "required": ["value"]}


def _allowed(caps: typing.Any, mode: str, schema: typing.Any, tool_channel: bool) -> bool:
    if mode == "json_schema":
        return bool(schema) and getattr(caps, "json_schema", None) is not False
    if mode == "tools":
        # Only where the model is known to call tools: a server that ignores
        # an unknown tool list would leave the document to the prompt anyway.
        return bool(schema) and tool_channel and getattr(caps, "tools", None) is True
    if mode == "json_object":
        return getattr(caps, "json_object", None) is not False
    return True


def choose(
    schema: typing.Any, caps: typing.Any, remembered: typing.Optional[str], tool_channel: bool
) -> str:
    """The best way this request can use: the remembered step, or lower."""
    start = _ORDER.index(remembered) if remembered in _ORDER else 0
    for mode in _ORDER[start:]:
        if _allowed(caps, mode, schema, tool_channel):
            return mode
    return "prompt"


def apply(payload: typing.Dict[str, typing.Any], mode: str, schema: typing.Any, caps: typing.Any) -> None:
    """Set the request fields `mode` needs."""
    if mode == "json_schema" and schema:
        payload["response_format"] = _schema_format(schema)
    elif mode == "tools" and isinstance(schema, dict):
        payload["tools"] = [channel_tool(schema)]
        if getattr(caps, "tool_choice", None) is not False:
            payload["tool_choice"] = {"type": "function", "function": {"name": CHANNEL_TOOL}}
    elif mode == "json_object":
        payload["response_format"] = {"type": "json_object"}


def mode_of(payload: typing.Mapping[str, typing.Any]) -> str:
    """Which way a request asks for its document."""
    if uses_channel(payload):
        return "tools"
    fmt = payload.get("response_format")
    if isinstance(fmt, dict) and fmt.get("type") in ("json_schema", "json_object"):
        return str(fmt["type"])
    return "prompt"


def uses_channel(payload: typing.Mapping[str, typing.Any]) -> bool:
    tools = payload.get("tools")
    return (
        isinstance(tools, list) and len(tools) == 1 and isinstance(tools[0], dict)
        and isinstance(tools[0].get("function"), dict) and tools[0]["function"].get("name") == CHANNEL_TOOL
    )


def _schema_in(payload: typing.Mapping[str, typing.Any]) -> typing.Optional[typing.Dict[str, typing.Any]]:
    fmt = payload.get("response_format")
    inner = fmt.get("json_schema") if isinstance(fmt, dict) else None
    schema = inner.get("schema") if isinstance(inner, dict) else None
    return schema if isinstance(schema, dict) else None


def step_down(
    payload: typing.Mapping[str, typing.Any], caps: typing.Any
) -> typing.Tuple[typing.Optional[typing.Dict[str, typing.Any]], str]:
    """The request one way lower after the server refused this one, and the
    way it uses; (None, mode) when there is nothing lower to try."""
    current = mode_of(payload)
    if current == "prompt":
        return None, current
    schema = _schema_in(payload)
    tool_channel = current == "json_schema" and "tools" not in payload and not payload.get("stream")
    lower = {k: v for k, v in payload.items() if k != "response_format"}
    if current == "tools":
        lower.pop("tools", None)
        lower.pop("tool_choice", None)
    start = _ORDER.index(current) + 1
    for mode in _ORDER[start:]:
        if _allowed(caps, mode, schema, tool_channel):
            apply(lower, mode, schema, caps)
            return lower, mode
    return lower, "prompt"


def read_reply(
    body: typing.Any, payload: typing.Mapping[str, typing.Any], profile: typing.Any
) -> typing.Any:
    """The server's reply as the rest of the SDK reads it.

    A document sent through the tool channel becomes the message text, and
    an answer a runtime cut at the budget without saying so is marked as
    cut. Anything of an unexpected shape is passed on untouched for the
    reader to reject."""
    if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
        return body
    first = body["choices"][0]
    if not isinstance(first, dict):
        return body
    if uses_channel(payload):
        first = _from_channel(first, payload)
    first = _mark_budget_stop(first, body.get("usage"), payload, profile)
    if first is not body["choices"][0]:
        body = {**body, "choices": [first, *body["choices"][1:]]}
    return body


def _from_channel(first: typing.Dict[str, typing.Any], payload: typing.Mapping[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    message = first.get("message")
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list):
        return first
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or fn.get("name") != CHANNEL_TOOL:
            continue
        arguments = fn.get("arguments")
        text = arguments if isinstance(arguments, str) else json.dumps(arguments)
        tools = payload.get("tools")
        if isinstance(tools, list) and tools[0]["function"].get("description") == _WRAPPED_DESCRIPTION:
            text = unwrap(text)
        finish = first.get("finish_reason")
        return {
            **first,
            "message": {**message, "content": text, "tool_calls": None},
            "finish_reason": "stop" if finish in (None, "tool_calls", "function_call") else finish,
        }
    return first


def unwrap(text: str) -> str:
    """The document a wrapped (non-object) schema carried in `value`."""
    try:
        data = json.loads(text)
    except ValueError:
        return text
    return json.dumps(data["value"]) if isinstance(data, dict) and "value" in data else text


def _mark_budget_stop(
    first: typing.Dict[str, typing.Any], usage: typing.Any, payload: typing.Mapping[str, typing.Any], profile: typing.Any
) -> typing.Dict[str, typing.Any]:
    # Some runtime versions say "stop" for an answer they cut at the budget.
    # Where the profile says so, an answer that used the whole budget is
    # taken as cut: reported as such, never checked and retried as if whole.
    if profile is None or profile.supports("finish_length") is not False:
        return first
    if first.get("finish_reason") not in (None, "stop"):
        return first
    limit = payload.get("max_tokens") or payload.get("max_completion_tokens")
    used = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if isinstance(limit, int) and isinstance(used, int) and limit > 0 and used >= limit:
        return {**first, "finish_reason": "length"}
    return first
