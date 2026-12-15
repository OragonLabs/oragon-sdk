"""Turn requests and replies into one shape, whatever server answered.

Servers that speak the OpenAI API still differ in what comes back: the
reasoning in `reasoning`, `reasoning_content`, `thinking` or inline `<think>`
tags; tool calls in `tool_calls`, or written into the text as JSON or tags; an
empty `tool_calls: []` that strict clients reject. Everything here maps those
onto the one shape the rest of the SDK reads, and says when it had to.
"""

from __future__ import annotations

import json
import re
import time
import typing
import uuid

from ..local.tools import parse_tool_calls, split_reasoning
from ..schema.chatresponse import ChatCompletionResponse
from . import _instructions

OMIT = typing.cast(typing.Any, ...)

# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def _tool_calls_out(calls: typing.Any) -> typing.Optional[typing.List[typing.Dict[str, typing.Any]]]:
    out = []
    for call in calls or []:
        data = call.to_json() if hasattr(call, "to_json") else call
        if isinstance(data, dict) and isinstance(data.get("function"), dict):
            out.append(data)
    return out or None


def to_openai_messages(
    messages: typing.Sequence[typing.Any],
    *,
    context: typing.Any = OMIT,
    directive: typing.Optional[typing.Mapping[str, typing.Any]] = None,
) -> typing.List[typing.Dict[str, typing.Any]]:
    """Messages as the OpenAI API takes them.

    `MessageRequest`s and plain dicts are both accepted. A follow-up turn
    carrying a directive becomes a user turn in plain words; `context` and a
    request-level directive join the system turn, in that order.
    """
    wire: typing.List[typing.Dict[str, typing.Any]] = []
    for message in messages:
        if isinstance(message, dict):
            role, content = message.get("role"), message.get("content")
            calls, call_id, name = message.get("tool_calls"), message.get("tool_call_id"), message.get("name")
            inner = message.get("directive")
        else:
            role, content = getattr(message, "role", None), getattr(message, "content", None)
            calls, call_id, name = getattr(message, "tool_calls", None), getattr(message, "tool_call_id", None), None
            inner = None
        if inner is not None and not content:
            content = _instructions.message_text(inner)
        entry: typing.Dict[str, typing.Any] = {"role": role, "content": content}
        out_calls = _tool_calls_out(calls)
        if out_calls:
            entry["tool_calls"] = out_calls
            if not content:
                entry["content"] = None
        if call_id:
            entry["tool_call_id"] = call_id
        if name and role == "tool":
            entry["name"] = name
        wire.append(entry)
    extra = []
    if context is not OMIT and context:
        extra.append(str(context))
    rendered = _instructions.system_text(directive)
    if rendered:
        extra.append(rendered)
    if extra:
        joined = "\n\n".join(extra)
        if wire and wire[0].get("role") == "system":
            wire[0] = {**wire[0], "content": f"{wire[0].get('content') or ''}\n\n{joined}".strip()}
        else:
            wire.insert(0, {"role": "system", "content": joined})
    return wire


def estimate_tokens(messages: typing.Sequence[typing.Mapping[str, typing.Any]], tools: typing.Any = None) -> int:
    """A rough token count: about one token per four characters, plus a few
    per message. Low on purpose, so a "too long" verdict from it is real."""
    chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(part.get("text", "")) for part in content if isinstance(part, dict))
        for call in message.get("tool_calls") or []:
            chars += len(json.dumps(call))
    if tools:
        chars += len(json.dumps(tools))
    return chars // 4 + 4 * len(messages)


# --------------------------------------------------------------------------
# Replies
# --------------------------------------------------------------------------


def take_reasoning(
    message: typing.Mapping[str, typing.Any], fields: typing.Sequence[str]
) -> typing.Tuple[typing.Optional[str], str]:
    """(reasoning, answer) from a reply message, wherever the server put it."""
    parts = []
    for field in fields:
        value = message.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
            break
    inline, answer = split_reasoning(message.get("content") or "")
    if inline:
        parts.append(inline)
    return ("\n".join(parts) or None), answer


def _arguments_text(arguments: typing.Any) -> str:
    if isinstance(arguments, (dict, list)):
        return json.dumps(arguments, separators=(",", ":"))
    if isinstance(arguments, str):
        text = arguments.strip() or "{}"
        try:
            return json.dumps(json.loads(text), separators=(",", ":"))
        except ValueError:
            # A trailing comma is the commonest slip; anything worse is passed
            # on as written, so the caller sees what the model actually sent.
            repaired = re.sub(r",\s*([}\]])", r"\1", text)
            try:
                return json.dumps(json.loads(repaired), separators=(",", ":"))
            except ValueError:
                return text
    return "{}"


def _call(name: str, arguments: typing.Any, call_id: typing.Optional[str] = None) -> typing.Dict[str, typing.Any]:
    return {
        "id": call_id if isinstance(call_id, str) and call_id else f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": _arguments_text(arguments)},
    }


def _declared(tools: typing.Any) -> typing.Set[str]:
    names = set()
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return names


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)
_MARKER = re.compile(r"^\s*\[TOOL_CALLS\]\s*")


def _calls_in_text(text: str, names: typing.Set[str]) -> typing.List[typing.Dict[str, typing.Any]]:
    """Tool calls a model wrote as JSON text instead of as calls."""
    body = _MARKER.sub("", text.strip())
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1)
    if not body or body[0] not in "[{":
        return []
    try:
        data = json.loads(body)
    except ValueError:
        return []
    items = data if isinstance(data, list) else [data]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            return []
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or name not in names:
            return []
        arguments = fn.get("arguments", fn.get("parameters", {}))
        calls.append(_call(name, arguments))
    return calls


def normalize_tool_calls(
    content: typing.Optional[str],
    raw_calls: typing.Any,
    tools: typing.Any,
) -> typing.Tuple[typing.Optional[str], typing.List[typing.Dict[str, typing.Any]], bool]:
    """(content, calls, recovered): the calls a reply makes, in one shape.

    Calls in `tool_calls` are cleaned (ids filled in, arguments as compact
    JSON, exact repeats dropped). With none there, calls the model wrote
    into its text, as `<tool_call>` tags or as bare JSON naming a declared
    tool, are recovered, and `recovered` says so.
    """
    calls = []
    for raw in raw_calls or []:
        if not isinstance(raw, dict):
            continue
        fn = raw.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            calls.append(_call(fn["name"], fn.get("arguments"), raw.get("id")))
    recovered = False
    names = _declared(tools)
    if not calls and content and names:
        if "<tool_call>" in content:
            rest, tagged = parse_tool_calls(content)
            tagged = [c for c in tagged if c["function"]["name"] in names]
            if tagged:
                calls, content, recovered = [_call(c["function"]["name"], c["function"]["arguments"]) for c in tagged], rest, True
        if not calls:
            found = _calls_in_text(content, names)
            if found:
                calls, content, recovered = found, None, True
    seen, unique = set(), []
    for call in calls:
        key = (call["function"]["name"], call["function"]["arguments"])
        if key not in seen:
            seen.add(key)
            unique.append(call)
    return (content if content else None) if unique else content, unique, recovered


def to_response(
    body: typing.Mapping[str, typing.Any],
    *,
    model: typing.Optional[str],
    content: typing.Optional[str],
    reasoning: typing.Optional[str],
    tool_calls: typing.Sequence[typing.Dict[str, typing.Any]],
    finish_reason: typing.Optional[str],
    elapsed_ms: typing.Optional[float] = None,
    ttft_ms: typing.Optional[float] = None,
) -> ChatCompletionResponse:
    """The SDK's response object, the same one the engine's replies become."""
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    prompt = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else 0
    completion = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else 0
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    message: typing.Dict[str, typing.Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = list(tool_calls)
    if reasoning:
        message["reasoning"] = reasoning
    generation_ms = (elapsed_ms - ttft_ms) if elapsed_ms is not None and ttft_ms is not None else elapsed_ms
    return ChatCompletionResponse.from_json(
        {
            "id": body.get("id") if isinstance(body.get("id"), str) else f"remote-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": body.get("created") if isinstance(body.get("created"), int) else int(time.time()),
            "model": body.get("model") if isinstance(body.get("model"), str) else (model or "remote"),
            "choices": [{
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else finish_reason,
                "index": 0,
            }],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "cached_tokens": details.get("cached_tokens", 0) if isinstance(details.get("cached_tokens"), int) else 0,
                "prefill_ms": ttft_ms,
                "generation_ms": generation_ms,
                "tokens_per_second": (
                    completion / (generation_ms / 1000.0) if completion and generation_ms else None
                ),
            },
        }
    )
