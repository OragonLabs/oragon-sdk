"""Talk to the Anthropic Messages API behind the same chat contract.

The rest of the remote client builds an OpenAI chat completions request and
reads an OpenAI reply. For a server whose profile says `api_style:
"anthropic"`, this module turns that request into a Messages API request and
turns the reply (or the stream of events) back into the OpenAI shape, so
reasoning, tool calls, usage and errors come out of the same normalisation
as every other server's.

What is translated: the system turn, user and assistant turns, images given
as data or web addresses, tools and tool results, `tool_choice`, the answer
budget (the Messages API requires one: 1024 tokens when the caller sets
none), stop sequences, thinking blocks (as the reply's reasoning), usage and
the stop reason. Model names are the caller's own.
"""

from __future__ import annotations

import json
import time
import typing
import uuid

from ._transport import Transport

#: The answer budget when the caller names none. The Messages API refuses a
#: request without one.
DEFAULT_MAX_TOKENS = 1024

_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def finish_reason(stop_reason: typing.Any) -> typing.Optional[str]:
    """The OpenAI finish reason for a Messages API stop reason."""
    if not isinstance(stop_reason, str):
        return None
    return _FINISH.get(stop_reason, "stop")


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def _text_of(content: typing.Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _image(part: typing.Mapping[str, typing.Any]) -> typing.Optional[typing.Dict[str, typing.Any]]:
    ref = part.get("image_url")
    url = ref.get("url") if isinstance(ref, dict) else ref
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:") and ";base64," in url:
        media, data = url[5:].split(";base64,", 1)
        return {"type": "image", "source": {"type": "base64", "media_type": media or "image/png", "data": data}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _blocks(content: typing.Any) -> typing.List[typing.Dict[str, typing.Any]]:
    """User or assistant content as Messages API blocks. Empty text is left
    out: the API refuses an empty text block."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("text"), str) and part["text"]:
            blocks.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            image = _image(part)
            if image is not None:
                blocks.append(image)
    return blocks


def _arguments(raw: typing.Any) -> typing.Dict[str, typing.Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            value = json.loads(raw)
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}
    return {}


def _tool_uses(calls: typing.Any) -> typing.List[typing.Dict[str, typing.Any]]:
    uses = []
    for call in calls or []:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        call_id = call.get("id") if isinstance(call.get("id"), str) and call.get("id") else f"toolu_{uuid.uuid4().hex[:24]}"
        uses.append({"type": "tool_use", "id": call_id, "name": fn["name"], "input": _arguments(fn.get("arguments"))})
    return uses


def to_messages(
    wire: typing.Sequence[typing.Mapping[str, typing.Any]],
) -> typing.Tuple[str, typing.List[typing.Dict[str, typing.Any]]]:
    """(system, messages) for the Messages API from OpenAI-shaped messages.

    System turns join the one system text. Tool results become `tool_result`
    blocks in a user turn. Turns of the same role in a row are merged, since
    the API wants user and assistant turns to alternate.
    """
    system: typing.List[str] = []
    out: typing.List[typing.Dict[str, typing.Any]] = []

    def add(role: str, blocks: typing.List[typing.Dict[str, typing.Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for message in wire:
        role = message.get("role")
        content = message.get("content")
        if role in ("system", "developer"):
            text = _text_of(content)
            if text:
                system.append(text)
        elif role == "assistant":
            add("assistant", _blocks(content) + _tool_uses(message.get("tool_calls")))
        elif role == "tool":
            result: typing.Dict[str, typing.Any] = {
                "type": "tool_result",
                "tool_use_id": str(message.get("tool_call_id") or ""),
                "content": _text_of(content),
            }
            add("user", [result])
        else:
            add("user", _blocks(content))
    return "\n\n".join(system), out


def _tools(tools: typing.Any) -> typing.List[typing.Dict[str, typing.Any]]:
    out = []
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        schema = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
        entry: typing.Dict[str, typing.Any] = {"name": fn["name"], "input_schema": schema}
        if isinstance(fn.get("description"), str) and fn["description"]:
            entry["description"] = fn["description"]
        out.append(entry)
    return out


def _tool_choice(choice: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    if choice in (None, "auto"):
        return None
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": "any"}
    if isinstance(choice, dict):
        fn = choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return {"type": "tool", "name": fn["name"]}
    if isinstance(choice, str):
        return {"type": "tool", "name": choice}
    return None


def to_request(payload: typing.Mapping[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """A Messages API request from an OpenAI chat completions request.

    Fields the Messages API has no place for (a seed, a response format,
    stream options) are left out rather than sent to be refused.
    """
    system, messages = to_messages(payload.get("messages") or [])
    budget = payload.get("max_tokens") or payload.get("max_completion_tokens")
    request: typing.Dict[str, typing.Any] = {
        "model": payload.get("model"),
        "messages": messages,
        "max_tokens": budget if isinstance(budget, int) and budget > 0 else DEFAULT_MAX_TOKENS,
    }
    if system:
        request["system"] = system
    for key in ("temperature", "top_p", "top_k"):
        if isinstance(payload.get(key), (int, float)) and not isinstance(payload.get(key), bool):
            request[key] = payload[key]
    stop = payload.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if isinstance(stop, list) and stop:
        request["stop_sequences"] = [s for s in stop if isinstance(s, str) and s]
    tools = _tools(payload.get("tools"))
    if tools:
        request["tools"] = tools
        choice = _tool_choice(payload.get("tool_choice"))
        if choice is not None:
            request["tool_choice"] = choice
    if payload.get("stream"):
        request["stream"] = True
    return request


# --------------------------------------------------------------------------
# Replies
# --------------------------------------------------------------------------


def _usage(usage: typing.Any) -> typing.Dict[str, typing.Any]:
    """OpenAI usage from Messages API usage. Cached input counts as input,
    as it does in the OpenAI API, and is also reported on its own."""
    if not isinstance(usage, dict):
        return {}

    def count(key: str) -> int:
        value = usage.get(key)
        return value if isinstance(value, int) else 0

    read = count("cache_read_input_tokens")
    prompt = count("input_tokens") + read + count("cache_creation_input_tokens")
    completion = count("output_tokens")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": read},
    }


def to_completion(body: typing.Any, model: typing.Optional[str]) -> typing.Any:
    """An OpenAI chat completion from a Messages API reply."""
    if not isinstance(body, dict):
        return body
    text: typing.List[str] = []
    thinking: typing.List[str] = []
    calls: typing.List[typing.Dict[str, typing.Any]] = []
    for block in body.get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            text.append(block["text"])
        elif kind == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"]:
            thinking.append(block["thinking"])
        elif kind == "tool_use" and isinstance(block.get("name"), str):
            calls.append({
                "id": block.get("id") if isinstance(block.get("id"), str) else f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": block["name"], "arguments": json.dumps(block.get("input") or {})},
            })
    message: typing.Dict[str, typing.Any] = {"role": "assistant", "content": "".join(text) or None}
    if thinking:
        message["reasoning"] = "\n".join(thinking)
    if calls:
        message["tool_calls"] = calls
    return {
        "id": body.get("id") if isinstance(body.get("id"), str) else f"msg-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model") if isinstance(body.get("model"), str) else model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(body.get("stop_reason"))}],
        "usage": _usage(body.get("usage")),
    }


def to_chunks(
    events: typing.Iterable[typing.Mapping[str, typing.Any]], model: typing.Optional[str]
) -> typing.Iterator[typing.Dict[str, typing.Any]]:
    """OpenAI stream chunks from Messages API stream events.

    Text and thinking pieces pass through as they arrive; a tool call opens
    with its id and name and its arguments follow in pieces, as in the
    OpenAI API. The last chunk carries the usage.
    """
    reply_id, name = f"msg-{uuid.uuid4().hex}", model
    created = int(time.time())
    usage: typing.Dict[str, typing.Any] = {}
    tool_index: typing.Dict[int, int] = {}

    def chunk(delta: typing.Dict[str, typing.Any], finish: typing.Optional[str] = None) -> typing.Dict[str, typing.Any]:
        return {
            "id": reply_id, "object": "chat.completion.chunk", "created": created, "model": name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    for event in events:
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") if isinstance(event.get("message"), dict) else {}
            if isinstance(message.get("id"), str):
                reply_id = message["id"]
            if isinstance(message.get("model"), str):
                name = message["model"]
            if isinstance(message.get("usage"), dict):
                usage.update(message["usage"])
            yield chunk({"role": "assistant", "content": ""})
        elif kind == "content_block_start":
            block = event.get("content_block") if isinstance(event.get("content_block"), dict) else {}
            index = event.get("index") if isinstance(event.get("index"), int) else -1
            if block.get("type") == "tool_use" and isinstance(block.get("name"), str):
                tool_index[index] = len(tool_index)
                yield chunk({"tool_calls": [{
                    "index": tool_index[index], "id": block.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function", "function": {"name": block["name"], "arguments": ""},
                }]})
            elif block.get("type") == "text" and isinstance(block.get("text"), str) and block["text"]:
                yield chunk({"content": block["text"]})
        elif kind == "content_block_delta":
            delta = event.get("delta") if isinstance(event.get("delta"), dict) else {}
            index = event.get("index") if isinstance(event.get("index"), int) else -1
            dtype = delta.get("type")
            if dtype == "text_delta" and isinstance(delta.get("text"), str):
                yield chunk({"content": delta["text"]})
            elif dtype == "thinking_delta" and isinstance(delta.get("thinking"), str) and delta["thinking"]:
                yield chunk({"reasoning": delta["thinking"]})
            elif dtype == "input_json_delta" and index in tool_index and isinstance(delta.get("partial_json"), str):
                yield chunk({"tool_calls": [{"index": tool_index[index], "function": {"arguments": delta["partial_json"]}}]})
        elif kind == "message_delta":
            if isinstance(event.get("usage"), dict):
                usage.update({k: v for k, v in event["usage"].items() if v is not None})
            delta = event.get("delta") if isinstance(event.get("delta"), dict) else {}
            if delta.get("stop_reason"):
                yield chunk({}, finish_reason(delta["stop_reason"]))
    if usage:
        yield {"id": reply_id, "object": "chat.completion.chunk", "created": created, "model": name,
               "choices": [], "usage": _usage(usage)}


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------


def complete(transport: Transport, payload: typing.Mapping[str, typing.Any], model: typing.Optional[str]) -> typing.Any:
    """Send an OpenAI-shaped chat request; return an OpenAI-shaped reply."""
    request = to_request({**payload, "stream": False})
    return to_completion(transport.post_json("/messages", request, model), model)


def stream(
    transport: Transport, payload: typing.Mapping[str, typing.Any], model: typing.Optional[str]
) -> typing.Iterator[typing.Dict[str, typing.Any]]:
    """Send an OpenAI-shaped streaming chat request; yield OpenAI chunks."""
    request = to_request({**payload, "stream": True})
    return to_chunks(transport.stream_events("/messages", request, model), model)
