"""The Responses API on any server, whether it serves `/v1/responses` or not.

    response = client.responses.create(
        input="What is the capital of France?",
        instructions="Answer in one word.",
    )
    response["output_text"]      # "Paris"
    response["output"]           # message and function_call items

A server known to serve `/v1/responses` gets the request as it is. Any other
server gets it as a chat completion, and the answer comes back in the
Responses shape: an `output` list of message and `function_call` items, and
`output_text`. Code written against the Responses API runs on Ollama, vLLM,
LM Studio or a cloud API without a change.
"""

from __future__ import annotations

import json
import time
import typing
import uuid

from .._logging import logger as _root_logger
from ..local.errors import FeatureUnsupportedError, LocalEngineError, ModelNotFoundError
from ..schema.chatresponse import ChatCompletionResponse
from ..types.settings import Settings
from ._transport import Transport

log = _root_logger.getChild("remote")

_ROLES = {"user": "user", "assistant": "assistant", "system": "system", "developer": "system"}


def _text_of(content: typing.Any) -> str:
    """The text in a Responses message's content: a string, or a list of
    input_text / output_text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in ("input_text", "output_text", "text") and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif kind in ("input_image", "input_file", "input_audio"):
                    raise FeatureUnsupportedError(
                        body=f"{kind} parts are not supported when the server has no Responses API; "
                        "send text, or use a server that serves /v1/responses"
                    )
        return "".join(parts)
    raise LocalEngineError(body="a message's content must be text or a list of text parts")


def _messages(input: typing.Any, instructions: typing.Optional[str]) -> typing.List[typing.Dict[str, typing.Any]]:
    """Responses `input` as chat messages."""
    messages: typing.List[typing.Dict[str, typing.Any]] = []
    if instructions:
        messages.append({"role": "system", "content": str(instructions)})
    if isinstance(input, str):
        messages.append({"role": "user", "content": input})
        return messages
    if not isinstance(input, (list, tuple)):
        raise LocalEngineError(body="input must be text or a list of input items")
    for item in input:
        if not isinstance(item, dict):
            raise LocalEngineError(body="each input item must be a dict")
        kind = item.get("type", "message")
        if kind == "message" or (kind is None and "role" in item):
            role = _ROLES.get(str(item.get("role", "user")))
            if role is None:
                raise LocalEngineError(body=f"unknown role {item.get('role')!r} in input")
            messages.append({"role": role, "content": _text_of(item.get("content"))})
        elif kind == "function_call":
            call = {
                "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                "type": "function",
                "function": {"name": str(item.get("name", "")), "arguments": _arguments(item.get("arguments"))},
            }
            last = messages[-1] if messages else None
            # Parallel calls arrive as consecutive items: one assistant turn.
            if last is not None and last["role"] == "assistant" and last.get("tool_calls") and not last.get("content"):
                last["tool_calls"].append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            output = item.get("output")
            messages.append({
                "role": "tool",
                "tool_call_id": str(item.get("call_id", "")),
                "content": output if isinstance(output, str) else json.dumps(output),
            })
        elif kind == "reasoning":
            continue  # the model's own earlier reasoning: not sent back
        else:
            raise FeatureUnsupportedError(
                body=f"input items of type {kind!r} need a server that serves /v1/responses"
            )
    return messages


def _arguments(value: typing.Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value if value is not None else {})


def _tools(tools: typing.Optional[typing.Sequence[typing.Any]]) -> typing.Optional[typing.List[typing.Dict[str, typing.Any]]]:
    """Responses function tools as chat tools."""
    if not tools:
        return None
    out = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            kind = tool.get("type") if isinstance(tool, dict) else type(tool).__name__
            raise FeatureUnsupportedError(
                body=f"{kind!r} tools need a server that serves /v1/responses; "
                "function tools work everywhere"
            )
        if isinstance(tool.get("function"), dict):
            out.append(tool)  # already in the chat shape
            continue
        function: typing.Dict[str, typing.Any] = {"name": tool.get("name", "")}
        if tool.get("description"):
            function["description"] = tool["description"]
        function["parameters"] = tool.get("parameters") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": function})
    return out


def _tool_choice(choice: typing.Any) -> typing.Any:
    if choice is None or isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        name = choice.get("name") or (choice.get("function") or {}).get("name")
        if isinstance(name, str) and name:
            return name
    raise LocalEngineError(body="tool_choice must be 'auto', 'none', 'required' or {'type': 'function', 'name': ...}")


def _text_format(text: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """Responses `text={"format": ...}` as a response_format, or None."""
    if not isinstance(text, dict) or not isinstance(text.get("format"), dict):
        return None
    fmt = text["format"]
    if fmt.get("type") == "json_schema":
        schema = fmt.get("schema")
        return {"type": "json_schema", "schema": schema if isinstance(schema, dict) else {}}
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    return None


def output_text(response: typing.Mapping[str, typing.Any]) -> str:
    """All the text of a Responses answer's message items, joined."""
    parts: typing.List[str] = []
    for item in response.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        parts.extend(
            part["text"] for part in item.get("content") or []
            if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str)
        )
    return "".join(parts)


def _message_item(text: str) -> typing.Dict[str, typing.Any]:
    return {
        "type": "message",
        "id": f"msg_{uuid.uuid4().hex}",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def to_response(result: typing.Any, model: str) -> typing.Dict[str, typing.Any]:
    """A chat result (a response, or checked JSON) in the Responses shape."""
    output: typing.List[typing.Dict[str, typing.Any]] = []
    usage: typing.Dict[str, typing.Any] = {}
    status, incomplete = "completed", None
    if isinstance(result, ChatCompletionResponse):
        message = result.choices[0].message if result.choices else None
        reasoning = getattr(message, "reasoning", None) if message is not None else None
        if reasoning:
            output.append({
                "type": "reasoning", "id": f"rs_{uuid.uuid4().hex}",
                "summary": [{"type": "summary_text", "text": reasoning}],
            })
        if message is not None and message.content:
            output.append(_message_item(message.content))
        for call in (message.tool_calls or []) if message is not None else []:
            data = call.to_json() if hasattr(call, "to_json") else call
            function = data.get("function") if isinstance(data, dict) else None
            if not isinstance(function, dict):
                continue
            output.append({
                "type": "function_call",
                "id": f"fc_{uuid.uuid4().hex}",
                "call_id": str(data.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                "name": str(function.get("name", "")),
                "arguments": _arguments(function.get("arguments")),
                "status": "completed",
            })
        if result.choices and result.choices[0].finish_reason == "length":
            status, incomplete = "incomplete", {"reason": "max_output_tokens"}
        counts = result.usage or {}
        prompt = counts.get("prompt_tokens") or 0
        completion = counts.get("completion_tokens") or 0
        usage = {"input_tokens": prompt, "output_tokens": completion, "total_tokens": prompt + completion}
        model = result.model or model
    else:
        # Checked JSON from a structured request.
        output.append(_message_item(json.dumps(result)))
    response = {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "incomplete_details": incomplete,
        "model": model,
        "output": output,
        "usage": usage or None,
    }
    response["output_text"] = output_text(response)
    return response


class RemoteResponsesClient:
    """`client.responses` for a client built with `base_url=`."""

    def __init__(self, transport: Transport, chat: typing.Any):
        self._transport = transport
        self._chat = chat

    def create(
        self,
        *,
        input: typing.Any,
        instructions: typing.Optional[str] = None,
        model: typing.Optional[str] = None,
        tools: typing.Optional[typing.Sequence[typing.Any]] = None,
        tool_choice: typing.Any = None,
        temperature: typing.Optional[float] = None,
        top_p: typing.Optional[float] = None,
        max_output_tokens: typing.Optional[int] = None,
        text: typing.Optional[typing.Dict[str, typing.Any]] = None,
        previous_response_id: typing.Optional[str] = None,
        extra_body: typing.Optional[typing.Dict[str, typing.Any]] = None,
    ) -> typing.Dict[str, typing.Any]:
        """Create a response. Same arguments as the Responses API.

        Returns the response as a dict, with `output` (message,
        `function_call` and reasoning items) and `output_text` (all the
        answer's text). To answer a function call, send the earlier items
        back in `input` with a `function_call_output` item per call.

        `previous_response_id` needs a server that serves `/v1/responses`,
        since only such a server keeps earlier responses. `extra_body` is
        sent as it is to such a server, and ignored otherwise.
        """
        name = self._chat._model(model)
        if self._transport.server.profile.supports("responses") is True:
            optional = {
                "instructions": instructions, "tools": tools, "tool_choice": tool_choice,
                "temperature": temperature, "top_p": top_p, "max_output_tokens": max_output_tokens,
                "text": text, "previous_response_id": previous_response_id,
            }
            body: typing.Dict[str, typing.Any] = {
                "model": name, "input": input,
                **{key: value for key, value in optional.items() if value is not None},
                **(extra_body or {}),
            }
            try:
                reply = self._transport.post_json("/responses", body, name)
            except (ModelNotFoundError, FeatureUnsupportedError) as exc:
                # A 404 here can mean the route rather than the model: the
                # chat route says which, as everything else would.
                if previous_response_id is not None:
                    raise
                log.debug("%s did not serve /responses (%s); using chat", self._transport.server.name, exc)
            else:
                if not isinstance(reply, dict):
                    raise LocalEngineError(body=f"{self._transport.server.name} answered without a response")
                if not isinstance(reply.get("output_text"), str):
                    reply = {**reply, "output_text": output_text(reply)}
                return reply

        if previous_response_id is not None:
            raise FeatureUnsupportedError(
                body=f"{self._transport.server.name} does not keep earlier responses; "
                "send the earlier items in input instead of previous_response_id"
            )
        values = {"temperature": temperature, "top_p": top_p, "max_tokens": max_output_tokens}
        settings = Settings(**{k: v for k, v in values.items() if v is not None})
        result = self._chat.generate(
            model=name,
            messages=_messages(input, instructions),
            tools=_tools(tools),
            tool_choice=_tool_choice(tool_choice),
            settings=settings,
            response_format=_text_format(text),
        )
        return to_response(result, name)


__all__ = ["RemoteResponsesClient", "output_text", "to_response"]


class AsyncRemoteResponsesClient:
    """`client.responses` on `AsyncOragon`: `await client.responses.create(...)`."""

    def __init__(self, sync: "RemoteResponsesClient", executor: typing.Any = None):
        self._sync = sync
        self._executor = executor

    async def create(self, **kwargs: typing.Any) -> typing.Any:
        """`RemoteResponsesClient.create`, off the event loop."""
        import asyncio
        import functools

        return await asyncio.get_event_loop().run_in_executor(
            self._executor, functools.partial(self._sync.create, **kwargs)
        )
