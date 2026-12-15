"""LangChain models on any OpenAI-compatible server, through Oragon's client.

Install with ``pip install "oragon[langchain]"``.

    from oragon.integrations.langchain import OragonChatModel

    chat = OragonChatModel(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")
    chat.invoke("Name three rivers in Nigeria.")

``base_url="auto"`` (the default) uses the first server found running on
this machine. Requests get Oragon's typed errors and tool-call cleanup and
are counted in ``python -m oragon stats``.

``OragonChatModel`` is a chat model (messages in, a message out, tools with
``bind_tools``). ``OragonChat`` is the older text-in, text-out ``LLM`` class,
kept for chains written against it.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ._common import client_for, need, settings, text_of, usage_of

need("langchain_core", "langchain", "LangChain")

from langchain_core.callbacks import CallbackManagerForLLMRun  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.language_models.llms import LLM  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage  # noqa: E402
from langchain_core.outputs import (  # noqa: E402
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
    GenerationChunk,
)

from ..config import config  # noqa: E402

_ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool", "chat": "user"}


def _content(content: Any) -> Any:
    """LangChain content as the OpenAI API takes it: text, or a list of parts."""
    if isinstance(content, str) or content is None:
        return content or ""
    if isinstance(content, list):
        parts = [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
        if all(p.get("type") == "text" for p in parts):
            return "".join(str(p.get("text", "")) for p in parts)
        return parts
    return str(content)


def to_openai_messages(messages: Sequence[BaseMessage]) -> List[Dict[str, Any]]:
    """LangChain messages as OpenAI chat messages."""
    out: List[Dict[str, Any]] = []
    for message in messages:
        role = _ROLES.get(message.type, getattr(message, "role", None) or "user")
        entry: Dict[str, Any] = {"role": role, "content": _content(message.content)}
        calls = getattr(message, "tool_calls", None) if role == "assistant" else None
        if calls:
            entry["tool_calls"] = [
                {
                    "id": call.get("id") or f"call_{index}",
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call.get("args") or {})},
                }
                for index, call in enumerate(calls)
            ]
        if role == "tool":
            entry["tool_call_id"] = getattr(message, "tool_call_id", None)
        out.append(entry)
    return out


def _tool_calls(response: Any) -> List[Dict[str, Any]]:
    if not response.choices:
        return []
    calls = []
    for call in response.choices[0].message.tool_calls or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except ValueError:
            args = {}
        calls.append({"name": call.function.name, "args": args if isinstance(args, dict) else {}, "id": call.id})
    return calls


def _usage_metadata(response: Any) -> Optional[Dict[str, int]]:
    prompt, completion = usage_of(response)
    if prompt is None and completion is None:
        return None
    prompt, completion = prompt or 0, completion or 0
    return {"input_tokens": prompt, "output_tokens": completion, "total_tokens": prompt + completion}


def _ai_message(response: Any, cls: Any = AIMessage, **extra: Any) -> Any:
    fields: Dict[str, Any] = {"content": text_of(response), **extra}
    calls = _tool_calls(response)
    if calls and cls is AIMessage:
        fields["tool_calls"] = calls
    usage = _usage_metadata(response)
    if usage:
        fields["usage_metadata"] = usage
    finish = response.choices[0].finish_reason if response.choices else None
    fields["response_metadata"] = {"model_name": getattr(response, "model", None), "finish_reason": finish}
    try:
        return cls(**fields)
    except (TypeError, ValueError):  # an older langchain-core without usage_metadata
        fields.pop("usage_metadata", None)
        return cls(**fields)


class OragonChatModel(BaseChatModel):
    """A LangChain chat model on any server that speaks the OpenAI API.

    Example:
        .. code-block:: python

            from oragon.integrations.langchain import OragonChatModel

            chat = OragonChatModel(model="qwen2.5:1.5b")      # first server found
            print(chat.invoke("Hello").content)
    """

    base_url: str = "auto"
    """The server's OpenAI-compatible address, or "auto" for the first one
    running on this machine."""

    api_key: Optional[str] = None
    """The server's key, where it asks for one. Sent to that server only."""

    model: Optional[str] = None
    """The model to use; the server's first listed model when not set."""

    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stop: Optional[List[str]] = None
    timeout: Optional[float] = None
    """Seconds to wait for an answer; the client's default when not set."""

    @property
    def _llm_type(self) -> str:
        return "oragon"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"base_url": self.base_url, "model": self.model}

    def _client(self) -> Any:
        return client_for(self.base_url, self.api_key, self.model, self.timeout)

    def _request(self, messages: List[BaseMessage], stop: Optional[List[str]], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "messages": to_openai_messages(messages),
            "settings": settings(
                temperature=kwargs.pop("temperature", self.temperature),
                max_tokens=kwargs.pop("max_tokens", self.max_tokens),
                top_p=kwargs.pop("top_p", self.top_p),
                stop=stop or self.stop,
            ),
        }
        if kwargs.get("tools"):
            request["tools"] = kwargs["tools"]
            if kwargs.get("tool_choice"):
                request["tool_choice"] = kwargs["tool_choice"]
        return request

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        response = self._client().chat.generate(**self._request(messages, stop, kwargs))
        return ChatResult(generations=[ChatGeneration(message=_ai_message(response))])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for item in self._client().chat.generate(stream=True, **self._request(messages, stop, kwargs)):
            if isinstance(item, str):
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=item))
                if run_manager:
                    run_manager.on_llm_new_token(item, chunk=chunk)
                yield chunk
                continue
            # The last item is the whole response: carry what text alone
            # cannot (tool calls, usage, why it stopped).
            calls = _tool_calls(item)
            extra: Dict[str, Any] = {}
            if calls:
                extra["tool_call_chunks"] = [
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                    for i, c in enumerate(calls)
                ]
            yield ChatGenerationChunk(message=_ai_message(item, AIMessageChunk, content="", **extra))

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Optional[str] = None, **kwargs: Any) -> Any:
        """Offer `tools` (functions, Pydantic classes, LangChain tools or
        OpenAI tool dicts) to the model on every call."""
        from langchain_core.utils.function_calling import convert_to_openai_tool

        formatted = [convert_to_openai_tool(tool) for tool in tools]
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=formatted, **kwargs)


class OragonChat(LLM):
    """A LangChain text model (text in, text out) on any server that speaks
    the OpenAI API. The prompt is sent as one user message.

    Example:
        .. code-block:: python

            from oragon.llm import OragonChat
            llm = OragonChat(model_name="qwen2.5:1.5b", streaming=True)
            for chunk in llm.stream("Ask 'Hi, how are you?' like a pirate:"):
                print(chunk, end="", flush=True)
    """

    base_url: str = config.server_base_url or "auto"
    """The server's OpenAI-compatible address, or "auto" for the first one
    running on this machine."""

    api_key: Optional[str] = None
    """The server's key, where it asks for one. Sent to that server only."""

    model_name: Optional[str] = None
    """The model to use; the server's first listed model when not set."""

    request_timeout: Optional[float] = None
    """Seconds to wait for an answer."""

    streaming: bool = False
    """Deliver the answer as it is written."""

    temperature: Optional[float] = None
    top_k: Optional[int] = 40
    top_p: Optional[float] = 0.95
    repeat_penalty: Optional[float] = 1.1
    """Sent where the server accepts it; servers that do not know it ignore it."""

    max_new_tokens: int = 750
    """The most tokens the answer may have."""

    return_full_text: bool = False
    """Kept so existing code still constructs; the answer never repeats the prompt."""

    @property
    def _llm_type(self) -> str:
        return "Oragon"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"base_url": self.base_url, "model_name": self.model_name}

    def _request(self, prompt: str, stop: Optional[List[str]], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": prompt}],
            "settings": settings(
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_new_tokens", self.max_new_tokens),
                top_k=kwargs.get("top_k", self.top_k),
                top_p=kwargs.get("top_p", self.top_p),
                repeat_penalty=kwargs.get("repeat_penalty", self.repeat_penalty),
                stop=stop,
            ),
        }

    def _client(self) -> Any:
        return client_for(self.base_url, self.api_key, self.model_name, self.request_timeout)

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        if self.streaming:
            return "".join(chunk.text for chunk in self._stream(prompt, stop, run_manager, **kwargs))
        return text_of(self._client().chat.generate(**self._request(prompt, stop, kwargs)))

    def _stream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        for item in self._client().chat.generate(stream=True, **self._request(prompt, stop, kwargs)):
            if not isinstance(item, str):
                continue
            chunk = GenerationChunk(text=item)
            if run_manager:
                run_manager.on_llm_new_token(token=chunk.text, chunk=chunk)
            yield chunk


__all__ = ["OragonChat", "OragonChatModel", "to_openai_messages"]
