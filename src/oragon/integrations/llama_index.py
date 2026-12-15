"""A LlamaIndex LLM on any OpenAI-compatible server, through Oragon's client.

Install with ``pip install "oragon[llama-index]"``, then import ``OragonLLM``
from this module and set it as LlamaIndex's model:

    Settings.llm = OragonLLM(model="qwen2.5:1.5b")      # the first server found
    Settings.llm = OragonLLM(base_url="http://localhost:8000/v1")

Requests get Oragon's typed errors and are counted in
``python -m oragon stats``. The context window is the one the server reports
for the model, where it reports one.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ._common import client_for, missing, settings, text_of, usage_of

try:
    from llama_index.core.bridge.pydantic import Field
    from llama_index.core.llms import (
        ChatMessage,
        ChatResponse,
        ChatResponseGen,
        CompletionResponse,
        CompletionResponseGen,
        CustomLLM,
        LLMMetadata,
    )
    from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
except ImportError as _exc:
    raise missing("LlamaIndex", "llama-index") from _exc

#: What LlamaIndex assumes when a server does not say.
_DEFAULT_CONTEXT = 3900


def _messages(messages: Sequence[ChatMessage]) -> List[Dict[str, Any]]:
    out = []
    for message in messages:
        role = getattr(message.role, "value", message.role)
        out.append({"role": str(role), "content": message.content or ""})
    return out


def _raw(response: Any) -> Dict[str, Any]:
    prompt, completion = usage_of(response)
    return {"model": getattr(response, "model", None), "prompt_tokens": prompt, "completion_tokens": completion}


class OragonLLM(CustomLLM):
    """A LlamaIndex LLM on any server that speaks the OpenAI API."""

    base_url: str = Field(default="auto", description='The server\'s OpenAI-compatible address, or "auto".')
    api_key: Optional[str] = Field(default=None, description="The server's key, where it asks for one.")
    model: Optional[str] = Field(default=None, description="The model; the server's first listed model when not set.")
    temperature: Optional[float] = Field(default=None, description="Sampling temperature.")
    max_tokens: Optional[int] = Field(default=None, description="The most tokens an answer may have.")
    context_window: Optional[int] = Field(default=None, description="Override the context size the server reports.")
    timeout: Optional[float] = Field(default=None, description="Seconds to wait for an answer.")

    @classmethod
    def class_name(cls) -> str:
        return "OragonLLM"

    def _client(self) -> Any:
        return client_for(self.base_url, self.api_key, self.model, self.timeout)

    def _settings(self, kwargs: Dict[str, Any]) -> Any:
        return settings(
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )

    @property
    def metadata(self) -> LLMMetadata:
        size = self.context_window
        name = self.model or "default"
        if size is None:
            try:
                caps = self._client().chat.capabilities()
                size = caps.context_length
                name = caps.model or name
            except Exception:  # no server yet: LlamaIndex's own assumption
                size = None
        return LLMMetadata(
            context_window=size or _DEFAULT_CONTEXT,
            num_output=self.max_tokens or 256,
            is_chat_model=True,
            model_name=name,
        )

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        response = self._client().chat.generate(messages=_messages(messages), settings=self._settings(kwargs))
        return ChatResponse(message=ChatMessage(role="assistant", content=text_of(response)), raw=_raw(response))

    @llm_chat_callback()
    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseGen:
        stream = self._client().chat.generate(messages=_messages(messages), settings=self._settings(kwargs), stream=True)

        def gen() -> ChatResponseGen:
            text = ""
            for item in stream:
                if isinstance(item, str):
                    text += item
                    yield ChatResponse(message=ChatMessage(role="assistant", content=text), delta=item)

        return gen()

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        response = self._client().chat.generate(
            messages=[{"role": "user", "content": prompt}], settings=self._settings(kwargs)
        )
        return CompletionResponse(text=text_of(response), raw=_raw(response))

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        stream = self._client().chat.generate(
            messages=[{"role": "user", "content": prompt}], settings=self._settings(kwargs), stream=True
        )

        def gen() -> CompletionResponseGen:
            text = ""
            for item in stream:
                if isinstance(item, str):
                    text += item
                    yield CompletionResponse(text=text, delta=item)

        return gen()


__all__ = ["OragonLLM"]
