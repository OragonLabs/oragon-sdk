"""A plugin for the ``llm`` command-line tool: every model on the servers
running on this machine, by runtime.

Install with ``pip install "oragon[llm]"``, then:

    llm models                          # lists e.g. ollama/qwen2.5:1.5b
    llm -m ollama/qwen2.5:1.5b "Name three rivers in Nigeria."

Models are found each time ``llm`` starts (well under a second; nothing is
sent but small GETs). Set ``ORAGON_LLM_DISCOVER=0`` to turn that off.
Requests go through Oragon's client and are counted in
``python -m oragon stats``.
"""

from __future__ import annotations

import os
import typing

from ._common import client_for, need, settings, text_of, usage_of

llm = need("llm", "llm", "llm")

from .._logging import logger as _root_logger  # noqa: E402

log = _root_logger.getChild("integrations")


class OragonServerModel(llm.Model):
    """One model on one server, as the ``llm`` tool sees it."""

    can_stream = True

    class Options(llm.Options):
        temperature: typing.Optional[float] = None
        max_tokens: typing.Optional[int] = None

    def __init__(self, runtime: str, base_url: str, model: str):
        self.model_id = f"{runtime}/{model}"
        self.base_url = base_url
        self.model_name = model

    def __str__(self) -> str:
        return f"Oragon ({self.base_url}): {self.model_id}"

    def _messages(self, prompt: typing.Any, conversation: typing.Any) -> typing.List[typing.Dict[str, str]]:
        messages: typing.List[typing.Dict[str, str]] = []
        system = getattr(prompt, "system", None)
        if system:
            messages.append({"role": "system", "content": system})
        for earlier in getattr(conversation, "responses", None) or []:
            messages.append({"role": "user", "content": earlier.prompt.prompt or ""})
            messages.append({"role": "assistant", "content": earlier.text()})
        messages.append({"role": "user", "content": prompt.prompt or ""})
        return messages

    def execute(self, prompt: typing.Any, stream: bool, response: typing.Any, conversation: typing.Any = None) -> typing.Iterator[str]:
        options = getattr(prompt, "options", None)
        request = {
            "messages": self._messages(prompt, conversation),
            "settings": settings(
                temperature=getattr(options, "temperature", None),
                max_tokens=getattr(options, "max_tokens", None),
            ),
        }
        client = client_for(self.base_url, None, self.model_name)
        if stream:
            final = None
            for item in client.chat.generate(stream=True, **request):
                if isinstance(item, str):
                    yield item
                else:
                    final = item
        else:
            final = client.chat.generate(**request)
            yield text_of(final)
        set_usage = getattr(response, "set_usage", None)
        if final is not None and callable(set_usage):
            prompt_tokens, completion_tokens = usage_of(final)
            set_usage(input=prompt_tokens, output=completion_tokens)


def _discover_on() -> bool:
    return (os.environ.get("ORAGON_LLM_DISCOVER") or "1").strip().lower() not in ("0", "false", "no", "off")


def models() -> typing.List[OragonServerModel]:
    """One model object per model on each server found on this machine."""
    if not _discover_on():
        return []
    from ..runtimes import discover

    found, seen = [], set()
    try:
        servers = discover()
    except Exception as exc:  # the llm tool must start whatever happens here
        log.debug("could not look for servers: %s", exc)
        return []
    for server in servers:
        for name in server.models:
            item = OragonServerModel(server.runtime, server.base_url, name)
            if item.model_id not in seen:
                seen.add(item.model_id)
                found.append(item)
    return found


@llm.hookimpl
def register_models(register: typing.Callable[..., None]) -> None:
    for item in models():
        register(item)


__all__ = ["OragonServerModel", "models", "register_models"]
