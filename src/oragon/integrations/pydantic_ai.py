"""Pydantic AI on any OpenAI-compatible server.

Install with ``pip install "oragon[pydantic-ai]"``.

    from pydantic_ai import Agent
    from oragon.integrations.pydantic_ai import model

    agent = Agent(model())                       # the first server found, its first model
    agent = Agent(model("qwen2.5:1.5b", base_url="http://localhost:11434/v1"))

Pydantic AI sends the requests itself, through its own OpenAI client; this
finds the server and points that client at it. A key is sent only when you
give one, so a key set for another service is never sent to a local server.
"""

from __future__ import annotations

import typing

from ._common import model_for, need, server_for

#: What Pydantic AI's OpenAI client sends when the server needs no key: it
#: refuses to start without one.
_NO_KEY = "no-key"


def provider(base_url: str = "auto", *, api_key: typing.Optional[str] = None) -> typing.Any:
    """A Pydantic AI `OpenAIProvider` for the server at `base_url`.

    "auto" uses the first server found running on this machine.
    """
    providers = need("pydantic_ai.providers.openai", "pydantic-ai", "Pydantic AI")
    server = server_for(base_url, api_key)
    return providers.OpenAIProvider(base_url=server.base_url, api_key=api_key or _NO_KEY)


def model(
    model_name: typing.Optional[str] = None,
    *,
    base_url: str = "auto",
    api_key: typing.Optional[str] = None,
    **kwargs: typing.Any,
) -> typing.Any:
    """A Pydantic AI model for `model_name` on the server at `base_url`.

    With no `model_name`, the server's first listed model. Other keyword
    arguments go to Pydantic AI's OpenAI model class (`settings=`,
    `profile=`, ...).
    """
    models = need("pydantic_ai.models.openai", "pydantic-ai", "Pydantic AI")
    providers = need("pydantic_ai.providers.openai", "pydantic-ai", "Pydantic AI")
    server = server_for(base_url, api_key)
    name = model_for(server, model_name)
    # The class was renamed in Pydantic AI 1.0; the older name still works there.
    chat_model = getattr(models, "OpenAIChatModel", None) or models.OpenAIModel
    found = providers.OpenAIProvider(base_url=server.base_url, api_key=api_key or _NO_KEY)
    return chat_model(name, provider=found, **kwargs)


__all__ = ["model", "provider"]
