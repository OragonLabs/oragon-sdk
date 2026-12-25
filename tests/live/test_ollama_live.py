"""The live tier: the SDK against a real Ollama, through `base_url="auto"`.

Skipped unless OLLAMA_LIVE=1. Needs Ollama running on this machine with a
small model pulled (OLLAMA_LIVE_MODEL, default qwen2.5:0.5b):

    ollama pull qwen2.5:0.5b
    OLLAMA_LIVE=1 python -m pytest -q tests/live

The nightly workflow .github/workflows/live-ollama.yml runs it. Each request
asks for a few tokens, so the whole file takes well under a minute on a CPU
once the model is loaded.
"""

from __future__ import annotations

import logging
import os

import pytest

from oragon import ContextOverflowError, ExtractionError, ModelNotFoundError, Oragon, user
from oragon.local.errors import ServerNotRunningError
from oragon.runtimes import discover

pytestmark = pytest.mark.skipif(os.environ.get("OLLAMA_LIVE") != "1", reason="set OLLAMA_LIVE=1 with Ollama running")

MODEL = os.environ.get("OLLAMA_LIVE_MODEL", "qwen2.5:0.5b")
SHORT = {"max_tokens": 16, "temperature": 0}


@pytest.fixture
def client():
    with Oragon(base_url="auto", model=MODEL) as found:
        yield found


def test_discovery_finds_ollama_and_the_model():
    servers = [s for s in discover() if s.runtime == "ollama"]
    assert servers, "no Ollama found on the usual port"
    assert any(MODEL in s.models or f"{MODEL}:latest" in s.models for s in servers)


def test_auto_picks_ollama(client):
    assert client.server.runtime == "ollama"
    assert client.server.version


def test_chat(client):
    reply = client.chat.generate(messages=[user("Say the word yes.")], settings=SHORT)
    choice = reply.choices[0]
    assert choice.message.content.strip()
    assert choice.finish_reason in ("stop", "length")


def test_streaming(client):
    items = list(client.chat.generate(messages=[user("Count from 1 to 5.")], settings=SHORT, stream=True))
    pieces = [item for item in items if isinstance(item, str)]
    final = items[-1]
    assert pieces, "no text arrived before the end"
    # The final message is cleaned like a reply that was not streamed, which
    # trims spaces at either end; the pieces arrive exactly as sent.
    assert final.choices[0].message.content == "".join(pieces).strip()


def test_checked_json(client):
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "year": {"type": "integer"}},
        "required": ["city", "year"],
    }
    try:
        data = client.chat.generate(
            messages=[user("Ada moved to Lagos in 2019. Give the city and the year.")],
            response_schema=schema,
            settings={"max_tokens": 64, "temperature": 0},
        )
    except ExtractionError as failure:
        # A model this small may miss; what must never happen is half-valid data.
        pytest.xfail(f"the model did not produce matching JSON: {failure.errors}")
    assert isinstance(data["city"], str) and isinstance(data["year"], int)


def test_tools_run_python_functions(client):
    calls = []

    def add(a: int, b: int) -> int:
        """Add two whole numbers."""
        calls.append((a, b))
        return a + b

    final = client.chat.act(
        messages="Use the add tool to work out 2 + 3, then say the result.",
        tools=[add],
        settings={"max_tokens": 64, "temperature": 0},
        max_rounds=3,
    )
    assert calls, "the model never called the tool"
    assert final.choices[0].message.content is not None


def test_context_guard_never_cuts_silently(client, caplog):
    caps = client.capabilities
    assert caps.context_length, "the SDK should know or assume a context size for Ollama"
    too_long = "word " * (caps.context_length + 2000)
    if caps.context_source == "server":
        # Ollama said the size it serves this model with: refused before sending.
        with pytest.raises(ContextOverflowError):
            client.chat.generate(messages=[user(too_long)], settings={"max_tokens": 1})
        return
    # Only an assumed size: the request goes, with a warning that it may be cut.
    with caplog.at_level(logging.WARNING, logger="oragon"):
        client.chat.generate(messages=[user(too_long)], settings={"max_tokens": 1})
    assert any("context size" in record.getMessage() for record in caplog.records)


def test_a_missing_model_is_a_typed_error():
    with Oragon(base_url="auto", model="no-such-model-oragon-live") as missing:
        with pytest.raises(ModelNotFoundError) as caught:
            missing.chat.generate(messages=[user("hi")], settings=SHORT)
    assert "ollama pull" in str(caught.value)


def test_nothing_listening_is_a_typed_error():
    with pytest.raises(ServerNotRunningError):
        with Oragon(base_url="http://127.0.0.1:9/v1", model=MODEL) as nowhere:
            nowhere.chat.generate(messages=[user("hi")], settings=SHORT)
