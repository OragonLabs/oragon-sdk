"""`oragon.classify` on any server and on the engine's contract.

A label, None when the model abstains or answers off the list, and a
confidence read from token probabilities when the server reports them.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import Classification, Decision, Oragon, classify  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402

LABELS = ["card_lost", "card_stolen", "billing"]


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


def _with_logprobs(fake, tokens, rid="chatcmpl-lp"):
    """A completion whose reply is `tokens` joined, each with its logprob."""
    content = "".join(token for token, _ in tokens)
    fake.fail(200, {
        "id": rid, "object": "chat.completion", "created": 1, "model": "tiny-model",
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": content},
            "logprobs": {"content": [{"token": t, "logprob": lp, "top_logprobs": []} for t, lp in tokens]},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": len(tokens)},
    })


def _chats(fake):
    return [r for r in fake.requests if r["path"].endswith("/chat/completions")]


def test_a_label_with_its_confidence(server):
    _with_logprobs(server, [("card", -0.01), ("_st", -0.2), ("olen", -0.05)])
    result = classify(Oragon(base_url=server.root), "Someone took my card", LABELS)
    assert isinstance(result, Classification)
    assert result.label == "card_stolen"
    assert result.confidence == pytest.approx(math.exp(-0.26))
    assert isinstance(result.decision, Decision) and result.decision.matched
    body = _chats(server)[-1]["body"]
    assert body["logprobs"] is True
    system = body["messages"][0]["content"]
    assert "NONE" in system and "card_stolen" in system


def test_the_model_can_say_no_label_fits(server):
    _with_logprobs(server, [("NONE", -0.1)])
    result = classify(Oragon(base_url=server.root), "What's the weather?", LABELS)
    assert result.label is None
    assert result.decision.choice == "NONE"
    assert result.confidence == pytest.approx(math.exp(-0.1))


def test_without_allow_none_there_is_no_reserved_label(server):
    server.reply("billing")
    result = classify(Oragon(base_url=server.root), "I was charged twice", LABELS, allow_none=False)
    assert result.label == "billing"
    assert result.confidence is None  # the server reported no probabilities
    assert "NONE" not in _chats(server)[-1]["body"]["messages"][0]["content"]


def test_an_answer_off_the_list_is_no_label(server):
    server.reply("I am not sure what you mean.")
    server.reply("Hmm, hard to say.")
    result = classify(Oragon(base_url=server.root), "???", LABELS)
    assert result.label is None and not result.decision.matched
    assert result.confidence is None


def test_descriptions_reach_the_model(server):
    server.reply("card_lost")
    classify(Oragon(base_url=server.root), "I can't find my card", LABELS,
             descriptions={"card_lost": "the customer misplaced it", "card_stolen": "someone took it"})
    system = _chats(server)[-1]["body"]["messages"][0]["content"]
    assert "the customer misplaced it" in system and "someone took it" in system


def test_a_server_that_refuses_logprobs_is_asked_once(server):
    server.fail(400, {"error": {"message": "logprobs is not supported for this model"}})
    server.reply("billing")
    client = Oragon(base_url=server.root)
    first = classify(client, "charged twice", LABELS)
    assert first.label == "billing" and first.confidence is None
    server.reply("card_lost")
    classify(client, "lost it", LABELS)
    sent = _chats(server)
    assert sent[0]["body"].get("logprobs") is True
    assert "logprobs" not in sent[1]["body"] and "logprobs" not in sent[2]["body"]


def test_labels_are_checked_before_anything_is_sent(server):
    client = Oragon(base_url=server.root)
    with pytest.raises(ValueError, match="NONE"):
        classify(client, "x", ["a", "none"])
    with pytest.raises(ValueError):
        classify(client, "x", ["only"], allow_none=False)
    with pytest.raises(ValueError, match="not in labels"):
        classify(client, "x", ["a", "b"], descriptions={"c": "?"})
    assert not _chats(server)


def test_on_the_engine_the_same_choice_request_is_made():
    """The engine's client takes the same `response_format`; with no token
    probabilities in its replies, confidence is None."""
    sent = {}

    class Chat:
        def generate(self, **kwargs):
            sent.update(kwargs)
            return Decision(choice="b", reason="", matched=True, text="b", response=None)

    class Client:
        chat = Chat()
        _local_engine = object()

    result = classify(Client(), "text", ["a", "b"], model="qwen2.5-1.5b")
    assert result.label == "b" and result.confidence is None
    assert sent["model"] == "qwen2.5-1.5b"
    fmt = sent["response_format"]
    assert fmt["type"] == "choice" and set(fmt["choices"]) == {"a", "b", "NONE"}
    assert sent["messages"] == [{"role": "user", "content": "text"}]
