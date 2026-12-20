"""A streamed request gets the same route recheck as a buffered one.

Measured before this held, with one `web_search` tool declared on
qwen2.5-1.5b: asked "who is liverpool playing today?", the buffered request
called the tool, and the streamed one answered "I don't have access to
real-time data" and stopped. Same model, same question, same tools: the only
difference was `stream=True`, and a caller must not be able to tell the two
apart by which tools get called.

Prose that was streamed cannot be taken back, so the recheck's job here is to
end the turn with the call: the caller's loop then runs the tool and asks
again, exactly as it would have buffered.
"""

import json

from oragon import user
from oragon.local.client import LocalChatClient

MODEL = "qwen2.5-1.5b"

SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "parameters": {
            "type": "object",
            "required": ["q"],
            "properties": {"q": {"type": "string"}},
        },
    },
}


class _Engine:
    """Streams one reply as tokens, then the terminal event."""

    #: No socket: the model-name check that would ask a running engine which
    #: model it holds is skipped, as it is for any engine not yet started.
    socket_path = None

    def __init__(self, reply):
        self._reply = reply

    def stream(self, payload):
        for word in self._reply.split(" "):
            yield {"type": "token", "text": word + " "}
        yield {"type": "done", "text": self._reply, "finish_reason": "stop"}


def streamed(monkeypatch, first, recheck_reply, worthwhile=True):
    """Run one streamed request. Returns (text chunks, final response, rounds)."""
    chat = LocalChatClient(engine=_Engine(first))
    monkeypatch.setattr(chat, "_require_directives", lambda what: None)
    monkeypatch.setattr(chat, "_record", lambda **kw: None)
    monkeypatch.setattr(chat, "_judge_draft", lambda usage: None)
    monkeypatch.setattr(chat, "_recheck_worthwhile", lambda model: worthwhile)
    rounds = []

    def fake_generate(wire, context, settings, overflow, extra):
        rounds.append(list(wire))
        return {"text": recheck_reply, "finish_reason": "stop"}

    monkeypatch.setattr(chat, "_generate_with_overflow", fake_generate)
    return chat, rounds


def run(chat, messages):
    chunks, final = [], None
    for item in chat.generate(model=MODEL, messages=messages, tools=[SEARCH], stream=True):
        if isinstance(item, str):
            chunks.append(item)
        else:
            final = item
    return chunks, final


def test_a_streamed_refusal_becomes_the_call(monkeypatch):
    chat, rounds = streamed(
        monkeypatch,
        "I don't have access to real-time data.",
        '<tool_call>\n{"name": "search", "arguments": {"q": "liverpool"}}\n</tool_call>',
    )
    chunks, final = run(chat, [user("who is liverpool playing today?")])

    calls = final.choices[0].message.tool_calls
    assert calls and calls[0].function.name == "search"
    assert json.loads(calls[0].function.arguments) == {"q": "liverpool"}
    assert rounds and rounds[0][-1]["directive"] == {"kind": "tool_recheck"}
    # What was already streamed stays streamed; the call ends the turn.
    assert "".join(chunks).strip().startswith("I don't have access")


def test_a_streamed_answer_that_stands_is_left_alone(monkeypatch):
    chat, rounds = streamed(monkeypatch, "Paris is the capital of France.", "STAND")
    _, final = run(chat, [user("capital of France?")])

    assert not final.choices[0].message.tool_calls
    assert final.choices[0].message.content == "Paris is the capital of France."
    assert len(rounds) == 1


def test_a_model_measured_to_overcall_gets_no_recheck(monkeypatch):
    """The recheck is calibrated per model; streaming must respect that too."""
    chat, rounds = streamed(
        monkeypatch,
        "I don't have access to real-time data.",
        '<tool_call>\n{"name": "search", "arguments": {"q": "x"}}\n</tool_call>',
        worthwhile=False,
    )
    _, final = run(chat, [user("anything")])

    assert not final.choices[0].message.tool_calls
    assert rounds == []


def test_a_streamed_call_needs_no_recheck(monkeypatch):
    """The fast path stays fast: a reply that already calls is final."""
    chat, rounds = streamed(
        monkeypatch,
        '<tool_call>\n{"name": "search", "arguments": {"q": "x"}}\n</tool_call>',
        "STAND",
    )
    _, final = run(chat, [user("find x")])

    assert final.choices[0].message.tool_calls
    assert rounds == []


def test_the_recheck_never_promotes_a_call_already_answered(monkeypatch):
    """The repeat rule holds on this path as well, or a streamed loop runs
    the caller's function again for an answer it already has."""
    chat, _ = streamed(
        monkeypatch,
        "Let me check that again.",
        '<tool_call>\n{"name": "search", "arguments": {"q": "liverpool"}}\n</tool_call>',
    )
    history = [
        user("who is liverpool playing today?"),
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "search", "arguments": '{"q": "liverpool"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"opponent": "Arsenal"}'},
    ]
    _, final = run(chat, history)

    assert not final.choices[0].message.tool_calls


class _RoutedEngine(_Engine):
    """Streams a reply the engine's router sent down the answer path, as the
    engine wrapper hands it on: the route recorded on the terminal event."""

    def stream(self, payload):
        for event in super().stream(payload):
            if event["type"] == "done":
                event = dict(event, routed="answer")
            yield event


def test_a_streamed_reply_routed_to_answer_gets_no_recheck(monkeypatch):
    chat = LocalChatClient(engine=_RoutedEngine("I don't have access to that."))
    monkeypatch.setattr(chat, "_require_directives", lambda what: None)
    monkeypatch.setattr(chat, "_record", lambda **kw: None)
    monkeypatch.setattr(chat, "_judge_draft", lambda usage: None)
    monkeypatch.setattr(chat, "_recheck_worthwhile", lambda model: True)
    rounds = []
    monkeypatch.setattr(chat, "_generate_with_overflow", lambda *a, **k: rounds.append(a) or {"text": "STAND"})
    chunks = list(chat.generate(model=MODEL, messages=[user("hi")], tools=[SEARCH], stream=True))
    assert rounds == []
    assert not getattr(chunks[-1], "choices", [None])[0].message.tool_calls

