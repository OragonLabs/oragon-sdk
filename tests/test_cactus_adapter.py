"""The Cactus adapter, against a stand-in `cactus` module.

The stand-in has the shape of the Apache-2.0 `cactus-compute` package's
Python API (4.x): `cactus.Cactus(tools=..., system=..., weights=...,
generation=...)` with `complete(text, max_new_tokens)` returning a result
dict (`type`, `function_calls`, `suppressed_calls`, `reasoning`,
`confidence`, `success`, `error`, `error_code`, `validation`), `reset()`
and `close()`. No model is loaded and nothing is downloaded.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pytest

from oragon import user
from oragon._decide import ExtractionError
from oragon.local.errors import FeatureUnsupportedError, TruncatedError

ROOT = Path(__file__).resolve().parent.parent
TOOLS = [{"type": "function", "function": {
    "name": "set_lights", "description": "Set the lights in a room.",
    "parameters": {"type": "object", "properties": {"room": {"type": "string"}, "brightness": {"type": "integer"}},
                   "required": ["room"]}}}]
SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}, "required": ["total"]}


class FakeAgent:
    made = []

    def __init__(self, tools=None, system=None, weights=None, generation=None, **extra):
        self.tools, self.system, self.weights, self.generation = tools, system, weights, generation
        self.sent = []
        self.resets = 0
        self.closed = False
        self.script = FakeAgent.script
        FakeAgent.made.append(self)

    def complete(self, text="", max_new_tokens=512):
        self.sent.append((text, max_new_tokens))
        return self.script.pop(0)

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


def envelope(calls=(), kind=None, **extra):
    return {"type": kind or ("call" if calls else "respond"), "success": True, "error": None, "error_code": None,
            "function_calls": [{"name": n, "arguments": a} for n, a in calls], "suppressed_calls": [],
            "reasoning": None, "confidence": 0.9, **extra}


@pytest.fixture
def cactus(monkeypatch):
    module = types.ModuleType("cactus")
    module.Cactus = FakeAgent
    FakeAgent.made = []
    FakeAgent.script = []
    monkeypatch.setitem(sys.modules, "cactus", module)
    monkeypatch.delenv("CACTUS_TELEMETRY", raising=False)
    from oragon.integrations import cactus as adapter
    return adapter


def test_telemetry_is_off_for_the_process_by_default(cactus, monkeypatch):
    import os

    cactus.CactusChat()
    assert os.environ["CACTUS_TELEMETRY"] == "0"


def test_telemetry_can_be_left_on(cactus, monkeypatch):
    import os

    monkeypatch.setenv("CACTUS_TELEMETRY", "1")
    cactus.CactusChat(telemetry=True)
    assert os.environ["CACTUS_TELEMETRY"] == "1"


def test_tool_calls_come_back_in_the_usual_shape(cactus):
    FakeAgent.script = [envelope([("set_lights", {"room": "living room", "brightness": 30})],
                                 reasoning="'dim' -> brightness 30")]
    chat = cactus.CactusChat(system="locale: en-NG")
    reply = chat.generate(messages=[user("Dim the living room")], tools=TOOLS, settings={"max_tokens": 64})
    message = reply.choices[0].message
    assert message.tool_calls[0].function.name == "set_lights"
    assert json.loads(message.tool_calls[0].function.arguments) == {"room": "living room", "brightness": 30}
    assert message.reasoning == "'dim' -> brightness 30"
    assert reply.choices[0].finish_reason == "tool_calls"
    agent = FakeAgent.made[0]
    assert agent.tools == [{"name": "set_lights", "description": "Set the lights in a room.",
                            "parameters": TOOLS[0]["function"]["parameters"]}]
    assert agent.system == "locale: en-NG"
    assert agent.sent == [("Dim the living room", 64)]


def test_a_call_to_an_undeclared_tool_is_dropped(cactus):
    FakeAgent.script = [envelope([("delete_everything", {})])]
    reply = cactus.CactusChat().generate(messages=[user("x")], tools=TOOLS)
    assert not reply.choices[0].message.tool_calls


def test_the_tool_loop_sends_results_back_in_call_order(cactus):
    FakeAgent.script = [
        envelope([("add", {"a": 2, "b": 3})]),
        envelope([], kind="respond"),
    ]

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    final = cactus.CactusChat().act(messages="what is 2+3?", tools=[add])
    agent = FakeAgent.made[0]
    assert agent.sent[0][0] == "what is 2+3?"
    assert json.loads(agent.sent[1][0]) == [5]
    assert agent.resets == 1  # only before the question, not between turns
    assert final.choices[0].message.tool_calls is None


def test_a_new_question_starts_a_fresh_conversation(cactus):
    FakeAgent.script = [envelope([("set_lights", {"room": "a"})]), envelope([("set_lights", {"room": "b"})])]
    chat = cactus.CactusChat()
    chat.generate(messages=[user("first")], tools=TOOLS)
    chat.generate(messages=[user("second")], tools=TOOLS)
    agent = FakeAgent.made[0]
    assert agent.resets == 2 and [t for t, _ in agent.sent] == ["first", "second"]
    assert len(FakeAgent.made) == 1  # same tools, same agent


def test_checked_json_rides_one_declared_tool(cactus):
    FakeAgent.script = [envelope([("submit_answer", {"total": 7})])]
    data = cactus.CactusChat().generate(messages=[user("total of 3 and 4")], response_schema=SCHEMA)
    assert data == {"total": 7}
    assert FakeAgent.made[0].tools[0]["name"] == "submit_answer"
    assert FakeAgent.made[0].tools[0]["parameters"] == SCHEMA


def test_checked_json_retries_once_with_the_same_question(cactus):
    FakeAgent.script = [envelope([("submit_answer", {"amount": 7})]), envelope([("submit_answer", {"total": 7})])]
    data = cactus.CactusChat().generate(messages=[user("total?")], response_schema=SCHEMA)
    assert data == {"total": 7}
    assert [t for t, _ in FakeAgent.made[0].sent] == ["total?", "total?"]


def test_checked_json_that_never_fits_raises(cactus):
    FakeAgent.script = [envelope([]), envelope([])]
    with pytest.raises(ExtractionError):
        cactus.CactusChat().generate(messages=[user("total?")], response_schema=SCHEMA)


def test_a_withheld_call_still_carries_the_document(cactus):
    FakeAgent.script = [envelope([], suppressed_calls=[{"name": "submit_answer", "arguments": {"total": 2}}])]
    assert cactus.CactusChat().generate(messages=[user("x")], response_schema=SCHEMA) == {"total": 2}


def test_values_the_input_never_states_are_refused_unless_strict_is_off(cactus):
    flagged = envelope([("submit_answer", {"total": 9})], validation={"ungrounded": ["submit_answer.total"]})
    FakeAgent.script = [dict(flagged)]
    with pytest.raises(ExtractionError):
        cactus.CactusChat().generate(messages=[user("x")], response_schema=SCHEMA)
    FakeAgent.script = [dict(flagged)]
    assert cactus.CactusChat(strict=False).generate(messages=[user("x")], response_schema=SCHEMA) == {"total": 9}


def test_a_cut_document_is_reported_not_retried(cactus):
    FakeAgent.script = [envelope([], success=False, error_code="truncated", error="ran out")]
    with pytest.raises(TruncatedError):
        cactus.CactusChat().generate(messages=[user("x")], response_schema=SCHEMA)
    assert len(FakeAgent.made[0].sent) == 1


def test_pydantic_classes_come_back_as_instances(cactus):
    pydantic = pytest.importorskip("pydantic")

    class Invoice(pydantic.BaseModel):
        total: float

    FakeAgent.script = [envelope([("submit_answer", {"total": 12.5})])]
    invoice = cactus.CactusChat().generate(messages=[user("x")], response_schema=Invoice)
    assert isinstance(invoice, Invoice) and invoice.total == 12.5


def test_a_list_schema_is_carried_and_unwrapped(cactus):
    schema = {"type": "array", "items": {"type": "string"}}
    FakeAgent.script = [envelope([("submit_answer", {"value": ["a", "b"]})])]
    assert cactus.CactusChat().generate(messages=[user("x")], response_schema=schema) == ["a", "b"]


def test_free_text_and_labels_are_not_offered(cactus):
    chat = cactus.CactusChat()
    with pytest.raises(FeatureUnsupportedError):
        chat.generate(messages=[user("hello")])
    with pytest.raises(FeatureUnsupportedError):
        chat.generate(messages=[user("x")], response_format={"type": "choice", "choices": ["A", "B"]})
    assert FakeAgent.made == []


def test_a_failed_turn_is_a_typed_error(cactus):
    from oragon.local.errors import LocalEngineError

    FakeAgent.script = [envelope([], success=False, error="engine fault")]
    with pytest.raises(LocalEngineError, match="engine fault"):
        cactus.CactusChat().generate(messages=[user("x")], tools=TOOLS)
    FakeAgent.script = ["not a dict"]
    with pytest.raises(LocalEngineError):
        cactus.CactusChat().generate(messages=[user("x")], tools=TOOLS)


def test_stream_gives_the_result_as_its_one_item(cactus):
    FakeAgent.script = [envelope([("submit_answer", {"total": 1})])]
    items = list(cactus.CactusChat().generate(messages=[user("x")], response_schema=SCHEMA, stream=True))
    assert items == [{"total": 1}]


def test_agents_are_bounded_and_closed(cactus):
    chat = cactus.CactusChat()
    for i in range(6):
        FakeAgent.script = [envelope([])]
        tools = [{"type": "function", "function": {"name": f"tool_{i}", "parameters": {"type": "object"}}}]
        chat.generate(messages=[user("x")], tools=tools)
    assert sum(not a.closed for a in FakeAgent.made) == 4
    chat.close()
    assert all(a.closed for a in FakeAgent.made)


def test_missing_package_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "cactus", None)
    from oragon.integrations.cactus import CactusChat

    with pytest.raises(ImportError, match=re.escape('oragon[cactus]')):
        CactusChat()


def test_the_extra_depends_only_on_the_apache_package():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if "cactus" not in text:
        pytest.skip("this checkout's pyproject.toml has no cactus extra")
    # Either spelling: Poetry extras here, `cactus-compute>=4,<5` in the public repo.
    assert re.search(r'^cactus\s*=\s*\["cactus-compute[^"]*"\]', text, re.M)
    assert "cactus-engine" not in re.sub(r"#.*", "", text)
