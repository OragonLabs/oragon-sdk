"""A model that asks for the same call twice must not make it happen twice.

Measured on qwen2.5-1.5b with one weather tool: six identical calls before it
answered. Wasted work is the least of it: the sixth call of `send_email`
sends a sixth email, and that is the caller's user receiving it.

So `act()` answers a repeat from the first result without entering the
caller's function again, and a round in which nothing new was learned ends the
loop rather than spending the budget asking the same question of the same
facts.
"""

import json
import typing

from oragon._act import run_act


class _Function:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name: str, arguments: typing.Dict[str, typing.Any], id: str = "c1"):
        self.id = id
        self.type = "function"
        self.function = _Function(name, json.dumps(arguments))


class _Message:
    def __init__(self, tool_calls=None, content=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls


class _Response:
    def __init__(self, message):
        self.choices = [type("Choice", (), {"message": message, "finish_reason": "stop"})()]
        self.usage = None


def scripted(*replies):
    """A `generate` that returns these replies in order, then an answer.

    Records the `tool_choice` of every call, so a test can see the final
    tool-free round the loop makes when it stops.
    """
    seen: typing.List[str] = []
    remaining = list(replies)

    def generate(**kwargs):
        seen.append(kwargs.get("tool_choice"))
        if remaining:
            return _Response(remaining.pop(0))
        return _Response(_Message(content="done"))

    generate.seen = seen  # type: ignore[attr-defined]
    return generate


def test_a_repeated_call_runs_the_function_once():
    runs = []

    def get_weather(city: str) -> dict:
        """Current weather for a city."""
        runs.append(city)
        return {"city": city, "temp_c": 31}

    asked_again = [_Message([_Call("get_weather", {"city": "Lagos"})]) for _ in range(4)]
    run_act(scripted(*asked_again), messages="weather in Lagos?", tools=[get_weather])

    assert runs == ["Lagos"], "the tool ran more than once for one set of arguments"


def test_a_repeat_still_gets_the_result_back():
    """The model is answered, not ignored: it sees the first result again."""

    def get_weather(city: str) -> dict:
        """Current weather for a city."""
        return {"city": city, "temp_c": 31}

    history: typing.List[typing.Any] = []
    run_act(
        scripted(_Message([_Call("get_weather", {"city": "Lagos"})]),
                 _Message([_Call("get_weather", {"city": "Lagos"})])),
        messages=history,
        tools=[get_weather],
    )
    results = [m for m in history if getattr(m, "role", None) == "tool"]
    assert len(results) == 2, "both rounds must be answered, repeat included"
    assert all("31" in str(getattr(m, "content", "")) for m in results)


def test_different_arguments_are_not_a_repeat():
    runs = []

    def get_weather(city: str) -> dict:
        """Current weather for a city."""
        runs.append(city)
        return {"city": city, "temp_c": 31}

    run_act(
        scripted(_Message([_Call("get_weather", {"city": "Lagos"})]),
                 _Message([_Call("get_weather", {"city": "Abuja"})])),
        messages="compare them",
        tools=[get_weather],
    )
    assert runs == ["Lagos", "Abuja"]


def test_a_round_that_learns_nothing_ends_the_loop():
    """Rather than spending every round re-asking with the same facts."""

    def get_weather(city: str) -> dict:
        """Current weather for a city."""
        return {"city": city, "temp_c": 31}

    generate = scripted(*[_Message([_Call("get_weather", {"city": "Lagos"})]) for _ in range(8)])
    run_act(generate, messages="weather?", tools=[get_weather], max_rounds=8)

    # Two rounds of calls (the first, then the repeat that stops it), and the
    # tool-free round that produces the answer.
    assert generate.seen == ["auto", "auto", "none"]


def test_a_side_effect_cannot_be_repeated():
    """The case this exists for: one request, one email."""
    sent = []

    def send_email(to: str, subject: str) -> dict:
        """Send an email."""
        sent.append(to)
        return {"error": "the mail server refused the connection"}

    call = _Call("send_email", {"to": "ada@example.com", "subject": "hi"})
    run_act(
        scripted(*[_Message([call]) for _ in range(5)]),
        messages="email ada",
        tools=[send_email],
    )
    assert sent == ["ada@example.com"]


def test_arguments_in_a_different_order_are_the_same_call():
    """A model rewriting its own JSON must not defeat the check."""
    runs = []

    def send_email(to: str, subject: str) -> dict:
        """Send an email."""
        runs.append(to)
        return {"ok": True}

    first = _Call("send_email", {"to": "ada@example.com", "subject": "hi"})
    second = _Call("send_email", {"subject": "hi", "to": "ada@example.com"})
    run_act(
        scripted(_Message([first]), _Message([second])),
        messages="email ada",
        tools=[send_email],
    )
    assert runs == ["ada@example.com"]
