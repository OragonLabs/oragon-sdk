"""The `.act()` loop's handling of what a model actually sends.

No engine: `generate` is scripted, so these pin the loop's own behaviour:
what a tool function receives and what the model is told back.
"""

import asyncio
import json
from types import SimpleNamespace

from oragon._act import run_act, run_act_async


def _call(name, arguments):
    return SimpleNamespace(
        id=f"call-{name}", function=SimpleNamespace(name=name, arguments=json.dumps(arguments))
    )


def _response(calls=None, content="done"):
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(id=None, choices=[SimpleNamespace(message=message)])


def _scripted(*calls):
    """A generate that requests `calls` (one round), then answers."""
    rounds = iter([_response(list(calls)), _response()])
    return lambda **_: next(rounds)


def _run(generate, tools):
    seen = []
    run_act(generate, messages="q", tools=tools, on_tool=lambda *a: seen.append(a))
    return seen


def list_files() -> list:
    """List the files."""
    return ["a.txt"]


def read_file(filename: str, limit: int = 10) -> str:
    """Read one file."""
    return f"{filename}:{limit}"


def test_an_invented_argument_is_dropped_and_the_tool_still_runs():
    # The 1.5B model's actual failure: list_files(folder="notes").
    ((name, arguments, result),) = _run(_scripted(_call("list_files", {"folder": "notes"})), [list_files])
    assert (name, arguments, json.loads(result)) == ("list_files", {}, ["a.txt"])


def test_declared_arguments_survive_alongside_an_invented_one():
    ((_, arguments, result),) = _run(
        _scripted(_call("read_file", {"filename": "m.txt", "path": "x"})), [read_file]
    )
    assert arguments == {"filename": "m.txt"}
    assert result == "m.txt:10"


def test_a_missing_required_argument_names_what_the_tool_takes():
    ((_, _, result),) = _run(_scripted(_call("read_file", {"file": "m.txt"})), [read_file])
    error = json.loads(result)["error"]
    assert "filename" in error and "limit" in error
    assert "TypeError" not in error


def test_a_tool_taking_any_keywords_receives_everything():
    def search(**filters) -> dict:
        """Search."""
        return filters

    ((_, _, result),) = _run(_scripted(_call("search", {"tag": "x", "year": 2024})), [search])
    assert json.loads(result) == {"tag": "x", "year": 2024}


def test_the_async_loop_fits_arguments_the_same_way():
    async def alist_files() -> list:
        """List the files."""
        return ["a.txt"]

    rounds = iter([_response([_call("alist_files", {"folder": "notes"})]), _response()])

    async def generate(**_):
        return next(rounds)

    seen = []
    asyncio.run(
        run_act_async(generate, messages="q", tools=[alist_files], on_tool=lambda *a: seen.append(a))
    )
    assert [(n, a, json.loads(r)) for n, a, r in seen] == [("alist_files", {}, ["a.txt"])]


def test_the_final_answer_joins_the_callers_transcript():
    # The README's promise: a clarifying question is in the list, so the
    # user's reply appended after it continues the same conversation.
    history = [{"role": "user", "content": "Book me a flight"}]
    run_act(_scripted(_call("list_files", {})), messages=history, tools=[list_files])
    assert len(history) == 4  # user, tool request, tool result, answer
    assert history[-1].content == "done"


def test_an_answer_without_tools_joins_the_transcript_too():
    history = [{"role": "user", "content": "hi"}]
    run_act(lambda **_: _response(), messages=history, tools=[list_files])
    assert len(history) == 2 and history[-1].content == "done"
