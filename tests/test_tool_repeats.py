"""A call already answered this turn is never asked for again.

Measured on qwen2.5-1.5b with one weather tool and a loop written as the
documentation shows: the same `get_weather` call five times over, and the loop
never settling. The caller's function runs every one of those times, so the
same pattern with `send_email` sends five emails.

Two places in one request can produce that repeat, and both are covered here:
the model asking again directly, and the route-recheck round reading a prose
reply as the call the model already made.

The window is one exchange. After the user speaks again, the same call is
ordinary: asking the time twice in a conversation, or re-checking a status
that moves: and nothing here interferes with it.
"""

import json

from oragon.local.tools import answered_already, call_identity, unanswered


def assistant_call(name, arguments, call_id="c1"):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def result(call_id, payload):
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload)}


def call(name, arguments):
    return {
        "id": "new",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


WEATHER_TURN = [
    {"role": "user", "content": "What is the weather in Lagos?"},
    assistant_call("get_weather", {"city": "Lagos"}),
    result("c1", {"temp_c": 31}),
]


def test_a_call_with_its_result_counts_as_answered():
    assert answered_already(WEATHER_TURN) == {("get_weather", '{"city": "Lagos"}')}


def test_a_call_still_waiting_does_not_count():
    """It has been asked for, not answered; the result may yet arrive."""
    assert answered_already(WEATHER_TURN[:2]) == set()


def test_the_user_speaking_again_starts_a_new_exchange():
    later = [*WEATHER_TURN, {"role": "user", "content": "And now?"}]
    assert answered_already(later) == set()


def test_a_result_whose_id_does_not_match_still_counts():
    """Some callers write their own ids; with one call outstanding there is
    no ambiguity about what the result answers."""
    turn = [
        {"role": "user", "content": "weather?"},
        assistant_call("get_weather", {"city": "Lagos"}, call_id="abc"),
        result("something-else", {"temp_c": 31}),
    ]
    assert answered_already(turn) == {("get_weather", '{"city": "Lagos"}')}


def test_the_same_call_is_dropped():
    answered = answered_already(WEATHER_TURN)
    assert unanswered([call("get_weather", {"city": "Lagos"})], answered) == []


def test_a_different_city_is_not_a_repeat():
    answered = answered_already(WEATHER_TURN)
    fresh = call("get_weather", {"city": "Abuja"})
    assert unanswered([fresh], answered) == [fresh]


def test_a_different_tool_is_not_a_repeat():
    answered = answered_already(WEATHER_TURN)
    fresh = call("get_forecast", {"city": "Lagos"})
    assert unanswered([fresh], answered) == [fresh]


def test_rewriting_the_arguments_does_not_make_a_new_call():
    """Key order and spacing are the model's choice, not a different call."""
    turn = [
        {"role": "user", "content": "email ada"},
        assistant_call("send_email", {"to": "ada@example.com", "subject": "hi"}),
        result("c1", {"ok": True}),
    ]
    answered = answered_already(turn)
    reordered = call("send_email", {"subject": "hi", "to": "ada@example.com"})
    assert unanswered([reordered], answered) == []


def test_one_new_call_survives_beside_a_repeat():
    answered = answered_already(WEATHER_TURN)
    fresh = call("get_weather", {"city": "Jos"})
    kept = unanswered([call("get_weather", {"city": "Lagos"}), fresh], answered)
    assert kept == [fresh]


def test_nothing_answered_means_nothing_is_filtered():
    calls = [call("get_weather", {"city": "Lagos"})]
    assert unanswered(calls, set()) == calls


def test_arguments_that_are_not_json_have_no_identity():
    """Unreadable arguments are left to the parser's own refusal, not guessed."""
    assert call_identity("get_weather", "{city: Lagos") is None
    assert call_identity("get_weather", "[]") is None
    assert call_identity(None, "{}") is None
