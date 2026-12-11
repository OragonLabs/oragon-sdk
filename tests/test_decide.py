"""The SDK-side `response_format`s: choice decisions and JSON extraction.

These tests need no engine and no model: the format bargain (instruct, cap,
parse) is deterministic Python, so it is tested as such. The one seam with the
engine, `generate`, is a stub that records what it was asked and answers
with a canned completion.
"""

import pytest

from oragon import _decide
from oragon.schema.chatresponse import ChatCompletionResponse
from oragon.types.settings import Settings
from oragon.utils.message_utils import user


def _completion(text, finish="stop"):
    return ChatCompletionResponse.from_json(
        {
            "data": {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "stub",
                "choices": [
                    {"message": {"role": "assistant", "content": text}, "finish_reason": finish, "index": 0}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        }
    )


def _stub(*texts):
    """A generate() that answers `texts` in order (last one repeats) and
    records its keyword arguments. A (text, finish_reason) pair sets how
    that reply ended."""
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        answer = texts[min(len(calls) - 1, len(texts) - 1)]
        return _completion(*answer) if isinstance(answer, tuple) else _completion(answer)

    generate.calls = calls
    return generate


def _decision(text, **kwargs):
    generate = _stub(text)
    decision = _decide.run(
        generate,
        model="stub",
        messages=[user("A or B?")],
        choices=kwargs.pop("choices", ("SAME", "DIFFERENT")),
        **kwargs,
    )
    return decision, generate.calls[0]


# --- parsing -----------------------------------------------------------------

def test_verdict_first_reply_parses():
    decision, _ = _decision("SAME: Jim is a nickname for James.")
    assert decision.matched
    assert decision.choice == "SAME"
    assert decision.reason == "Jim is a nickname for James."


def test_verdict_alone_parses_with_empty_reason():
    decision, _ = _decision("DIFFERENT")
    assert decision.choice == "DIFFERENT"
    assert decision.reason == ""


def test_case_is_normalised_to_the_callers_spelling():
    decision, _ = _decision("same, obviously", choices=("Same", "Different"))
    assert decision.choice == "Same"


def test_first_label_wins_when_the_reply_mentions_both():
    decision, _ = _decision("SAME: not DIFFERENT here.")
    assert decision.choice == "SAME"


def test_longer_label_is_not_eaten_by_its_substring():
    decision, _ = _decision("NOT SAME: surnames differ", choices=("SAME", "NOT SAME"))
    assert decision.choice == "NOT SAME"


def test_label_inside_a_word_does_not_match():
    decision, _ = _decision("Sameness is unclear", choices=("SAME", "DIFFERENT"))
    assert not decision.matched


def test_labelless_prose_gets_one_recovery_round():
    """Caught live: 'which is before noon' answered the question without ever
    writing YES or NO. The SDK asks once more for the bare label."""
    generate = _stub("The meeting ended at 11:25, which is before noon.", "YES")
    decision = _decide.run(
        generate, model="stub", messages=[user("Before noon?")], choices=("YES", "NO")
    )
    assert decision.matched
    assert decision.choice == "YES"
    assert "before noon" in decision.reason  # the prose became the reason
    assert len(generate.calls) == 2
    assert generate.calls[1]["settings"].max_tokens == 8  # recovery is cheap
    # the re-ask is an intent, not words; the engine renders it
    assert generate.calls[1]["messages"][-1]["directive"]["kind"] == "choice_strict"


def test_unparseable_reply_reports_itself_after_recovery_fails():
    generate = _stub("I cannot tell.", "Still cannot tell.")
    decision = _decide.run(
        generate, model="stub", messages=[user("A or B?")], choices=("SAME", "DIFFERENT")
    )
    assert not decision.matched
    assert decision.choice is None
    assert decision.text == "I cannot tell."
    assert len(generate.calls) == 2


# --- what generate() is asked ------------------------------------------------

def test_the_directive_names_every_label_and_no_wording():
    """The SDK sends the intent; the words are the engine's. Nothing that
    reads like an instruction may appear in what generate() was asked."""
    _, asked = _decision("SAME")
    assert asked["directive"]["kind"] == "choice"
    assert asked["directive"]["labels"] == ["SAME", "DIFFERENT"]


def test_caller_context_passes_through_untouched():
    """The caller's own context is theirs; the instruction no longer rides
    inside it: the engine folds its rendered text in after."""
    _, asked = _decision("SAME", context="Judge strictly.")
    assert asked["context"] == "Judge strictly."


def test_default_settings_are_greedy_and_capped():
    _, asked = _decision("SAME")
    assert asked["settings"].temperature == 0.0
    assert asked["settings"].max_tokens == _decide._DEFAULT_MAX_TOKENS


def test_caller_settings_win_but_the_cap_fills_in():
    _, asked = _decision("SAME", settings=Settings(temperature=0.7))
    assert asked["settings"].temperature == 0.7
    assert asked["settings"].max_tokens == _decide._DEFAULT_MAX_TOKENS


def test_caller_max_tokens_is_not_overridden():
    _, asked = _decision("SAME", settings=Settings(max_tokens=100))
    assert asked["settings"].max_tokens == 100


def test_the_rounds_the_sdk_adds_keep_their_own_budget():
    """A budget the caller named is for their round. The recovery re-ask wants
    eight tokens and the re-check a sentence; inheriting 4000 would buy
    nothing but latency."""
    generate = _stub("I cannot tell.", "SAME")
    _decide.run(
        generate, model="stub", messages=[user("A or B?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(max_tokens=4000),
    )
    assert generate.calls[0]["settings"].max_tokens == 4000
    assert generate.calls[1]["settings"].max_tokens == 8

    generate = _stub("SAME: a reason.", "Checked.\nVERDICT: SAME")
    _decide.run(
        generate, model="stub", messages=[user("A or B?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(max_tokens=4000, thinking=True),
    )
    assert generate.calls[1]["settings"].max_tokens == _decide._THINKING_MAX_TOKENS


# --- refusals ----------------------------------------------------------------

def test_fewer_than_two_choices_is_refused():
    with pytest.raises(ValueError):
        _decision("SAME", choices=("SAME",))


def test_case_colliding_choices_are_refused():
    with pytest.raises(ValueError):
        _decision("SAME", choices=("same", "SAME"))


def test_empty_choice_is_refused():
    with pytest.raises(ValueError):
        _decision("SAME", choices=("SAME", "  "))


# --- response_format routing -------------------------------------------------

def test_choice_format_is_recognised():
    labels, want_reason, descriptions = _decide.parse_choice_format(
        {"type": "choice", "choices": ["SAME", "DIFFERENT"], "reason": False}
    )
    assert labels == ("SAME", "DIFFERENT")
    assert want_reason is False
    assert descriptions is None


def test_choices_as_a_mapping_carry_descriptions():
    """A label may explain when it applies. Bare labels invite surface
    matching: a ticket suite sent everything containing "card" to card_lost
    until the labels said what they were for: so the mapping form exists,
    and the label order is the mapping's order."""
    labels, want_reason, descriptions = _decide.parse_choice_format(
        {"type": "choice", "choices": {
            "fraud_report": "activity the customer did not authorise",
            "card_lost": "the physical card is gone and needs blocking",
        }}
    )
    assert labels == ("fraud_report", "card_lost")
    assert want_reason is True
    assert descriptions == {
        "fraud_report": "activity the customer did not authorise",
        "card_lost": "the physical card is gone and needs blocking",
    }


# --- thinking mode (Settings(thinking=True): answer, then re-check) ----------

def test_thinking_mode_asks_the_model_to_check_its_own_answer():
    """Round one is the ordinary verdict-first round, unchanged. Round two
    hands the model its own reply and a re-check directive."""
    generate = _stub("SAME: Kate is short for Katherine.",
                     "Katherine and Kate are the same name.\nVERDICT: SAME")
    decision = _decide.run(
        generate, model="stub", messages=[user("Same person?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(thinking=True),
    )
    assert decision.choice == "SAME"
    assert len(generate.calls) == 2
    assert generate.calls[0]["directive"] == {
        "kind": "choice", "labels": ["SAME", "DIFFERENT"], "reason": True,
    }
    assert generate.calls[1]["messages"][-1]["directive"]["kind"] == "choice_recheck"
    assert generate.calls[1]["settings"].max_tokens == _decide._THINKING_MAX_TOKENS


def test_thinking_mode_takes_the_revised_verdict():
    generate = _stub("SAME: same surname.",
                     "The surnames match but Tony and Robert are different "
                     "first names.\nVERDICT: DIFFERENT")
    decision = _decide.run(
        generate, model="stub", messages=[user("Same person?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(thinking=True),
    )
    assert decision.choice == "DIFFERENT"
    assert decision.reason == (
        "The surnames match but Tony and Robert are different first names."
    )
    # Both rounds are kept verbatim: the answer that was revised is part of
    # the record, not something the SDK quietly drops.
    assert decision.text.startswith("SAME: same surname.\n")


def test_thinking_mode_reads_an_inline_verdict_marker():
    """Told to end on a "VERDICT:" line, a small model routinely writes
    "Therefore the verdict is: X" mid-sentence instead. That is still a
    declared verdict, and the reason is the sentence before it."""
    generate = _stub("SAME",
                     "They share a surname but the first names differ. "
                     "Therefore, the verdict is: DIFFERENT")
    decision = _decide.run(
        generate, model="stub", messages=[user("Same person?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(thinking=True),
    )
    assert decision.choice == "DIFFERENT"
    assert decision.reason == "They share a surname but the first names differ."


def test_a_recheck_that_declares_nothing_leaves_the_answer_alone():
    """The floor of the mode: every label is also an ordinary English word, so
    "are the same person" in prose is not a verdict. Undeclared means the
    first answer stands: thinking mode can never score below the plain one."""
    generate = _stub("DIFFERENT: different first names.",
                     "Yes, Daniel Adama and Danielle Adams are the same person.")
    decision = _decide.run(
        generate, model="stub", messages=[user("Same person?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(thinking=True),
    )
    assert decision.choice == "DIFFERENT"
    assert decision.reason == "different first names."
    assert decision.text == "DIFFERENT: different first names."


def test_a_recheck_cut_off_before_its_verdict_is_asked_for_it():
    """The check reasoned its way to the other answer and ran out of tokens on
    "the final line is:". Its reasoning is the point of the round, so one
    short round asks for the verdict it was about to write."""
    generate = _stub(
        "YES: the customer is asking for a refund.",
        ("The customer is expressing satisfaction, not asking for a refund. "
         "Therefore, the final line is:", "length"),
        "NO",
    )
    decision = _decide.run(
        generate, model="stub", messages=[user("Asking for a refund?")],
        choices=("YES", "NO"), settings=Settings(thinking=True),
    )
    assert decision.choice == "NO"
    assert decision.reason.startswith("The customer is expressing satisfaction")
    assert len(generate.calls) == 3
    last = generate.calls[2]
    assert last["messages"][-1]["directive"]["kind"] == "choice_strict"
    assert last["messages"][-2].content.endswith("the final line is:")
    assert last["settings"].max_tokens == 8
    assert last["directive"]["reason"] is False


def test_a_cut_off_recheck_that_still_names_no_label_leaves_the_answer_alone():
    generate = _stub("YES", ("Let me think about this carefully", "length"), "I am not sure.")
    decision = _decide.run(
        generate, model="stub", messages=[user("Asking for a refund?")],
        choices=("YES", "NO"), settings=Settings(thinking=True),
    )
    assert decision.choice == "YES"
    assert decision.text == "YES"


def test_the_strict_round_keeps_the_label_descriptions():
    generate = _stub("I cannot tell.", "BILLING")
    _decide.run(
        generate, model="stub", messages=[user("Which team?")],
        choices=("BILLING", "OTHER"), descriptions={"BILLING": "payments"},
    )
    assert generate.calls[1]["directive"] == {
        "kind": "choice", "labels": ["BILLING", "OTHER"], "reason": False,
        "descriptions": {"BILLING": "payments"},
    }


def test_thinking_does_not_run_a_recheck_on_an_unparseable_answer():
    """Nothing to check: the strict recovery round settles it instead."""
    generate = _stub("I cannot tell.", "SAME")
    decision = _decide.run(
        generate, model="stub", messages=[user("Same person?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(thinking=True),
    )
    assert decision.choice == "SAME"
    assert len(generate.calls) == 2
    assert generate.calls[1]["messages"][-1]["directive"]["kind"] == "choice_strict"


def test_thinking_never_reaches_the_engine_as_a_setting():
    """`thinking` is this module's flag. Downstream it means "let a free-form
    reply reason natively", which on a capped decision round would spend the
    whole budget before the verdict."""
    generate = _stub("SAME", "Still SAME.\nVERDICT: SAME")
    _decide.run(
        generate, model="stub", messages=[user("Same person?")],
        choices=("SAME", "DIFFERENT"), settings=Settings(thinking=True, temperature=0.0),
    )
    for call in generate.calls:
        assert call["settings"].thinking is None
        assert call["settings"].temperature == 0.0


def test_thinking_stays_off_the_wire():
    """The engine must never see the thinking flag: it is SDK-side only."""
    from oragon.local.client import _WIRE_SETTINGS

    assert "thinking" not in _WIRE_SETTINGS


def test_other_formats_are_not_this_modules_business():
    assert _decide.parse_choice_format({"type": "json_object"}) is None
    assert _decide.parse_json_format({"type": "choice", "choices": ["A", "B"]}) is None
    assert _decide.parse_json_format({"type": "text"}) is None


def test_json_object_means_any_object():
    assert _decide.parse_json_format({"type": "json_object"}) == {}


def test_json_schema_is_unwrapped_from_either_nesting():
    schema = {"type": "object", "required": ["x"]}
    assert _decide.parse_json_format({"type": "json_schema", "schema": schema}) == schema
    assert (
        _decide.parse_json_format({"type": "json_schema", "json_schema": {"schema": schema}})
        == schema
    )


# --- JSON extraction: data out, or ExtractionError: never plumbing ----------

SCHEMA = {
    "type": "object",
    "required": ["same_person"],
    "properties": {"same_person": {"type": "boolean"}, "confidence": {"type": "number"}},
}


def _extraction(*texts, schema=SCHEMA, **kwargs):
    generate = _stub(*texts)
    data = _decide.run_json(
        generate, model="stub", messages=[user("Judge.")], schema=schema, **kwargs
    )
    return data, generate


def test_clean_json_returns_the_data_itself():
    data, generate = _extraction('{"same_person": true, "confidence": 0.9}')
    assert data == {"same_person": True, "confidence": 0.9}
    assert len(generate.calls) == 1  # no retry needed


def test_json_is_dug_out_of_prose_and_fences():
    data, _ = _extraction('Sure! ```json\n{"same_person": false}\n``` Hope that helps.')
    assert data == {"same_person": False}


def test_invalid_reply_gets_one_corrective_retry():
    data, generate = _extraction('{"confidence": 0.5}', '{"same_person": true}')
    assert data == {"same_person": True}
    assert len(generate.calls) == 2
    # the retry carries the exact validation failure as a directive: the
    # wording around it is rendered engine-side
    retry_turn = generate.calls[1]["messages"][-1]
    assert retry_turn["directive"]["kind"] == "json_retry"
    assert any("same_person" in e for e in retry_turn["directive"]["errors"])


def test_still_invalid_after_retry_raises_not_returns():
    with pytest.raises(_decide.ExtractionError) as caught:
        _extraction('{"same_person": "yes"}')
    assert any("boolean" in e for e in caught.value.errors)
    assert caught.value.text == '{"same_person": "yes"}'


def test_no_json_at_all_raises_with_its_own_error():
    with pytest.raises(_decide.ExtractionError) as caught:
        _extraction("I cannot answer that.")
    assert caught.value.errors == ("no JSON in the reply",)


# --- top-level arrays (a list-of-rows contract) ------------------------------

ROWS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "bkid": {"type": "string"},
            "gl_ids": {"type": "array", "items": {"type": "string"}},
            "score": {"type": "number"},
        },
        "required": ["bkid", "gl_ids", "score"],
    },
}


def test_array_schema_returns_the_rows():
    data, generate = _extraction(
        '[{"bkid": "b1", "gl_ids": ["g1", "g2"], "score": 0.9},'
        ' {"bkid": "b2", "gl_ids": [], "score": 0.4}]',
        schema=ROWS_SCHEMA,
    )
    assert len(data) == 2
    assert data[0]["gl_ids"] == ["g1", "g2"]
    # the directive carries the schema; its type tells the engine the shape
    assert generate.calls[0]["directive"]["schema"]["type"] == "array"


def test_array_schema_names_the_bad_row_in_the_error():
    with pytest.raises(_decide.ExtractionError) as caught:
        _extraction(
            '[{"bkid": "b1", "gl_ids": ["g1"], "score": 0.9}, {"bkid": "b2", "score": "high"}]',
            schema=ROWS_SCHEMA,
        )
    assert any("[1]" in e and "gl_ids" in e for e in caught.value.errors)
    assert any("[1]" in e and "score" in e for e in caught.value.errors)


def test_object_where_array_expected_is_reported():
    with pytest.raises(_decide.ExtractionError) as caught:
        _extraction('{"bkid": "b1"}', schema=ROWS_SCHEMA)
    assert caught.value.errors == ("top level is not an array",)


def test_schema_travels_in_the_directive_not_the_messages():
    _, generate = _extraction('{"same_person": true}')
    asked = generate.calls[0]
    assert "same_person" in asked["directive"]["schema"]["required"]
    assert len(asked["messages"]) == 1  # caller's messages untouched


def test_json_settings_default_greedy_but_uncapped():
    _, generate = _extraction('{"same_person": true}')
    assert generate.calls[0]["settings"].temperature == 0.0
    assert generate.calls[0]["settings"].max_tokens is None
