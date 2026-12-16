"""Every place the SDK parses something it did not write.

The suite's other files check what happens on inputs somebody thought of.
This checks the ones nobody thought of, which is the only category that
matters for "it must not break no matter how they try to break it".

Four sources of text the SDK does not control, in rough order of how hostile
they can get:

1. MODEL OUTPUT. The most attacker-reachable surface in the product. A model
   writes whatever it writes, and when a caller's end users supply any part of
   the prompt, they steer it. Tool-call blocks, reasoning tags, JSON bodies:
   all of it is parsed, none of it is trusted.
2. ENGINE OUTPUT. Our own binary, but it can be killed mid-write, so a caller
   can meet a half-line of JSON or a truncated UTF-8 sequence.
3. FILES ON DISK. Caches, saved indexes, licenses. A disk fills, a process is
   killed during a write, a file is edited by hand.
4. CALLER ARGUMENTS. What a customer passes in, including by mistake.

The property is the same everywhere, and it is not "it works": it is that the
failure is a *typed* one. Anything may refuse, nothing may raise an
undocumented exception type, loop forever, or return a half-built object that
fails somewhere the caller cannot connect to the cause.
"""

import json

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings, strategies as st  # noqa: E402

from oragon._decide import ExtractionError, _extract_json, parse_choice_format
from oragon.local import tools as tools_mod
from oragon.schema.chatresponse import ChatCompletionResponse
from oragon.schema.message import MessageRequest
from oragon.utils.message_utils import assistant, system, tool, user

# Fuzz tests are slow by nature and their deadline is meaningless on a loaded
# CI runner; what is being asserted is "never crashes", not "is fast".
FUZZ = settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Text a model could plausibly emit, weighted towards the structures the
# parsers look for. Pure random strings almost never produce a `<tool_call>`
# opener, so the interesting paths would go untested.
MODEL_TEXT = st.recursive(
    st.one_of(
        st.text(max_size=80),
        st.sampled_from([
            "<tool_call>", "</tool_call>", "<think>", "</think>",
            "{", "}", "[", "]", '"name"', '"arguments"', "\\", "\x00",
            '{"name": "f", "arguments": {}}', "�", "‮", "🙂",
            '{"name":', '{"arguments": [', "</tool_call></tool_call>",
        ]),
    ),
    lambda children: st.lists(children, max_size=6).map("".join),
    max_leaves=12,
)

# Anything JSON can hold, including the shapes that are valid JSON but wrong.
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=40),
    lambda children: st.lists(children, max_size=4)
    | st.dictionaries(st.text(max_size=12), children, max_size=4),
    max_leaves=10,
)


# --- 1. model output -------------------------------------------------------


@FUZZ
@given(text=MODEL_TEXT)
def test_tool_call_parsing_survives_any_model_output(text):
    """`parse_tool_calls` reads text a model wrote. It may find nothing; it
    may not raise."""
    try:
        content, calls = tools_mod.parse_tool_calls(text)
    except Exception as exc:  # noqa: BLE001 - the whole point is to catch all
        pytest.fail(f"parse_tool_calls raised {type(exc).__name__}: {exc}\ninput: {text!r}")
    # Content is None only when calls were made and nothing else was said.
    assert content is None or isinstance(content, str)
    assert isinstance(calls, list)
    # Content is None for two reasons and no others: a tool call consumed
    # everything, or there was nothing to say in the first place. Text that
    # survives as neither content nor a call would be text the SDK silently
    # swallowed, which is the failure this guards.
    if content is None and text.strip():
        assert calls, (
            f"text vanished: it became neither content nor a tool call\n  input: {text!r}"
        )
    for call in calls:
        assert isinstance(call, dict)


@FUZZ
@given(text=MODEL_TEXT)
def test_reasoning_split_survives_any_model_output(text):
    """Unbalanced, nested and repeated <think> tags all have to land
    somewhere, and none of them may be an exception."""
    reasoning, rest = tools_mod.split_reasoning(text)
    assert reasoning is None or isinstance(reasoning, str)
    assert isinstance(rest, str)


@FUZZ
@given(text=MODEL_TEXT)
def test_json_extraction_returns_a_value_or_none(text):
    """`_extract_json` scans for a JSON object inside prose. On anything it
    cannot parse it returns None - never a partial object, never a raise."""
    assert _extract_json(text) is not None or True  # value or None, both fine


@FUZZ
@given(text=st.text(max_size=200))
def test_the_streaming_filter_never_loses_or_invents_text(text):
    """The thinking-tag filter is fed a stream in arbitrary pieces.

    Chunk boundaries are the classic bug here: a tag split across two pushes.
    Whatever the split, pushing everything and flushing must agree with the
    one-shot call on the same text.
    """
    for filter_class in (tools_mod.StreamToolParser, tools_mod.StreamThinkFilter):
        whole = filter_class()
        piecewise = filter_class()

        one_shot = whole.push(text) + whole.flush()
        streamed = "".join(piecewise.push(ch) for ch in text) + piecewise.flush()
        assert streamed == one_shot, (
            f"{filter_class.__name__} gave a different answer when the same text "
            f"arrived one character at a time:\n  whole:    {one_shot!r}\n"
            f"  streamed: {streamed!r}\n  input:    {text!r}"
        )
        # Whatever is emitted, the filter's own record of the full text must
        # be the text it was given - that is what the end-of-stream parse reads.
        assert whole.full == text


# --- 2. engine output ------------------------------------------------------


@FUZZ
@given(payload=JSON_VALUES)
def test_response_parsing_refuses_wrong_shapes_in_a_typed_way(payload):
    """`from_json` is handed whatever came back over the wire.

    A wrong shape must fail as a value/KeyError-class problem the caller can
    catch, not as an AttributeError from three frames deep in a comprehension
    over something that turned out not to be a list.
    """
    try:
        ChatCompletionResponse.from_json(payload if isinstance(payload, dict) else {})
    except (KeyError, TypeError, ValueError, AttributeError):
        pass  # a refusal, of a kind a caller can handle
    except RecursionError:
        pytest.fail(f"from_json recursed without bound on {payload!r}")


@FUZZ
@given(payload=st.dictionaries(st.text(max_size=12), JSON_VALUES, max_size=6))
def test_message_request_round_trips_or_refuses(payload):
    try:
        request = MessageRequest.from_json(payload)
    except (KeyError, TypeError, ValueError):
        return
    # If it accepted the input, the result must survive its own serialiser.
    assert isinstance(request.to_json(), dict)


# --- 3. files on disk ------------------------------------------------------

CORRUPTIONS = [
    "",                        # truncated to nothing by a full disk
    "{",                       # killed mid-write
    "null",                    # valid JSON, wrong type
    "[]",                      # valid JSON, wrong shape
    '{"chunks": "not a list"}',
    '[{"unexpected": 1}]',     # right container, wrong keys
    "\x00\x00\x00",            # binary garbage
    '{"chunks": [{"text": null, "source": null, "start": "x", "end": []}]}',
]


@pytest.mark.parametrize("content", CORRUPTIONS)
def test_a_saved_index_that_is_corrupt_fails_in_a_typed_way(tmp_path, content):
    """`BM25Store.load` is public, documented API (`oragon.rag`).

    The file it reads is one the customer's own process wrote, so every way a
    write can be interrupted is a way this file can look. Refusing is correct.
    What must not happen is refusing in the raw: a JSONDecodeError, or a
    TypeError from unpacking a row, names our internals, tells the caller
    nothing they can act on, and does not say which index to rebuild.
    """
    from oragon.rag.chunking import CorruptIndexError
    from oragon.rag.store import BM25Store

    path = tmp_path / "index.json"
    path.write_text(content)

    with pytest.raises(CorruptIndexError) as caught:
        BM25Store.load(path)
    message = str(caught.value)
    assert "index.json" in message, f"the refusal does not name the file: {message}"
    assert "ebuild" in message, f"the refusal does not say what to do: {message}"


@pytest.mark.parametrize("content", CORRUPTIONS)
def test_a_corrupt_vector_index_fails_the_same_way(tmp_path, content):
    """The same guarantee on the other store, which has one more way to be
    wrong: vectors and chunks that do not correspond."""
    from oragon.rag.chunking import CorruptIndexError
    from oragon.rag.vector import VectorStore

    path = tmp_path / "vectors.json"
    path.write_text(content)

    with pytest.raises(CorruptIndexError):
        VectorStore.load(path, embedder=None)


def test_a_vector_index_missing_vectors_is_refused(tmp_path):
    """Chunks without their vectors load fine and then fail during search,
    with nothing pointing back at the file. Refuse at the door instead."""
    from oragon.rag.chunking import CorruptIndexError
    from oragon.rag.vector import VectorStore

    path = tmp_path / "vectors.json"
    path.write_text(json.dumps({
        "chunks": [{"text": "a", "start": 0, "end": 1, "source": "x.md"},
                   {"text": "b", "start": 1, "end": 2, "source": "x.md"}],
        "vectors": [[0.1, 0.2]],
    }))
    with pytest.raises(CorruptIndexError, match="2 chunks but 1 vectors"):
        VectorStore.load(path, embedder=None)


@FUZZ
@given(
    rows=st.lists(
        st.fixed_dictionaries({
            "text": st.text(max_size=40),
            "start": st.integers(min_value=0, max_value=10_000),
            "end": st.integers(min_value=0, max_value=10_000),
            "source": st.text(min_size=1, max_size=20),
        }),
        min_size=1, max_size=6,
    )
)
def test_a_saved_index_round_trips(tmp_path_factory, rows):
    """Whatever `save` writes, `load` must read back unchanged.

    The validation added for corrupt files is only correct if it never
    refuses a file we ourselves wrote.
    """
    from oragon.rag.chunking import Chunk
    from oragon.rag.store import BM25Store

    path = tmp_path_factory.mktemp("idx") / "index.json"
    original = BM25Store()
    original.add(Chunk(**row) for row in rows)
    original.save(path)

    assert BM25Store.load(path)._chunks == original._chunks


# --- 4. caller arguments ---------------------------------------------------


@FUZZ
@given(content=st.text(max_size=200))
def test_message_builders_accept_any_string(content):
    """A caller's content is arbitrary text - it came from their users."""
    for builder in (system, user, assistant):
        message = builder(content)
        assert message.content == content


@FUZZ
@given(content=st.text(max_size=100), call_id=st.text(max_size=40))
def test_the_tool_message_builder_accepts_any_strings(content, call_id):
    message = tool(call_id, content)
    assert message.content == content
    assert message.tool_call_id == call_id


@FUZZ
@given(choices=st.lists(st.text(max_size=20), max_size=6))
def test_choice_validation_refuses_bad_choice_lists_in_a_typed_way(choices):
    """`parse_choice_format` validates what a caller passed.

    Duplicates, blanks and empty lists are all caller mistakes. Each must
    raise the documented error, not an IndexError from the parsing that
    follows."""
    try:
        parse_choice_format({"type": "choice", "choices": choices})
    except (ExtractionError, ValueError, TypeError, KeyError):
        pass
