"""Single-label decisions and JSON extraction: orchestrate, cap, parse.

Behind `chat.generate(..., response_format={"type": "choice", "choices":
[...]})` and the JSON formats. This module owns the *structure* of a decision
(capping generation short, finding the label in the plain-text reply,
schema-checking JSON, running the one recovery round) but none of the
*wording*. The instructions the model actually sees are rendered inside the
engine binary from a `directive` this module sends ({"kind": "choice", ...});
the SDK neither contains nor ever sees that text.

It is not constrained decoding and does not pretend to be: when the model
ignores the format, `Decision.matched` says so instead of the parse quietly
inventing an answer.

Used by the local chat clients; a remote API gets `response_format`
forwarded verbatim instead.
"""

import json
import re
import typing

from ._core.api_error import ApiError
from .schema.decision import Decision
from .types.settings import Settings
from .utils.message_utils import assistant as _assistant_msg


class ExtractionError(ApiError):
    """The model could not produce schema-valid JSON, even after a retry.

    `errors` names what failed; `text` is the model's last raw reply. Raised
    instead of returning something half-parsed, so invalid data can never
    flow into caller code looking like a success.
    """

    def __init__(self, errors: typing.Tuple[str, ...], text: str):
        super().__init__(body=f"model reply did not match the schema: {'; '.join(errors)}")
        self.errors = errors
        self.text = text

# this is used as the default value for optional parameters
OMIT = typing.cast(typing.Any, ...)

# Enough for a label and a short reason; a decision that needs more tokens
# than this is a generation call, not a decision.
_DEFAULT_MAX_TOKENS = 24

# Thinking mode's second round writes a sentence or two of re-examination and
# then the verdict line. Enough for that and no more: the round exists to catch
# a wrong answer, not to write an essay about a right one.
_THINKING_MAX_TOKENS = 96


def parse_choice_format(
    response_format: typing.Any,
) -> typing.Optional[typing.Tuple[typing.Tuple[str, ...], bool, typing.Optional[typing.Dict[str, str]]]]:
    """(labels, want_reason, descriptions) for the choice shape, else None.

    `choices` is a sequence of labels, or a mapping of label to a one-line
    description of when that label applies. Descriptions exist because a bare
    label invites surface matching: a small model may send every message
    containing the word "card" to `card_lost`, fraud reports included. The
    reply is still exactly one label either way; descriptions change what the
    model is told, not what it may say.

    Only `{"type": "choice", ...}` is this module's business; any other
    response_format belongs to whichever engine can honour it, so None sends
    the caller down the ordinary path. Thinking mode is not part of the
    format: it is `Settings(thinking=True)`, a knob on how the model gets
    to the answer, not on what the answer looks like.
    """
    if not isinstance(response_format, dict) or response_format.get("type") != "choice":
        return None
    raw = response_format.get("choices") or ()
    descriptions: typing.Optional[typing.Dict[str, str]] = None
    if isinstance(raw, dict):
        labels = _validate(tuple(raw.keys()))
        descriptions = {
            label: str(text) for label, text in raw.items() if str(text or "").strip()
        } or None
    else:
        labels = _validate(raw)
    return labels, bool(response_format.get("reason", True)), descriptions


def _validate(choices: typing.Sequence[str]) -> typing.Tuple[str, ...]:
    labels = tuple(choices)
    if len(labels) < 2:
        raise ValueError('a "choice" response_format needs at least two choices')
    if any(not c or not c.strip() for c in labels):
        raise ValueError('"choice" response_format choices must be non-empty strings')
    if len({c.upper() for c in labels}) != len(labels):
        # Matching is case-insensitive, so labels that collide by case would
        # make the parse a coin toss between them.
        raise ValueError('"choice" response_format choices must be distinct ignoring case')
    return labels


def _needle(labels: typing.Tuple[str, ...]) -> "re.Pattern[str]":
    # Longest label first, so "NOT SAME" cannot be eaten by a shorter "SAME".
    ordered = sorted(labels, key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(" + "|".join(re.escape(c) for c in ordered) + r")(?!\w)",
        re.IGNORECASE,
    )


def _parse(
    text: str,
    needle: "re.Pattern[str]",
    canonical: typing.Dict[str, str],
) -> typing.Tuple[typing.Optional[str], str, bool]:
    """Verdict-first: the label is the opening of the reply, the rest is why."""
    match = needle.search(text)
    if not match:
        return None, "", False
    reason = text[match.end():].strip().lstrip("-\u2014\u2013:,. ").strip()
    return canonical[match.group(1).upper()], reason, True


# The marker a thinking reply is asked to end with. Matched anywhere rather
# than at a line start, because a small model told to end with "VERDICT: X"
# very often writes "Therefore, the verdict is: X" instead, which is still a declared
# verdict, unlike the prose around it. Punctuation and quoting between the
# marker and the label are skipped; a newline is not, so the marker cannot
# reach across into the next paragraph.
_VERDICT_MARKER = re.compile(
    r"(?i)\b(?:final(?:\s+(?:verdict|answer|decision))?|verdict|answer|decision)\b"
    r"(?:\s+(?:is|was))?[^\w\n]{0,12}"
)


def _reason_around(before: str, after: str) -> str:
    """The model's own words with the verdict sentence itself taken out.

    The marker usually sits inside a closing sentence ("...they share a
    surname. Therefore the verdict is: DIFFERENT"), so the reasoning is
    everything before that sentence began, not the dangling "Therefore the"
    in front of the marker. When the verdict opened the reply instead ("The
    answer is SAME because Kate is short for Katherine"), nothing precedes it
    and the reason is what follows.
    """
    head = before.strip(" \n*")
    if head.endswith((".", "!", "?", ":")):
        return head  # a finished thought; the marker began a new sentence
    cut = max(head.rfind(". "), head.rfind("\n"), head.rfind("! "), head.rfind("? "))
    if cut != -1:
        return head[: cut + 1].strip()
    return after.strip().lstrip("-\u2014\u2013:,. ").strip()


def _parse_thinking(
    text: str,
    needle: "re.Pattern[str]",
    canonical: typing.Dict[str, str],
) -> typing.Tuple[typing.Optional[str], str, bool]:
    """The verdict a re-check reply *declared*, never one read out of prose.

    A re-check reply is mostly ordinary English, and the labels worth deciding
    between are ordinary English words: "they are the same person", "a
    negative experience", "Yes, because...". Taking the last label-shaped word
    in that prose as the answer reports a verdict the model never gave, and it
    agrees with the model's actual conclusion little better than a coin toss.

    So only a declaration counts, in this order: the label introduced by the
    last verdict marker, or a closing line that is nothing but the label.
    Anything else is not a verdict, and the caller keeps the answer the model
    gave in the round before rather than guessing at this one.
    """
    for marker in reversed(list(_VERDICT_MARKER.finditer(text))):
        tail = text[marker.end():].lstrip(" *\"'")
        hit = needle.match(tail)
        if hit:
            return (
                canonical[hit.group(1).upper()],
                _reason_around(text[: marker.start()], tail[hit.end():]),
                True,
            )
    lines = [line for line in text.strip().splitlines() if line.strip()]
    # Only the closing lines: a bare label above five lines of prose is a
    # heading over the reasoning, not the conclusion under it.
    for index in range(len(lines) - 1, max(len(lines) - 3, -1), -1):
        hit = needle.fullmatch(lines[index].strip(" .*\"'"))
        if hit:
            return canonical[hit.group(1).upper()], "\n".join(lines[:index]).strip(), True
    return None, "", False


def _settings_for(
    settings: typing.Optional[Settings],
    cap: int = _DEFAULT_MAX_TOKENS,
    force_cap: bool = False,
) -> Settings:
    """The caller's settings with a token cap applied, and `thinking` gone.

    `thinking` is this module's own flag and means nothing further down: the
    client reads it to decide whether a *free-form* reply may reason natively,
    and a decision round must never turn that on: a native reasoning block
    would run past the cap and the verdict would never be written.

    On the caller's own round the cap is only a default, because a budget they
    named is theirs. On the rounds this module adds it is `force_cap`: those
    exist to write eight tokens of label or a sentence of re-check, and a
    `max_tokens=4000` meant for the answer would buy nothing but latency.
    """
    if settings is OMIT or settings is None:
        # Greedy and short: a decision should be deterministic and fast.
        return Settings(temperature=0.0, max_tokens=cap)
    fields = {key: value for key, value in settings.dict().items() if key != "thinking"}
    if force_cap or fields.get("max_tokens") is None:
        fields["max_tokens"] = cap
    return Settings(**fields)


def run(
    generate: typing.Callable[..., typing.Any],
    *,
    model: typing.Any,
    messages: typing.Sequence[typing.Any],
    choices: typing.Sequence[str],
    reason: bool = True,
    descriptions: typing.Optional[typing.Dict[str, str]] = None,
    settings: typing.Optional[Settings] = OMIT,
    context: typing.Optional[str] = OMIT,
) -> Decision:
    labels = _validate(choices)
    thinking = bool(
        settings is not OMIT
        and settings is not None
        and getattr(settings, "thinking", None)
    )
    canonical = {c.upper(): c for c in labels}
    needle = _needle(labels)
    # The intent, not the words: the engine renders the instruction from its
    # compiled-in template and folds it into the system turn, after the
    # caller's own `context`, exactly where the SDK used to put it.
    directive: typing.Dict[str, typing.Any] = {
        "kind": "choice", "labels": list(labels), "reason": reason,
    }
    if descriptions:
        # Caller data, like the schema on the JSON path: the engine folds these
        # into its compiled-in wording, one per label.
        directive["descriptions"] = dict(descriptions)
    response = generate(
        model=model,
        messages=messages,
        context=context,
        settings=_settings_for(settings),
        directive=directive,
    )
    text = (response.choices[0].message.content or "").strip()
    choice, why, matched = _parse(text, needle, canonical)
    if not matched:
        # The model answered in prose without any label ("...which is before
        # noon."). One cheap recovery round asks for the bare label, with the
        # prose still in the history; only if that also fails does the caller
        # see matched=False.
        verdict_text, response = _ask_for_label(
            generate, model=model, history=[*messages, _assistant_msg(text)],
            context=context, labels=labels, settings=settings, directive=directive,
        )
        choice, _, matched = _parse(verdict_text, needle, canonical)
        if matched:
            return Decision(
                choice=choice, reason=text, matched=True,
                text=f"{text}\n{verdict_text}", response=response,
            )
    if matched and thinking:
        return _recheck(
            generate, model=model, messages=messages, context=context,
            labels=labels, canonical=canonical, needle=needle, settings=settings,
            first=Decision(choice=choice, reason=why, matched=True, text=text,
                           response=response),
        )
    return Decision(choice=choice, reason=why, matched=matched, text=text, response=response)


def _ask_for_label(
    generate: typing.Callable[..., typing.Any],
    *,
    model: typing.Any,
    history: typing.Sequence[typing.Any],
    context: typing.Optional[str],
    labels: typing.Tuple[str, ...],
    settings: typing.Optional[Settings],
    directive: typing.Dict[str, typing.Any],
) -> typing.Tuple[str, typing.Any]:
    """One short round asking for the bare label, `history` still in view.

    `directive` is the decision's own (labels, and descriptions if any).
    """
    response = generate(
        model=model,
        messages=[
            *history,
            {"role": "user", "directive": {"kind": "choice_strict", "labels": list(labels)}},
        ],
        context=context,
        settings=_settings_for(settings, cap=8, force_cap=True),
        # No `reason`: it would invite back the explanation this round exists
        # to do without.
        directive={**directive, "reason": False},
    )
    return (response.choices[0].message.content or "").strip(), response


def _cut_off(response: typing.Any) -> bool:
    """Whether a reply stopped at its token cap rather than finishing."""
    choices = getattr(response, "choices", None)
    return bool(choices) and getattr(choices[0], "finish_reason", None) == "length"


def _recheck(
    generate: typing.Callable[..., typing.Any],
    *,
    model: typing.Any,
    messages: typing.Sequence[typing.Any],
    context: typing.Optional[str],
    labels: typing.Tuple[str, ...],
    canonical: typing.Dict[str, str],
    needle: "re.Pattern[str]",
    settings: typing.Optional[Settings],
    first: Decision,
) -> Decision:
    """`Settings(thinking=True)`: show the model its answer and let it revise.

    The order is the whole design, and it is the opposite of the obvious one.
    Asking a small model to reason *before* it answers tends to make it stop
    following the instructions it was already following, and scores drop.
    Asking it to check an answer it has already committed to does no harm,
    and larger models use the second look to correct themselves.

    So a model with a second opinion gives one, and a model without leaves
    its first answer standing. The floor is the plain mode's own answer, by
    construction: a re-check that declares no verdict, or fails to parse,
    returns `first` untouched. What it costs is the second round: about twice
    the latency.
    """
    followup = [
        *messages,
        _assistant_msg(first.text),
        {"role": "user", "directive": {"kind": "choice_recheck", "labels": list(labels)}},
    ]
    response = generate(
        model=model,
        messages=followup,
        context=context,
        settings=_settings_for(settings, cap=_THINKING_MAX_TOKENS, force_cap=True),
        # No directive of its own: the re-check instruction is the last user
        # turn, and re-stating "begin with one of..." in the system turn would
        # ask for a bare label from the round whose point is the reasoning.
        directive=None,
    )
    text = (response.choices[0].message.content or "").strip()
    choice, why, matched = _parse_thinking(text, needle, canonical)
    if not matched and _cut_off(response):
        # The check ran out of room before its verdict line (for example,
        # "...not asking for a refund. Therefore, the final line is:"). Its
        # reasoning is the point of the round, so ask for the verdict it was
        # about to write rather than let the first answer stand.
        verdict_text, verdict = _ask_for_label(
            generate, model=model, history=[*followup, _assistant_msg(text)],
            context=context, labels=labels, settings=settings,
            directive={"kind": "choice", "labels": list(labels)},
        )
        choice, _, matched = _parse(verdict_text, needle, canonical)
        if matched:
            why, response = text, verdict
            text = f"{text}\n{verdict_text}"
    if not matched:
        # It reconsidered out loud but never declared. Prose is not a verdict
        # (see `_parse_thinking`), and the answer it already gave is better
        # than a guess, so nothing changes.
        return first
    return Decision(
        choice=choice,
        reason=why or first.reason,
        matched=True,
        text=f"{first.text}\n{text}",
        response=response,
    )


# --- JSON out, still without stressing the model -----------------------------

def parse_json_format(response_format: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """The schema dict when `response_format` asks for JSON, else None.

    Accepts `{"type": "json_object"}` (schema `{}`, any object) and
    `{"type": "json_schema", "schema": {...}}`, including the nested spelling
    `{"type": "json_schema", "json_schema": {"schema": {...}}}` used by some
    chat APIs. The return is
    `{}` for a bare json_object, so callers must test `is not None`, not truth.
    """
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return {}
    if kind == "json_schema":
        schema = response_format.get("schema")
        if schema is None:
            schema = response_format.get("json_schema") or {}
            if isinstance(schema, dict) and isinstance(schema.get("schema"), dict):
                schema = schema["schema"]
        return schema if isinstance(schema, dict) else {}
    return None


def _extract_json(text: str) -> typing.Optional[typing.Any]:
    # Models bracket JSON with prose or fences no matter what they are told, so
    # the document is the span from the first { or [ to the bracket that closes
    # it, brackets inside strings not counted.
    #
    # "To the bracket that closes it" rather than the widest span, because the
    # engine's OpenAI-compatible API has to apply this same rule to a *stream*,
    # one piece at a time, and where the span ends has to be decidable before
    # the reply is finished. The two must agree: the same reply has to yield the
    # same document whichever way a caller came in.
    span = _json_span(text)
    if span is None:
        return None
    try:
        return json.loads(span)
    except json.JSONDecodeError:
        return None


class JsonScan:
    """The JSON document inside a reply, found one piece at a time.

    One scanner, two uses: over a finished reply it is `_json_span`, and over a
    stream it is the filter that shows the caller the document and nothing else.
    Written once because the two must agree: the same reply has to yield the
    same document whether it was streamed or waited for. The engine's
    OpenAI-compatible API uses the same scanning rule for the same reason.
    """

    __slots__ = ("_open", "_closed", "_depth", "_in_string", "_escaped", "_seen")

    def __init__(self) -> None:
        self._open = False
        self._closed = False
        self._depth = 0
        self._in_string = False
        self._escaped = False
        # A list, joined once: a stream feeds this hundreds of times, and
        # `seen += piece` would copy the document on every token.
        self._seen: typing.List[str] = []

    def feed(self, piece: str) -> str:
        """The part of `piece` that is inside the document (often all of it)."""
        if self._closed:
            # The document closed; whatever follows it is not the answer.
            return ""
        # Where the document starts within *this* piece: the beginning if it was
        # already open, and nowhere at all until an opening bracket turns up.
        start = 0 if self._open else len(piece)
        for i, ch in enumerate(piece):
            if not self._open:
                if ch not in "{[":
                    continue
                self._open = True
                self._depth = 1
                start = i
                continue
            # Inside a string, brackets are text. Missing this is how a scanner
            # ends a document early on `{"note": "}"}`.
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
                continue
            if ch == '"':
                self._in_string = True
            elif ch in "{[":
                self._depth += 1
            elif ch in "}]":
                self._depth -= 1
                if self._depth == 0:
                    self._closed = True
                    out = piece[start : i + 1]
                    self._seen.append(out)
                    return out
        # Unterminated so far: hand back the rest and let the parse fail on it
        # if the reply ends here.
        out = piece[start:]
        self._seen.append(out)
        return out

    @property
    def seen(self) -> str:
        """The document as far as it has been seen. Empty until a bracket opens one."""
        return "".join(self._seen)


def _json_span(text: str) -> typing.Optional[str]:
    """The JSON document inside a reply, exactly as it was written."""
    span = JsonScan().feed(text)
    return span or None


def check_json_reply(
    schema: typing.Dict[str, typing.Any], text: str
) -> typing.Tuple[typing.Any, typing.Tuple[str, ...]]:
    """The document a reply carries, and what is wrong with it.

    Exactly one of the two is empty, so every caller that has to decide
    "valid data or the reasons it is not" asks the same question of the same
    code: the buffered round, its corrective retry, and a stream that cannot
    be retried at all. The engine's OpenAI-compatible API reaches the same
    verdict.
    """
    data = _extract_json(text)
    if data is None:
        return None, ("no JSON in the reply",)
    return data, _check(schema, data)


_JSON_TYPES: typing.Dict[str, typing.Any] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": list,
    "null": type(None),
}


def _check(
    schema: typing.Dict[str, typing.Any], data: typing.Any, path: str = ""
) -> typing.Tuple[str, ...]:
    """Shallow schema check: required keys, element shapes, primitive types.

    Deliberately not a full JSON Schema validator: that would be a dependency
    and a promise. It catches what a small model actually gets wrong: a missing
    key, a number quoted into a string, an object where an array should be.
    Arrays check each element against `items`, so a list-of-objects contract
    (one row per bank line, say) is checked row by row with the index named
    in the error.
    """
    where = path or "top level"
    kind = schema.get("type")

    if kind == "array":
        if not isinstance(data, list):
            return (f"{where} is not an array",)
        items = schema.get("items")
        if not isinstance(items, dict):
            return ()
        errors: typing.List[str] = []
        for i, element in enumerate(data):
            errors.extend(_check(items, element, path=f"{path}[{i}]"))
        return tuple(errors)

    if kind == "object" or "properties" in schema or "required" in schema:
        if not isinstance(data, dict):
            return (f"{where} is not an object",)
        errors = []
        prefix = f"{path}." if path else ""
        for key in schema.get("required", ()):
            if key not in data:
                errors.append(f"missing required key {prefix}{key}")
        for key, spec in (schema.get("properties") or {}).items():
            if key not in data or not isinstance(spec, dict):
                continue
            if spec.get("type") in ("object", "array"):
                errors.extend(_check(spec, data[key], path=f"{prefix}{key}"))
                continue
            expected = _JSON_TYPES.get(spec.get("type"))
            if expected is None:
                continue
            value = data[key]
            ok = isinstance(value, expected)
            if ok and spec["type"] in ("integer", "number") and isinstance(value, bool):
                ok = False  # bool is an int to Python, not to a schema
            if not ok:
                errors.append(f"{prefix}{key} is not of type {spec['type']!r}")
        return tuple(errors)

    return ()


def run_json(
    generate: typing.Callable[..., typing.Any],
    *,
    model: typing.Any,
    messages: typing.Sequence[typing.Any],
    schema: typing.Dict[str, typing.Any],
    settings: typing.Optional[Settings] = OMIT,
    context: typing.Optional[str] = OMIT,
) -> typing.Any:
    """The parsed, schema-valid JSON value, or ExtractionError; never both.

    The caller sees data, not plumbing: one generation, and if the reply
    fails the schema check, one corrective round that quotes the exact
    validation errors back to the model. A model that still cannot comply
    raises rather than leaking a half-valid object.
    """
    # The schema is the caller's data; the instruction around it is rendered
    # from the engine's compiled-in template.
    directive: typing.Dict[str, typing.Any] = {"kind": "json"}
    if schema:
        directive["schema"] = schema
    if settings is OMIT or settings is None:
        # Greedy, but uncapped: unlike a decision, the size of a JSON reply
        # belongs to the caller's schema, not to this module.
        settings = Settings(temperature=0.0)

    attempt = list(messages)
    text = ""
    for round_ in range(2):
        response = generate(
            model=model,
            messages=attempt,
            context=context,
            settings=settings,
            directive=directive,
        )
        message = response.choices[0].message
        if getattr(message, "tool_calls", None):
            # The model answered by calling a declared function instead of
            # writing the document. That is an answer, not a failure: the
            # caller runs the tool and asks again with its result. Checking it
            # against the schema would fail it for not being JSON and then
            # retry it into one. The engine's API resolves this the same way.
            return response
        text = (message.content or "").strip()
        data, errors = check_json_reply(schema, text)
        if not errors:
            return data
        if round_ == 0:
            attempt = [
                *attempt,
                _assistant_msg(text),
                {"role": "user", "directive": {"kind": "json_retry", "errors": list(errors)}},
            ]
    raise ExtractionError(errors, text)
