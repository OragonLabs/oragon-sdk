"""Tool-calling format adapter: SDK wire shape ⇄ the model's native dialect.

This module flattens prior tool calls and tool results into ordinary
system/user/assistant turns in the format the model was trained on, and
parses the model's native output back into the SDK's tool-call shape, so
swapping models changes nothing for the caller.

The tool *declarations* are not rendered here. The SDK sends the definitions
to the engine as data (the request's `tools` field) and the engine composes
the instructional section around them. What remains here is the public
Hermes-style dialect shared by Qwen2.5 (the models this SDK ships): calls
emitted inside <tool_call> tags, results returned inside <tool_response> tags
on a user turn, the same tags every model card for these models documents.

Reasoning tags belong to the same layer. Models that reason before answering
wrap that reasoning in <think> tags and put the answer after them; a caller
asked for the answer, so the two are separated here rather than handed to a
parser together. Keeping it in this module is the point: which tags a model
speaks is dialect, and dialect is what this file exists to absorb.
"""

import functools
import json
import re
import typing
import uuid

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

#: A closed reasoning block. Non-greedy so several in one reply stay separate.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

#: An opening tag with no partner: generation stopped mid-reasoning. What
#: follows is reasoning that never reached an answer, not an answer.
_THINK_OPEN_RE = re.compile(r"<think>(.*)\Z", re.DOTALL)

#: Asks a model that reasons by default not to, for this turn.
NO_THINK = "/no_think"

#: Families that reason before answering unless told not to. Matched against
#: the resolved model name, lowercased.
_REASONING_FAMILIES = ("qwen3", "phi-4-mini-reasoning")

#: The subset of those that understand `NO_THINK`, a Qwen prompt convention,
#: not a universal one.
#:
#: A list rather than sending it to everyone: this directive is appended to
#: the caller's own message, so a model that does not speak the dialect gets
#: a stray token in its prompt for no reason. Prompt text is not free (it
#: is the one input the model actually reads), and silently editing what the
#: caller wrote is a cost that needs a reason behind it, per model.
#:
#: Kept apart from the list above because the two properties genuinely differ:
#: phi-4-mini-reasoning always reasons and has no directive that stops it. A
#: model in that gap needs the token budget for reasoning it cannot be talked
#: out of; see `_REASONING_HEADROOM` in local/client.py.
_NO_THINK_FAMILIES = ("qwen3",)


#: Names a model gives itself when it was trained to reason. Read from the
#: file's own `general.name`, not from what someone called the file.
_REASONING_MARKERS = ("reasoning", "-r1", "distill", "thinking")


@functools.lru_cache(maxsize=32)
def _traits_of_file(path: str) -> typing.Optional[typing.Tuple[bool, bool]]:
    """(reasons, suppressible) as the model file itself declares them.

    None when the file says nothing useful, so the caller can fall back.

    Both answers are in the header. A model trained to reason ships a chat
    template that handles `<think>`, or says so in its own name; a model that
    understands being asked *not* to reason ships the Qwen `enable_thinking`
    switch that `/no_think` drives. Reading them beats matching the filename,
    which is a guess about a string a user is free to change: a renamed file
    would otherwise lose its reasoning budget and hand back empty replies.
    """
    try:
        from .gguf import read_metadata

        header = read_metadata(path, ("general.name", "tokenizer.chat_template"))
    except Exception:  # unreadable, sealed, not a GGUF: the name still works
        return None
    template = str(header.get("tokenizer.chat_template") or "")
    declared = str(header.get("general.name") or "").lower()
    if not template and not declared:
        return None
    return (
        "<think>" in template or any(m in declared for m in _REASONING_MARKERS),
        "enable_thinking" in template,
    )


def _traits(model: typing.Optional[str]) -> typing.Tuple[bool, bool]:
    """(reasons, suppressible), from the file when it is here, else the name."""
    if not model:
        return (False, False)
    try:
        from .engine import _find_model  # deferred: engine imports this module

        found = _find_model(str(model))
    except Exception:
        # Including an ambiguous name: resolving it is the caller's problem to
        # hear about, and answering "does this reason" is not the place to
        # raise it.
        found = None
    if found:
        traits = _traits_of_file(found)
        if traits is not None:
            return traits
    # Not on disk yet (a name from the catalog, about to be downloaded), or a
    # file that declares nothing. The family lists are the standing fallback.
    name = str(model).lower()
    return (
        any(family in name for family in _REASONING_FAMILIES),
        any(family in name for family in _NO_THINK_FAMILIES),
    )


def reasons_natively(model: typing.Optional[str]) -> bool:
    """Whether this model reasons before answering unless told not to."""
    return _traits(model)[0]


def can_suppress_thinking(model: typing.Optional[str]) -> bool:
    """Whether `suppress_thinking` actually works on this model.

    False for a model that reasons with no directive to stop it: asking
    anyway would edit the caller's prompt and change nothing.
    """
    return _traits(model)[1]


#: Models with no second opinion to give, so `Settings(thinking=True)` cannot
#: help them decide. Matched against the resolved model name, lowercased.
#:
#: Measured, not assumed: on these two the re-check round hands back the
#: model's own first answer, for up to twice the latency. They are too small
#: to review their own work, and asking them to reason *before* answering
#: makes their decisions worse. A dial that cannot move is not something to
#: charge a caller for.
_NO_SECOND_OPINION = ("qwen2.5-0.5b", "qwen3-0.6b")


def supports_thinking(model: typing.Optional[str]) -> bool:
    """Whether `Settings(thinking=True)` can improve this model's decisions.

    True for anything unrecognised, including a customer's own GGUF: the list
    is of models measured and found unable to use the mode, not a list of the
    ones allowed to. Refusing a model nobody has benchmarked would be a guess
    dressed as a policy.
    """
    if not model:
        return True
    name = str(model).replace("\\", "/").rsplit("/", 1)[-1].lower()
    return not any(name.startswith(family) for family in _NO_SECOND_OPINION)


def render_conversation(
    wire: typing.List[typing.Dict[str, typing.Any]],
) -> typing.List[typing.Dict[str, str]]:
    """Flatten a tool-aware conversation into plain system/user/assistant turns.

    Only the history is handled here; declaring the tools themselves is the
    engine's job, from the request's `tools` field.
    """
    out: typing.List[typing.Dict[str, str]] = []

    for message in wire:
        role = message["role"]
        if role == "assistant" and message.get("tool_calls"):
            parts = [message["content"]] if message.get("content") else []
            for call in message["tool_calls"]:
                arguments = call["function"]["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                block = json.dumps(
                    {"name": call["function"]["name"], "arguments": arguments},
                    separators=(",", ":"),
                )
                parts.append(f"<tool_call>\n{block}\n</tool_call>")
            out.append({"role": "assistant", "content": "\n".join(parts)})
        elif role == "tool":
            response = f"<tool_response>\n{message.get('content') or ''}\n</tool_response>"
            # Consecutive tool results share one user turn, as the model's
            # own template renders them.
            if out and out[-1]["role"] == "user" and out[-1]["content"].endswith("</tool_response>"):
                out[-1]["content"] += "\n" + response
            else:
                out.append({"role": "user", "content": response})
        else:
            out.append({"role": role, "content": message.get("content") or ""})
    return out


class _SpanFilter:
    """Incremental filter that withholds everything between a tag pair.

    Feed it token text as it arrives; it returns the text that is safe to
    show a user: everything outside the tagged span, and never a trailing
    fragment that might still grow into an opening tag.

    `full` accumulates the untouched text, so the end-of-stream parse sees
    exactly what a non-streaming call would have.

    `release_unterminated` decides what an unclosed span means at the end of
    the stream. For a tool call it is text the model wrote and the caller is
    entitled to see. For reasoning it is the opposite: generation stopped
    before the answer began, so releasing it would put reasoning in the
    content field, the exact confusion this filter exists to prevent.
    """

    _OPEN = "<tool_call>"
    _CLOSE = "</tool_call>"
    _RELEASE_UNTERMINATED = True

    def __init__(self) -> None:
        self.full = ""
        self.withheld = ""
        self._pending = ""
        self._in_call = False

    def push(self, text: str) -> str:
        """Accept one chunk; return whatever became safe to emit."""
        self.full += text
        self._pending += text
        out: typing.List[str] = []
        while True:
            if self._in_call:
                closed = self._pending.find(self._CLOSE)
                if closed == -1:
                    # Still inside the span. `_pending` is deliberately left
                    # whole: it may end mid-closing-tag, and dropping it here
                    # would destroy the partner this loop is waiting for.
                    return "".join(out)
                # Everything up to the close is the span's contents: kept
                # for the caller who wants it, never emitted as answer.
                self.withheld += self._pending[:closed]
                self._pending = self._pending[closed + len(self._CLOSE):]
                self._in_call = False
            opened = self._pending.find(self._OPEN)
            if opened != -1:
                out.append(self._pending[:opened])
                self._pending = self._pending[opened + len(self._OPEN):]
                self._in_call = True
                continue
            held = self._partial_open_suffix()
            cut = len(self._pending) - held
            out.append(self._pending[:cut])
            self._pending = self._pending[cut:]
            return "".join(out)

    def flush(self) -> str:
        """End of stream: release anything held back that never became a call.

        An unterminated `<tool_call>` block comes out as literal text here,
        matching `parse_tool_calls`, which leaves a malformed block in the
        content rather than guessing at it.
        """
        if self._in_call:
            self.withheld += self._pending
            tail = (self._OPEN + self._pending) if self._RELEASE_UNTERMINATED else ""
        else:
            tail = self._pending
        self._pending = ""
        self._in_call = False
        return tail

    def _partial_open_suffix(self) -> int:
        """Length of the longest tail of `_pending` that could still grow into
        an opening tag. That tail must be held, not emitted."""
        longest = min(len(self._pending), len(self._OPEN) - 1)
        for length in range(longest, 0, -1):
            if self._pending.endswith(self._OPEN[:length]):
                return length
        return 0


class StreamToolParser(_SpanFilter):
    """Streams a tool-aware generation, holding back `<tool_call>` blocks.

    They are half-written JSON until the closing tag, so the caller gets them
    parsed and complete on the final response instead of as raw text.
    """


class StreamThinkFilter(_SpanFilter):
    """Streams a reasoning model, holding back `<think>` blocks.

    The reasoning is kept in `withheld` rather than dropped: it is worth
    surfacing to a caller who asks, just never in the answer.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"
    _RELEASE_UNTERMINATED = False


def suppress_thinking(
    wire: typing.List[typing.Dict[str, typing.Any]],
) -> typing.List[typing.Dict[str, typing.Any]]:
    """Ask a reasoning model to answer directly, this turn only.

    Appended to the last user turn rather than sent as a setting: it is a
    prompt convention the model was trained on, not a knob the engine has.
    Returns a new list; the caller's messages are never edited in place.

    Note this suppresses the *reasoning*, not the tags: a model asked to
    skip thinking still emits an empty block. Stripping stays mandatory.
    """
    for index in range(len(wire) - 1, -1, -1):
        if wire[index].get("role") == "user":
            content = wire[index].get("content") or ""
            if NO_THINK in content:
                return wire
            updated = dict(wire[index])
            updated["content"] = f"{content} {NO_THINK}".strip()
            return [*wire[:index], updated, *wire[index + 1 :]]
    return wire


def split_reasoning(text: str) -> typing.Tuple[typing.Optional[str], str]:
    """Split a completion into (reasoning, answer).

    The non-streaming counterpart of `StreamThinkFilter`. Reasoning is
    returned rather than discarded so the caller can show it, log it, or
    ignore it; the answer is what every parser downstream should see.
    """
    blocks = _THINK_RE.findall(text)
    answer = _THINK_RE.sub("", text)
    # An unterminated block means generation stopped mid-reasoning: what
    # follows the tag is reasoning that never became an answer.
    open_ended = _THINK_OPEN_RE.search(answer)
    if open_ended:
        blocks.append(open_ended.group(1))
        answer = answer[: open_ended.start()]
    reasoning = "\n".join(part.strip() for part in blocks if part.strip())
    return (reasoning or None), answer.strip()


def parse_tool_calls(
    text: str,
) -> typing.Tuple[typing.Optional[str], typing.List[typing.Dict[str, typing.Any]]]:
    """Split a completion into (content, tool_calls in the SDK wire shape).

    A <tool_call> block that is not valid JSON is left in the content rather
    than dropped or guessed at: until the engine constrains generation with a
    grammar, honesty beats repair. Content is None when calls were made and
    nothing else was said, matching the hosted APIs.
    """
    calls: typing.List[typing.Dict[str, typing.Any]] = []

    def _consume(match: "re.Match[str]") -> str:
        try:
            obj = json.loads(match.group(1))
            name, arguments = obj["name"], obj.get("arguments") or {}
        except (json.JSONDecodeError, TypeError, KeyError):
            return match.group(0)
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, separators=(",", ":")),
                },
            }
        )
        return ""

    content = _TOOL_CALL_RE.sub(_consume, text).strip()
    return (content or None), calls


#: JSON Schema's type names, and what satisfies each in Python.
_JSON_TYPES: typing.Dict[str, typing.Any] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _fits_schema(
    arguments: typing.Dict[str, typing.Any], schema: typing.Dict[str, typing.Any]
) -> bool:
    """Do these arguments satisfy the declaration the caller wrote?

    Required properties must be present, and a property the schema gives a
    type must hold that type. Anything the schema does not describe passes:
    the declaration is the contract, and inventing a stricter one here would
    refuse calls the caller's own code would have accepted.
    """
    if not isinstance(schema, dict):
        return True
    for name in schema.get("required") or ():
        if name not in arguments:
            return False
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return True
    for name, value in arguments.items():
        declared = properties.get(name)
        if not isinstance(declared, dict):
            continue
        wanted = _JSON_TYPES.get(declared.get("type"))
        if wanted is None:
            continue
        # A bool is an int in Python; a schema asking for a number is not
        # asking for True.
        if wanted is not bool and isinstance(value, bool):
            return False
        if not isinstance(value, wanted):
            return False
    return True


def runnable_calls(
    calls: typing.Sequence[typing.Dict[str, typing.Any]],
    tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]],
) -> typing.List[typing.Dict[str, typing.Any]]:
    """Keep the calls the caller could actually run.

    A small model offered tools will sometimes name one that was never
    declared, or leave out an argument the declaration requires. Handing
    either to the caller moves our problem into their code: they parse the
    arguments, hit a KeyError or call a function that does not exist, and the
    traceback is theirs. The same reasoning is already written down for the
    recheck round, which never promotes an undeclared name; this applies it
    to every round.

    Dropping, not repairing: a guessed argument is a wrong answer wearing a
    tool's name, and there is nothing here that knows what the caller meant.
    """
    if not tools:
        return list(calls)
    declared = {}
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = function.get("name")
        if isinstance(name, str):
            declared[name] = function.get("parameters") or {}

    kept = []
    for call in calls:
        function = call.get("function") or {}
        name = function.get("name")
        if name not in declared:
            continue
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            continue
        if not isinstance(arguments, dict):
            continue
        if not _fits_schema(arguments, declared[name]):
            continue
        kept.append(call)
    return kept


def answered_already(
    wire: typing.Sequence[typing.Any],
) -> typing.Set[typing.Tuple[str, str]]:
    """Calls that were made and answered since the caller last spoke.

    A model with a tool result in front of it will sometimes ask for the same
    call again, sometimes several times over. In a loop the caller wrote,
    every one of those is another run of their function, and a sixth
    `send_email` is a sixth email.

    The window is deliberately "since the last user turn". A repeat inside one
    exchange has nothing left to learn, while the same call after the user has
    spoken again is ordinary: asking the time twice in a conversation, or
    checking a status that moves. Only the first is worth stopping.
    """
    answered: typing.Set[typing.Tuple[str, str]] = set()
    pending: typing.Dict[str, typing.Tuple[str, str]] = {}
    for message in wire:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        if role == "user":
            answered.clear()
            pending.clear()
            continue
        if role == "assistant":
            calls = (
                message.get("tool_calls")
                if isinstance(message, dict)
                else getattr(message, "tool_calls", None)
            ) or ()
            for call in calls:
                function = (
                    call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
                ) or {}
                name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
                raw = (
                    function.get("arguments") if isinstance(function, dict)
                    else getattr(function, "arguments", "")
                ) or "{}"
                identity = call_identity(name, raw)
                if identity is not None:
                    call_id = (
                        call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
                    ) or ""
                    pending[call_id] = identity
        elif role == "tool":
            call_id = (
                message.get("tool_call_id")
                if isinstance(message, dict)
                else getattr(message, "tool_call_id", "")
            ) or ""
            identity = pending.pop(call_id, None)
            if identity is not None:
                answered.add(identity)
            elif len(pending) == 1:
                # A result whose id does not match: some callers write their
                # own. With one call outstanding there is no ambiguity.
                answered.add(pending.popitem()[1])
    return answered


def call_identity(
    name: typing.Optional[str], arguments: typing.Any
) -> typing.Optional[typing.Tuple[str, str]]:
    """A call's identity: its name and its arguments, order-independent.

    A model that rewrites its own JSON, or orders the keys differently, is
    making the same call and must not look like a new one.
    """
    if not isinstance(name, str):
        return None
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    try:
        return name, json.dumps(parsed, sort_keys=True)
    except TypeError:
        return None


def unanswered(
    calls: typing.Sequence[typing.Dict[str, typing.Any]],
    answered: typing.Set[typing.Tuple[str, str]],
) -> typing.List[typing.Dict[str, typing.Any]]:
    """Only the calls whose answer is not already in this turn's history."""
    if not answered:
        return list(calls)
    kept = []
    for call in calls:
        function = call.get("function") or {}
        identity = call_identity(function.get("name"), function.get("arguments"))
        if identity is None or identity not in answered:
            kept.append(call)
    return kept


def keep_runnable(
    content: typing.Optional[str],
    calls: typing.List[typing.Dict[str, typing.Any]],
    tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]],
    text: str,
) -> typing.Tuple[typing.Optional[str], typing.List[typing.Dict[str, typing.Any]]]:
    """`parse_tool_calls`' result, with calls the caller cannot run removed.

    When every call is dropped and the model said nothing else, the reply
    would otherwise be empty. The model's own words are returned instead, so
    the caller sees what happened rather than a blank answer.
    """
    usable = runnable_calls(calls, tools)
    if len(usable) == len(calls):
        return content, calls
    if not usable and not content:
        return text.strip() or None, []
    return content, usable


def promote_recheck(
    text: str, tools: typing.Sequence[typing.Dict[str, typing.Any]]
) -> typing.Tuple[typing.Optional[str], typing.List[typing.Dict[str, typing.Any]]]:
    """Read a tool-recheck reply: (content, calls), calls empty means stand.

    The recheck round sanctions exactly two outputs (a tool call, or
    standing on the answer already given), so anything that is neither is
    read as standing; the round can add a call the model decided to make,
    never replace an answer with something worse. A bare JSON object that is
    exactly a call to a *declared* function counts: the round asked for
    precisely that object, and small models routinely drop the tags around
    it. An undeclared name is never promoted, however well-formed.
    """
    content, calls = parse_tool_calls(text)
    if calls:
        return content, calls
    declared = {
        (entry.get("function") or entry).get("name") for entry in tools
    }
    try:
        candidate = json.loads(text.strip())
    except ValueError:
        return None, []
    if (
        isinstance(candidate, dict)
        and candidate.get("name") in declared
        and isinstance(candidate.get("arguments", {}), dict)
    ):
        return None, [
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": candidate["name"],
                    "arguments": json.dumps(
                        candidate.get("arguments") or {}, separators=(",", ":")
                    ),
                },
            }
        ]
    return None, []
