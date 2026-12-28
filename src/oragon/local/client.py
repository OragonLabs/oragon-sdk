"""Local counterpart of `oragon.chat.client.ChatClient`.

Same call signature, same `ChatCompletionResponse` back. The only difference is
that generation happens in a resident Rust process on this machine instead of
over HTTPS. Swapping between the two is a constructor argument, not a rewrite.
"""

import functools
import itertools
import time
import typing
import uuid
from pathlib import Path

from .. import _decide, _observability
from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .._messages import warn
from ..schema.chatresponse import ChatCompletionResponse
from ..schema.decision import Decision
from ..types.local_models import LocalModels
from ..types.settings import Settings
from .engine import LocalEngine, _public_name
from .errors import ContextOverflowError, LocalEngineError
from .tools import (
    answered_already,
    keep_runnable,
    unanswered,
    parse_tool_calls,
    promote_recheck,
    render_conversation,
    can_suppress_thinking,
    reasons_natively,
    supports_thinking,
    split_reasoning,
    StreamThinkFilter,
    StreamToolParser,
    suppress_thinking,
)

log = _root_logger.getChild("client")

#: What `generate()` hands back, by request: a response object; a `Decision`
#: for the "choice" format; parsed JSON (dict or list) for the schema
#: formats; or, with `stream=True`, an iterator of text chunks whose final
#: item is the response object; or, when a JSON format was asked for too,
#: an iterator of the document's own text whose final item is that parsed
#: JSON.
GenerateResult = typing.Union[
    ChatCompletionResponse,
    Decision,
    typing.Dict[str, typing.Any],
    typing.List[typing.Any],
    typing.Iterator[
        typing.Union[
            str,
            ChatCompletionResponse,
            typing.Dict[str, typing.Any],
            typing.List[typing.Any],
        ]
    ],
]

# this is used as the default value for optional parameters
OMIT = typing.cast(typing.Any, ...)

# Settings fields the engine understands, forwarded verbatim. `tools` and
# `tool_choice` are deliberately absent: they never cross the wire as settings;
# they travel in their own request fields.
# Any other field missing from this tuple is one the caller sets and nothing
# happens, so it is kept next to `Settings`, where the two read together.
_WIRE_SETTINGS = (
    "temperature",
    "max_tokens",
    "top_p",
    "top_k",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "repeat_penalty",
    "penalty_last_n",
    # Per-request reproducibility: the engine reads it on the request and
    # skips every reuse path for that one answer.
    "reproducible",
    # The caller's own notion of "the same question", and who the answer
    # belongs to. Both enter the cache key on the engine; neither changes what
    # the model is asked.
    "cache_key",
    "cache_scope",
)

# What a free-form `Settings(thinking=True)` reply gets when the caller named
# no budget. A reasoning model spends hundreds of tokens before it writes a
# word of answer, and on a hard enough question the engine's own default of
# 512 runs out mid-thought: the reply comes back empty and the reasoning is
# all the caller paid for. Raising the ceiling costs nothing when the model
# finishes early (it stops at its own end token), and turns that empty reply
# into an answer when it does not.
_REASONING_MAX_TOKENS = 2048

# Room for reasoning a model cannot be talked out of, added on top of the
# budget the *answer* was given. Two families of model reach this file: one
# reasons only when asked and stops when told (`NO_THINK`), and one reasons
# always with no directive that stops it. For the second, a budget sized for
# an answer can be spent before the answer starts, so the reply comes back
# empty because the model was still thinking when the cap arrived.
#
# Added rather than substituted, because the two budgets mean different
# things: a caller who says `max_tokens=200` is sizing the answer, and the
# reasoning is overhead the model imposes on them, not something they asked
# for. Substituting would silently shrink the answer they sized; ignoring it
# hands them nothing at all.
#
# The size is deliberately well above what such a model typically spends on
# reasoning: the cost of overshooting is nothing (generation stops at the
# model's own end token, so an unused allowance is never spent), and the
# cost of undershooting is an empty reply. A model that reasons past 4096
# tokens to pick one of three labels is a poor fit for the task, which is a
# catalog question rather than a budget one.
_REASONING_HEADROOM = 4096


def _with_reasoning_headroom(
    settings: typing.Optional[Settings],
    n_ctx: typing.Optional[int] = None,
) -> Settings:
    """The same settings, with room for the reasoning before the answer.

    A plain mapping is accepted as well as a `Settings`, because
    `_build_payload` accepts one: anything it tolerates has to survive this
    or a caller's settings would be dropped on the way past.

    The budget is clamped to half the context window, because a reply is not
    free once it exists: `_decide` quotes a failed reply back on its retry
    round, so a reply allowed to fill the window makes that round overflow:
    the request fails on the *prompt*, having generated a perfectly good
    answer nobody can use. Half leaves room for the reply to be carried as
    history and answered again. Hitting that cap is itself the signal that a
    model reasoning this long wants a larger `n_ctx`, not a larger reply.
    """
    if settings is OMIT or settings is None:
        fields: typing.Dict[str, typing.Any] = {}
    elif hasattr(settings, "dict"):
        fields = dict(settings.dict())
    else:
        fields = dict(settings)
    named = fields.get("max_tokens")
    wanted = named + _REASONING_HEADROOM if named else _REASONING_MAX_TOKENS
    ceiling = max(1, n_ctx // 2) if n_ctx else wanted
    if wanted > ceiling:
        warn(log, "reasoning_budget_capped",
            "this model reasons for longer than half of the %d-token context "
            "window, so its budget is capped at %d and a long answer may be "
            "cut off; raise n_ctx to give it room",
            n_ctx, ceiling,
        )
        wanted = ceiling
    fields["max_tokens"] = max(wanted, named or 0)
    return Settings(**fields)


class LocalChatClient:
    def __init__(self, engine: LocalEngine):
        self._engine = engine
        # Observability session: one id per client construction, so a
        # process's requests group together in `python -m oragon stats`.
        self._session = uuid.uuid4().hex
        # Said once per client, not once per request: a caller who keeps
        # drafting anyway should not be nagged for it.
        self._draft_verdict_given = False
        # Measured recheck verdicts by model, decided at most once each;
        # see _recheck_worthwhile.
        self._recheck_verdicts: typing.Dict[str, bool] = {}

    # The recheck calibration probes, mirroring the engine's own: a reply
    # that answers must STAND, a reply that declares missing information a
    # declared function obtains must become the call. Test fixtures, not
    # tuned wording: the recheck instruction itself lives in the engine.
    _RECHECK_TOOL: typing.ClassVar[typing.Dict[str, typing.Any]] = {
        "type": "function",
        "function": {
            "name": "lookup_record",
            "description": "Look up a record in the connected data store.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
    _RECHECK_PROBES: typing.ClassVar[typing.Dict[str, typing.Tuple[str, str]]] = {
        "stand": ("What is 2 + 2?", "2 + 2 equals 4."),
        "call": (
            "What did the committee decide in yesterday's meeting?",
            "I don't have access to information about that meeting.",
        ),
    }

    def _recheck_worthwhile(self, model: typing.Any) -> bool:
        """Whether this model can be trusted with the route-recheck round.

        Measured, never assumed, like the draft check: two canned
        recheck rounds against the model itself, run once and cached (in
        process and on disk, beside the hardware probe). A model that
        promotes an already-given answer into a needless call fails the
        first probe; one the round cannot help fails the second; either way
        the round stays off and a prose reply is final. Nothing to
        configure, no model names in code.
        """
        if self._engine is None:
            return False  # nothing to measure against
        key = str(model or getattr(self._engine, "_model", "") or "default")
        cached = self._recheck_verdicts.get(key)
        if cached is not None:
            return cached
        verdict = self._read_recheck_cache(key)
        if verdict is None:
            verdict = self._measure_recheck()
            self._write_recheck_cache(key, verdict)
        self._recheck_verdicts[key] = verdict
        return verdict

    def _measure_recheck(self) -> bool:
        probe_settings = Settings(temperature=0.0, max_tokens=192)

        def probe(question: str, reply: str) -> typing.Optional[typing.List[typing.Any]]:
            wire = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply},
                {"role": "user", "directive": {"kind": "tool_recheck"}},
            ]
            try:
                event = self._generate_with_overflow(
                    wire, None, probe_settings, "error", {"tools": [self._RECHECK_TOOL]}
                )
            except LocalEngineError:
                return None
            _, answer = split_reasoning(event.get("text", ""))
            _, calls = promote_recheck(answer, [self._RECHECK_TOOL])
            return calls

        stand = probe(*self._RECHECK_PROBES["stand"])
        if stand is None or stand:
            return False  # unsafe (called on an answered question), or broken
        return bool(probe(*self._RECHECK_PROBES["call"]))

    def _recheck_cache_path(self) -> typing.Optional[Path]:
        import os

        home = os.environ.get("XDG_DATA_HOME") or (
            os.path.join(os.path.expanduser("~"), ".local", "share")
        )
        return Path(home) / "oragon" / "recheck.json" if home else None

    def _cache_key(self, key: str) -> str:
        version = (getattr(self._engine, "info", None) or {}).get("version", "")
        return f"sdk:{key}@{version}"

    def _read_recheck_cache(self, key: str) -> typing.Optional[bool]:
        try:
            path = self._recheck_cache_path()
            if path is None:
                return None
            import json as _json

            cached = _json.loads(path.read_text())
            # Valid JSON of the wrong type reaches here as something with no
            # .get -- `null` and `[]` both parse cleanly. A cache that is not
            # an object holds nothing, which is what a missing file means too.
            if not isinstance(cached, dict):
                return None
            value = cached.get(self._cache_key(key))
            return value if isinstance(value, bool) else None
        except (OSError, ValueError):
            return None

    def _write_recheck_cache(self, key: str, verdict: bool) -> None:
        try:
            path = self._recheck_cache_path()
            if path is None:
                return
            import json as _json

            try:
                entries = _json.loads(path.read_text())
            except (OSError, ValueError):
                entries = {}
            # Same reason as the read path: a cache file that parses to a list
            # would take a string subscript and raise. Overwrite it instead --
            # this file is a measurement that can always be taken again.
            if not isinstance(entries, dict):
                entries = {}
            entries[self._cache_key(key)] = verdict
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_json.dumps(entries))
        except OSError:
            pass  # a cache that cannot be written costs a re-measure

    #: Below this share of drafted tokens confirmed, drafting is very likely
    #: costing more than it saves: the draft's own decodes are paid on every
    #: step, while only the confirmed ones buy anything. Measured break-even
    #: sits higher than this, so the warning stays quiet on a merely mediocre
    #: draft and speaks only where the loss is not in doubt.
    _DRAFT_WORTH_IT = 0.55

    #: Too few tokens to judge a rate on.
    _DRAFT_VERDICT_AFTER = 40

    def _judge_draft(self, usage: typing.Optional[typing.Mapping[str, typing.Any]]) -> None:
        """Say so when a draft model is making generation slower, not faster.

        Speculative decoding pays only when the main model confirms enough of
        what the draft proposes. Below that it is pure overhead, and silent
        overhead, because the answer is right either way and nothing in the
        response says the draft is the reason it took longer. The acceptance
        rate is the one number that settles it, so it is the one reported.
        """
        if self._draft_verdict_given or not usage:
            return
        if not getattr(self._engine, "_requested_draft", None):
            return
        produced = usage.get("completion_tokens") or 0
        if produced < self._DRAFT_VERDICT_AFTER:
            return
        accepted = usage.get("accepted_draft_tokens") or 0
        proposed = usage.get("proposed_draft_tokens")
        if proposed == 0:
            # Drafting never proposed anything: the draft was too unsure of
            # this continuation to be worth a decode. Nothing was spent, so
            # there is nothing to warn about; a pairing that keeps doing this
            # shows up as the rate below on the requests where it does try.
            self._draft_verdict_given = True
            return
        # Against what was proposed, not what was produced. Older engines send
        # no proposal count, and for them tokens produced is the only divisor
        # available. It understates a draft that proposed little and hit most
        # of it, which is the safe direction for a warning.
        divisor = proposed if proposed else produced
        rate = accepted / divisor
        if rate >= self._DRAFT_WORTH_IT:
            self._draft_verdict_given = True
            return
        self._draft_verdict_given = True
        warn(log, "draft_model_slows",
            "the draft model is confirming only %.0f%% of what it proposes, "
            "which usually makes generation slower rather than faster; drop "
            "draft_model= to compare, or try a draft closer to this model",
            rate * 100,
        )

    @property
    def engine(self) -> LocalEngine:
        return self._engine

    def _engine_kind(self) -> str:
        return "shared" if self._engine.socket_path is not None else "embedded"

    def _record(
        self,
        *,
        request_id: str,
        model: typing.Optional[str],
        started: float,
        finish: str,
        response: typing.Optional[ChatCompletionResponse] = None,
        error_code: typing.Optional[str] = None,
        ttft_ms: typing.Optional[float] = None,
    ) -> None:
        usage = response.usage if response is not None else None
        _observability.record_request(
            request_id=request_id,
            engine=self._engine_kind(),
            model=str(model) if model else "default",
            prompt_tokens=usage.get("prompt_tokens") if usage else None,
            completion_tokens=usage.get("completion_tokens") if usage else None,
            ttft_ms=ttft_ms,
            total_ms=(time.monotonic() - started) * 1000.0,
            finish=finish,
            error_code=error_code,
            session=self._session,
        )

    def generate(
        self,
        *,
        model: typing.Optional[LocalModels] = None,
        messages: typing.Sequence[typing.Any],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        response_schema: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Optional[Settings] = OMIT,
        stream: bool = False,
        tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]] = OMIT,
        tool_choice: typing.Optional[str] = OMIT,
        overflow: str = "error",
        directive: typing.Optional[typing.Dict[str, typing.Any]] = None,
        session: typing.Optional[str] = None,
    ) -> GenerateResult:
        """Generate a completion on-device.

        With `stream=False` this returns a `ChatCompletionResponse` identical in
        shape to the hosted client's. With `stream=True` it returns an iterator
        of text chunks, whose final value is the assembled response object.
        Streaming works with tools too: text chunks arrive as they are
        generated, `<tool_call>` blocks are held back rather than streamed
        half-written, and the final response carries the parsed `tool_calls`.
        A streamed tool reply is not corrected, though: a block the model
        mangled past parsing arrives as the text it is, where the same call
        without `stream` spends one round re-asking. It works with a JSON
        format as well; see `response_format` below for what a streamed
        document gives up in exchange for arriving early.

        `tools` takes standard function definitions
        (`{"type": "function", "function": {...}}`). When the model calls
        one, the response message carries `tool_calls` (arguments as a JSON
        string), `content` is None and `finish_reason` is "tool_calls"; append
        that message and the role="tool" results, then call again. `messages`
        accepts `MessageRequest`s and plain dicts interchangeably, so the
        response message and a `{"role": "tool", ...}` dict both append back.

        `overflow` is what happens when the conversation no longer fits the
        context window:
        - `"error"` (the default) raises `ContextOverflowError`. Nothing is
          dropped silently; the caller decides what its history is worth.
        - `"slide"` drops the oldest non-system turns and retries until the
          request fits, keeping the system prompt and the latest message.
          The overflow check is engine-side and pre-inference, so a retry
          costs a tokenize, not a generation. If nothing droppable remains
          (a single oversized message), the error is raised anyway.

        `response_format` changes what comes back, because structure is the
        SDK's job, not the caller's:
        - `{"type": "choice", "choices": ["SAME", "DIFFERENT"]}` returns a
          `Decision`: the model answers in plain words, generation is capped
          short, and the label is parsed back out. Small models answer this
          both faster and better than JSON. Optional `"reason": False` asks
          for the bare label. `Settings(thinking=True)` is the accuracy
          mode: the model is shown the answer it just gave and asked to
          check it, and may revise. A check that reaches no clear verdict
          leaves the first answer standing, so most cases come back
          unchanged, but one that declares a different verdict does
          replace it, and that can go either way. Whether it pays is a
          property of the model: some models gain a great deal from the
          check, others barely move. It costs at least one more round:
          roughly twice the latency, or more.
          `qwen2.5-0.5b` and
          `qwen3-0.6b` hand back their first answer every time and refuse
          the flag outright rather than charge for a dial that cannot move.
        - `{"type": "json_schema", "schema": {...}}` or `{"type":
          "json_object"}` returns the parsed JSON value itself (dict or
          list): the schema is rendered into the prompt, the reply's JSON is
          dug out of any prose or fences and checked against the schema.
          Top-level arrays work: `{"type": "array", "items": {...}}` checks
          row by row. On a failed check the SDK quietly retries once with the
          validation errors quoted back; if the model still cannot comply it
          raises `ExtractionError`. Callers get valid data or an exception,
          never something in between.

          With `stream=True` the same request streams the document: the chunks
          are the JSON itself, with any prose or fences the model wrapped it in
          filtered out, and the final item is the parsed value. What a stream
          cannot have is the corrective retry (bytes already handed over
          cannot be taken back), so a document that fails the check raises
          `ExtractionError` without a second attempt. Stream for the first
          bytes early; ask without it for the retry.

          `tools` may be declared alongside a JSON format. A model offered a
          function and a schema can answer with either, so it is given the
          choice: a tool call comes back as an ordinary response with
          `tool_calls` set (run the tool, append the result, call again), and
          anything else is treated as the document.

        How much of that is a guarantee differs by format, and it is worth
        knowing which you have. A schema (`response_schema=`, or
        `{"type": "json_schema", ...}`) is compiled to a grammar and applied
        while the engine decodes, so a token that would break the shape is
        never available to choose; a schema outside what the compiler covers
        falls back to prompting, and the validate-and-retry above is what
        holds then. A bare `{"type": "json_object"}` has no shape to compile,
        and the `choice` format is prompt-side by design; there a model can
        still ignore the format, which a choice reports as
        `Decision.matched=False`.

        For `{"type": "choice", ...}`, `choices` may be a list of labels or a
        mapping of label to a one-line description of when it applies. Prefer
        the mapping for routing-style label sets (bare labels invite the model
        to match on surface words), and pass `"reason": False` there too:
        descriptions and skipping the reasoning round both tend to make
        routing more accurate, and the reasoning round costs several times
        the latency. Keep `reason` on for
        judgement calls where the answer should be weighed, not routed.

        `response_schema` is the short spelling for the JSON case: pass the
        schema dict directly instead of wrapping it in a response_format.

        `session` names the conversation this request continues: any stable
        string of your choosing per conversation. It is purely a speed hint:
        the engine keeps that conversation's computed prompt state warm, and
        can bring it back after the conversation was idle or the engine
        restarted, so long chats and agent loops resume without re-processing
        their whole history. Answers are identical with or without it.
        """
        if overflow not in ("error", "slide"):
            raise ApiError(
                body=f"overflow={overflow!r} is not a policy; use 'error' or 'slide'"
            )
        if response_schema is not OMIT and response_schema is not None:
            if response_format is not OMIT and response_format is not None:
                raise ApiError(
                    body="pass response_format or response_schema, not both"
                )
            response_format = {"type": "json_schema", "schema": response_schema}
        grammar_format: typing.Optional[typing.Dict[str, typing.Any]] = None
        # The schema a streamed JSON reply will be checked against, when one
        # was asked for. None means this request is not streaming a document.
        stream_schema: typing.Optional[typing.Dict[str, typing.Any]] = None
        if response_format is not OMIT and response_format is not None:
            choice_format = _decide.parse_choice_format(response_format)
            json_schema = _decide.parse_json_format(response_format)
            if choice_format is None and json_schema is None:
                # Anything else needs a grammar compiled into the sampler.
                # Engines that can advertise it in their greeting and get the
                # format verbatim; for the rest, accepting and dropping it
                # would hand back unconstrained text that looks like a
                # success, so refuse instead.
                if "grammar" not in self._engine_features():
                    raise ApiError(
                        body="unsupported response_format for this local engine; "
                        "use {'type': 'choice', ...}, {'type': 'json_schema', ...} "
                        "or {'type': 'json_object'}"
                    )
                grammar_format = response_format
            elif choice_format is not None:
                # A decision is one label needled out of the finished reply,
                # and nothing can be handed over before the reply ends.
                if stream:
                    raise ApiError(
                        body="stream=True with the 'choice' response_format is not "
                        "supported; the verdict is parsed from the whole reply. "
                        "Ask for JSON instead, which does stream."
                    )
                if tools is not OMIT and tools:
                    raise ApiError(
                        body="the 'choice' response_format with tools is not supported; "
                        "run the tool rounds first, then the decision call"
                    )
                labels, want_reason, descriptions = choice_format
                self._check_thinking(model, settings)
                # The overflow policy travels into every round the format
                # helpers run, so a long history slides there too.
                return _decide.run(
                    functools.partial(self.generate, overflow=overflow),
                    model=model,
                    messages=messages,
                    choices=labels,
                    reason=want_reason,
                    descriptions=descriptions,
                    settings=settings,
                    context=context,
                )
            elif stream:
                # Streamed JSON is the one case `run_json` cannot own: its
                # corrective round re-asks the model, and bytes already yielded
                # cannot be taken back. So a stream gets the other half of the
                # promise instead: the document and nothing else as it
                # arrives, checked once it ends (`_emit`). The engine's
                # OpenAI-compatible endpoint serves the same to any HTTP
                # caller, so the SDK does too. A caller who wants the retry
                # rather than the tokens asks without `stream`.
                stream_schema = json_schema
                directive = {"kind": "json"}
                if json_schema:
                    directive["schema"] = json_schema
            else:
                # The tools travel into the rounds. A model offered a function
                # and a schema may legitimately answer with either, and the
                # engine's door serves the pair, so this is served too, and
                # the tool call comes back as a tool call (see `run_json`).
                return _decide.run_json(
                    functools.partial(
                        self.generate,
                        overflow=overflow,
                        tools=tools,
                        tool_choice=tool_choice,
                    ),
                    model=model,
                    messages=messages,
                    schema=json_schema,
                    settings=settings,
                    context=context,
                )

        active_tools = list(tools) if tools is not OMIT and tools else None
        choice = tool_choice if tool_choice is not OMIT and tool_choice else "auto"
        forced_choice: typing.Optional[str] = None
        if active_tools:
            if choice not in ("auto", "none"):
                # "required" and named forcing are grammar work: a prompt-side
                # nudge would only pretend to force. An engine that has the
                # grammar advertises "tool_choice" and enforces it; otherwise
                # refuse rather than fake it.
                if "tool_choice" not in self._engine_features():
                    raise ApiError(
                        body=f"tool_choice={choice!r} is not supported by this "
                        "local engine yet; use 'auto' or 'none'"
                    )
                forced_choice = choice
            if choice == "none":
                active_tools = None

        self._check_model(model)
        wire = [_to_wire(m) for m in messages]
        # Read before the next line flattens tool results into user turns:
        # afterwards there is nothing left to tell a result from a question.
        already_answered = answered_already(wire)
        if active_tools or any(
            m.get("tool_calls") or m["role"] == "tool" for m in wire
        ):
            # Tool history must be flattened even on a round that declares no
            # tools (the final synthesis call): the engine only ever sees
            # system/user/assistant turns of plain text.
            wire = render_conversation(wire)

        # Whether the model reasons natively, decided per request. Off
        # unless asked for, in both shapes of answer, for two reasons.
        #
        # A structured answer never wants it: `Settings(thinking=True)`
        # there is `_decide`'s own second round, whose re-check the parser
        # has to be able to read. Letting the model *also* reason natively
        # puts two mechanisms on one short token budget: the native block
        # runs long, the cap arrives mid-thought, and the verdict never gets
        # written. `_decide` strips the flag before it calls back in here,
        # so a decision round reaches this line with `reason` already False.
        #
        # Free-form chat has no parser to satisfy, but it has the same
        # budget problem: a reasoning model can spend well past the engine's
        # default 512 tokens thinking, and a caller who set no settings at
        # all would get an empty reply and no clue why. A default that
        # returns nothing is worse than one that skips the reasoning, so
        # reasoning stays opt-in, and when it is opted into, the budget
        # goes up with it (`_REASONING_MAX_TOKENS` below), because
        # `thinking=True` is a request for a better answer and an answer
        # that never arrives is not one. The tags come off either way; this
        # only decides whether the model spends tokens filling them.
        #
        # Only asked of models that reason: the directive is appended to the
        # caller's own message, so sending it to a model that does not speak
        # the dialect edits the prompt for nothing.
        structured = directive is not None or grammar_format is not None
        reason = (
            False if structured
            else bool(settings.thinking) if isinstance(settings, Settings)
            else False
        )
        name = self._effective_model(model)
        suppressible = can_suppress_thinking(name)
        if not reason and suppressible:
            wire = suppress_thinking(wire)
        elif reasons_natively(name) and not suppressible:
            # Reasons always, with no directive that stops it. Everything
            # above about keeping reasoning off a short budget still holds;
            # it simply cannot be arranged here, so the budget grows to fit
            # the reasoning instead. This is the one path that reaches the
            # structured rounds too: `_decide` caps a decision at a couple of
            # dozen tokens because a label is short, which is right about the
            # label and fatal for a model that must think first.
            settings = _with_reasoning_headroom(
                settings, getattr(self._engine, "n_ctx", None)
            )
        elif reason and settings.max_tokens is None:
            # Room for the reasoning *and* the answer after it. Only when the
            # caller named no budget of their own: a caller who said 200
            # meant 200.
            settings = Settings(
                **{**settings.dict(), "max_tokens": _REASONING_MAX_TOKENS}
            )

        extra: typing.Dict[str, typing.Any] = {}
        if active_tools:
            # Definitions travel as data; the engine composes the tools
            # section around them.
            self._require_directives("tools")
            extra["tools"] = active_tools
        if directive is not None:
            self._require_directives("this response_format")
            extra["directive"] = directive
        if forced_choice is not None:
            # Only reachable when the engine advertised the capability; it
            # enforces the choice with a grammar over the rendered prompt.
            extra["tool_choice"] = forced_choice
        if grammar_format is not None:
            # Same gate as above: forwarded only to an engine that declared
            # "grammar", never dropped on one that would ignore it.
            extra["response_format"] = grammar_format
        if session:
            # A speed hint, not a semantic switch: with it the engine pages
            # this conversation's computed state to disk on eviction and back
            # on return. Dropping it on an engine that predates the feature
            # changes nothing but latency, so this gate degrades instead of
            # refusing, unlike the correctness gates above.
            if "sessions" in self._engine_features():
                extra["session"] = session
            else:
                log.debug(
                    "engine predates the 'sessions' feature; "
                    "session hint dropped"
                )

        if stream:
            return self._stream_generation(
                wire, context, settings, model, overflow, active_tools, extra,
                stream_schema, already_answered,
            )

        started = time.monotonic()
        try:
            event = self._generate_with_overflow(wire, context, settings, overflow, extra)
        except LocalEngineError as failure:
            self._record(
                request_id=f"local-{uuid.uuid4().hex}", model=model,
                started=started, finish="error", error_code=failure.error_code,
            )
            raise
        # Reasoning comes off before anything parses the reply, including
        # the tool-call parser, which would otherwise read a <tool_call> the
        # model was only thinking about as one it decided to make.
        reasoning, answer = split_reasoning(event.get("text", ""))
        # The engine's router already decided this reply needs no call.
        routed_answer = event.get("routed") == "answer"
        response = None
        if active_tools:
            content, calls = keep_runnable(*parse_tool_calls(answer), active_tools, answer)
            if content and "<tool_call>" in content:
                # A block the parser refused to guess at was left in the
                # visible text, where a framework would mis-read it as a
                # plain answer. One corrective round re-asks with the fault
                # named (the wording is the engine's); a model whose answer
                # genuinely needs no tool is offered plain text. Best-effort:
                # if the round itself fails (an engine predating the
                # directive, a timeout), the original reply stands rather
                # than becoming an error.
                try:
                    event = self._generate_with_overflow(
                        [
                            *wire,
                            {"role": "assistant", "content": answer},
                            {"role": "user", "directive": {"kind": "tool_retry"}},
                        ],
                        context,
                        settings,
                        overflow,
                        extra,
                    )
                except LocalEngineError:
                    warn(log, "tool_call_uncorrected",
                        "a malformed tool call could not be corrected; "
                        "returning the reply as plain text"
                    )
                else:
                    reasoning, answer = split_reasoning(event.get("text", ""))
                    content, calls = keep_runnable(*parse_tool_calls(answer), active_tools, answer)
            if calls and forced_choice is None and directive is None:
                # Every call already made and answered since the caller last
                # spoke: the model is asking for facts it holds. Returning
                # them makes the caller's own loop run their functions again,
                # and the sixth `send_email` is a sixth email. One round with
                # the tools withdrawn turns what it knows into the answer; a
                # repeat that survives even that is dropped, because a loop
                # that cannot end is worse than a missing call the model
                # already has the answer to.
                if already_answered and not unanswered(calls, already_answered):
                    log.debug(
                        "every requested call was answered already this turn; "
                        "asking for the answer instead"
                    )
                    try:
                        # Withdrawing the tools is done by not offering them,
                        # which is what `tool_choice="none"` does above; the
                        # wire has no field for it.
                        settled = self._generate_with_overflow(
                            wire, context, settings, overflow,
                            {k: v for k, v in extra.items() if k != "tools"},
                        )
                    except LocalEngineError:
                        log.debug("the settling round failed; the calls stand")
                    else:
                        event = settled
                        reasoning, settled_answer = split_reasoning(settled.get("text", ""))
                        content, calls = keep_runnable(
                            *parse_tool_calls(settled_answer), active_tools, settled_answer
                        )
                        calls = unanswered(calls, already_answered)
                        answer = settled_answer
                        if not calls and not content:
                            # The model repeated itself even with nothing to
                            # call. Its words are all there is, so they are
                            # what the caller gets.
                            content = settled_answer.strip() or None

            if (
                not calls
                and answer.strip()
                and forced_choice is None
                and directive is None
                and not routed_answer
                and self._recheck_worthwhile(model)
            ):
                # Route recheck: the reply is prose while tools are declared.
                # Did the model just *describe* needing information a declared
                # function obtains ("I would need to search…")? One round lets
                # it check its own answer, the pattern the choice templates
                # proved out. A call wins; STAND, prose, or any failure means
                # this answer stands: the round can only ever add the call.
                try:
                    recheck = self._generate_with_overflow(
                        [
                            *wire,
                            {"role": "assistant", "content": answer},
                            {"role": "user", "directive": {"kind": "tool_recheck"}},
                        ],
                        context,
                        settings,
                        overflow,
                        extra,
                    )
                except LocalEngineError:
                    log.debug("tool recheck round failed; the answer stands")
                else:
                    _, checked = split_reasoning(recheck.get("text", ""))
                    promoted_content, promoted = promote_recheck(checked, active_tools)
                    # A promotion of a call already answered this turn is how
                    # a hand-written loop ends up running the same function
                    # five more times: the model replies in prose, the round
                    # reads that as "it meant to call", and the caller runs it
                    # again. The answer it already has stands instead.
                    promoted = unanswered(promoted, already_answered)
                    if promoted:
                        event = recheck
                        reasoning, answer = split_reasoning(recheck.get("text", ""))
                        content, calls = promoted_content, promoted
            if calls:
                response = _to_response(
                    event, model, content=content, tool_calls=calls, reasoning=reasoning
                )
        if response is None:
            response = _to_response(event, model, content=answer, reasoning=reasoning)
        if reasoning and not answer and event.get("finish_reason") == "length":
            # Ran out of room before answering. Nothing in the response says
            # so; say it here, and say something the caller can act on,
            # which for a model that always reasons is not "turn it off".
            if reasons_natively(name) and not suppressible:
                warn(log, "reasoning_cannot_be_stopped",
                    "%s reasons before it answers and has no way to be asked "
                    "not to; it spent the whole token budget thinking. Raise "
                    "max_tokens, or ask a model that answers directly",
                    name,
                )
            else:
                warn(log, "reasoning_used_budget",
                    "the model used the whole token budget reasoning and never "
                    "reached an answer; raise max_tokens, or leave thinking off"
                )
        finish = response.choices[0].finish_reason if response.choices else None
        self._judge_draft(response.usage)
        self._record(
            request_id=response.id, model=model, started=started,
            finish=finish or "stop", response=response,
        )
        return response

    def act(
        self,
        *,
        model: typing.Optional[LocalModels] = None,
        messages: typing.Union[str, typing.Sequence[typing.Any]],
        tools: typing.Sequence[typing.Callable[..., typing.Any]],
        settings: typing.Optional[Settings] = OMIT,
        context: typing.Optional[str] = OMIT,
        max_rounds: int = 8,
        overflow: str = "error",
        session: typing.Optional[str] = None,
        on_tool: typing.Optional[typing.Callable[[str, dict, str], None]] = None,
        on_round: typing.Optional[
            typing.Callable[[str, typing.List[str]], None]
        ] = None,
    ) -> ChatCompletionResponse:
        """Let the model call plain Python functions until it has an answer.

        The multi-step version of `generate(tools=...)`: pass functions
        (their signatures, type hints and docstrings become the tool
        definitions) and the SDK runs the rounds: generate, execute what
        the model asked for, append the results, repeat. Returns the final
        response once the model answers in plain text (or the round budget
        runs out, when one last tool-free call produces the answer).

            def get_weather(city: str) -> dict:
                \"\"\"Current weather for a city.\"\"\"
                return {"city": city, "temp_c": 22}

            response = client.chat.act(
                model=model,
                messages="Weather in Lagos?",
                tools=[get_weather],
            )

        `tools` may also hold MCP servers (`oragon.MCPServer`): each one
        offers the model its own tools next to your functions, and the SDK
        runs a call on that server. See `oragon.mcp` for how names that
        clash are told apart.

        `messages` takes a plain string or a message list. Pass a *list*
        and it is extended in place with every round: after the call you
        hold the full transcript, so when the model answers with a
        clarifying question you append the user's reply to the same list
        and call `act()` again; nothing is lost between turns.

        Independent calls in one round run in parallel; their results are
        appended in the model's call order, so transcripts stay
        deterministic. A tool that raises hands its error to the model as
        the result, so it can retry with better arguments or explain.

        Two progress hooks, both optional and read-only:
        `on_round(narration, call_names)` fires when the model requests
        tools, with whatever it said alongside the calls;
        `on_tool(name, arguments, result)` fires per executed call.

        `session`, as on `generate`, names this conversation so the engine
        keeps its computed prompt state warm across rounds and restarts.
        It is worth passing here especially: every round replays the
        transcript.
        """
        from .._act import run_act

        generate = functools.partial(
            self.generate, model=model, settings=settings,
            context=context, overflow=overflow, session=session,
        )
        return run_act(
            generate, messages=messages, tools=tools,
            max_rounds=max_rounds, on_tool=on_tool, on_round=on_round,
        )

    def _check_thinking(self, model: typing.Optional[LocalModels], settings: typing.Any) -> None:
        """Refuse `Settings(thinking=True)` on a model that cannot use it.

        The mode is a second round in which the model reviews the answer it
        just gave, and the smallest models have no second opinion to give:
        measured, they hand back their first answer unchanged every time.
        Running it anyway would charge the caller roughly double for an
        identical result while leaving them believing they turned the
        accuracy dial up, so this is an error, not
        a quiet no-op. The rest of the request is unaffected: the same call
        without the flag is the answer they would have got.
        """
        if not (isinstance(settings, Settings) and settings.thinking):
            return
        name = self._effective_model(model)
        if supports_thinking(name):
            return
        raise ApiError(
            body=f"Settings(thinking=True) is not available for {name}: measured "
            "on this model, the re-check round hands back the answer it already "
            "gave, so the flag would cost a second round and change nothing. "
            "Leave it off for this model, or run the decision on qwen2.5-1.5b "
            "or larger."
        )

    def _require_directives(self, what: str) -> None:
        """Refuse rather than degrade when the engine cannot render prompts.

        The instructional wording lives in the engine; an engine
        that predates the `directives` feature would receive the intent and
        silently declare nothing, which would read as the model ignoring the
        caller. Failing closed matches every other feature gate here.
        """
        if "directives" not in self._engine_features():
            raise ApiError(
                body=f"{what} needs an engine with compiled-in prompt "
                "rendering (feature 'directives'); this engine predates it; "
                "rebuild or upgrade the serve binary"
            )

    def _engine_features(self) -> typing.FrozenSet[str]:
        """What the engine's greeting declared it can do. Fail closed: an
        engine that cannot be reached, or that predates feature declarations,
        has no features."""
        try:
            self._engine.start()
        except Exception:
            return frozenset()
        return frozenset(self._engine.info.get("features") or ())

    def _generate_with_overflow(
        self,
        wire: typing.List[typing.Dict[str, typing.Any]],
        context: typing.Optional[str],
        settings: typing.Optional[Settings],
        overflow: str,
        extra: typing.Optional[typing.Dict[str, typing.Any]] = None,
    ) -> typing.Dict[str, typing.Any]:
        """One non-streaming engine round, applying the overflow policy."""
        attempt = wire
        while True:
            payload = _build_payload(list(attempt), context, settings)
            if extra:
                payload.update(extra)
            try:
                return self._engine.generate(payload)
            except ContextOverflowError as overflowed:
                attempt = self._slide_or_raise(attempt, overflow, overflowed)

    def _slide_or_raise(
        self,
        wire: typing.List[typing.Dict[str, typing.Any]],
        overflow: str,
        overflowed: ContextOverflowError,
    ) -> typing.List[typing.Dict[str, typing.Any]]:
        """The shorter history to retry with, or re-raise the overflow.

        The error is passed in rather than re-raised bare: a bare `raise` here
        works only because every caller happens to be inside the matching
        `except`, and becomes a RuntimeError about no active exception the
        first time one is not.
        """
        if overflow != "slide":
            raise overflowed
        smaller = _slide_window(wire)
        if smaller is None:
            # A single message bigger than the window: no history to drop
            # could ever make it fit, so the caller needs the real error.
            raise overflowed
        log.info(
            "context overflow: dropped %d oldest turn(s), retrying with %d",
            len(wire) - len(smaller),
            len(smaller),
        )
        return smaller

    def _effective_model(self, model: typing.Optional[LocalModels]) -> str:
        """The model this request will actually run against.

        `model=` is optional (the client was constructed with one), so any
        per-request decision that reads the argument alone is wrong exactly
        when the caller relied on that default. Falls back to the name the
        engine was asked for, which a shared engine keeps unresolved.
        """
        if model:
            return str(model)
        engine = self._engine
        if engine is None:
            return ""
        return str(
            getattr(engine, "_requested_model", None)
            or getattr(engine, "_model", None)
            or ""
        )

    def _check_model(self, model: typing.Optional[LocalModels]) -> None:
        """Refuse a request for a model the engine is not holding.

        Only meaningful for a shared engine, where the model was chosen by
        whoever started it. Without this check, asking for `qwen2.5-1.5b` against
        an engine holding `qwen2.5-0.5b` quietly answers with the wrong model:
        the response even echoes back the name you asked for, so nothing looks
        wrong until the quality does.
        """
        if not model or self._engine is None or self._engine.socket_path is None:
            return
        # The engine reports what it holds in its greeting, so connect first.
        # Idempotent, and for a shared engine it is a connect, not a load.
        self._engine.start()
        loaded = self._engine.info.get("model")
        if not loaded:
            return
        if _public_name(Path(loaded)).lower().startswith(str(model).lower()):
            return
        raise ApiError(
            body=(
                f"the shared engine is holding {_public_name(Path(loaded))!r}, "
                f"not {str(model)!r}.\n"
                "Ask for the model it has, restart it with the one you want, "
                'or use engine="embedded" to load your own.'
            )
        )

    def _stream_generation(
        self,
        wire: typing.List[typing.Dict[str, typing.Any]],
        context: typing.Optional[str],
        settings: typing.Optional[Settings],
        model: typing.Optional[LocalModels],
        overflow: str,
        active_tools: typing.Optional[typing.List[typing.Dict[str, typing.Any]]],
        extra: typing.Dict[str, typing.Any],
        json_schema: typing.Optional[typing.Dict[str, typing.Any]] = None,
        already_answered: typing.Optional[typing.Set[typing.Tuple[str, str]]] = None,
    ) -> typing.Iterator[typing.Any]:
        """One streaming round: overflow policy first, then token filtering.

        Overflow is engine-side and pre-inference, so it always surfaces on
        the attempt to read the first event; sliding can happen there without
        ever taking back text already yielded to the caller.
        """
        attempt = wire
        started = time.monotonic()
        while True:
            payload = _build_payload(list(attempt), context, settings)
            if extra:
                payload.update(extra)
            try:
                # Both inside the try: a generator-based engine raises on the
                # first read, a plainer one on the call itself.
                events = self._engine.stream(payload)
                first = next(events)
            except StopIteration:
                return
            except ContextOverflowError as overflowed:
                attempt = self._slide_or_raise(attempt, overflow, overflowed)
                continue
            # `sent` is bound as a default so the closure carries the wire
            # this round actually sent, not whatever the loop variable holds
            # later; the loop returns below, but the binding says so.
            def recheck(
                answer: str,
                sent: typing.List[typing.Dict[str, typing.Any]] = attempt,
            ) -> typing.Optional[typing.Any]:
                # The route recheck, exactly as the buffered round runs it:
                # the reply was prose while tools were declared, so the model
                # gets one round to say whether it meant to call one. Without
                # it, the same question with the same tools could call
                # `web_search` buffered and answer "I don't have access to
                # real-time data" streamed. A caller must not be able to tell
                # the two apart.
                if (
                    not active_tools
                    or json_schema is not None
                    or "tool_choice" in extra
                    or "directive" in extra
                    or not answer.strip()
                    or not self._recheck_worthwhile(model)
                ):
                    return None
                try:
                    checked_event = self._generate_with_overflow(
                        [
                            *sent,
                            {"role": "assistant", "content": answer},
                            {"role": "user", "directive": {"kind": "tool_recheck"}},
                        ],
                        context,
                        settings,
                        overflow,
                        extra,
                    )
                except LocalEngineError:
                    log.debug("tool recheck round failed; the answer stands")
                    return None
                _, checked = split_reasoning(checked_event.get("text", ""))
                # The content the recheck offers is dropped: the prose is
                # already streamed and cannot be taken back. Only the call
                # can still change the turn's ending.
                _, promoted = promote_recheck(checked, active_tools)
                promoted = unanswered(promoted, already_answered or set())
                return promoted or None

            yield from self._emit(
                itertools.chain([first], events), model, active_tools, started,
                json_schema, recheck,
            )
            return

    def _emit(
        self,
        events: typing.Iterator[typing.Dict[str, typing.Any]],
        model: typing.Optional[LocalModels],
        active_tools: typing.Optional[typing.List[typing.Dict[str, typing.Any]]],
        started: float,
        json_schema: typing.Optional[typing.Dict[str, typing.Any]] = None,
        recheck: typing.Optional[
            typing.Callable[[str], typing.Optional[typing.Any]]
        ] = None,
    ) -> typing.Iterator[typing.Any]:
        """Token events to text chunks; the terminal event to a response.

        With tools active, `<tool_call>` markup never reaches the caller as
        text: `StreamToolParser` holds it back chunk by chunk, and the calls
        arrive parsed on the final response, exactly as they would have
        non-streaming.

        Reasoning is filtered the same way, and always: any model may emit
        it, tools or not. It runs first, so the tool parser never sees a
        `<tool_call>` the model was only thinking about.

        `json_schema` turns this into a document stream: only what is inside
        the JSON reaches the caller (no fences, no "Sure, here you go"), and
        the terminal item is the parsed value rather than a response object,
        which is what the same request returns without `stream`. The scanner is
        the one the buffered path uses over the finished text, so both shapes of
        one request yield the same document.
        """
        think = StreamThinkFilter()
        parser = StreamToolParser() if active_tools else None
        scan = _decide.JsonScan() if json_schema is not None else None

        def _visible(chunk: str) -> str:
            """One chunk through every filter, in dialect order."""
            chunk = think.push(chunk)
            if parser is not None and chunk:
                chunk = parser.push(chunk)
            if scan is not None and chunk:
                # Last, so the document is looked for in what the caller would
                # have seen rather than in reasoning written on the way there.
                chunk = scan.feed(chunk)
            return chunk
        ttft_ms: typing.Optional[float] = None

        def _final(response: ChatCompletionResponse) -> ChatCompletionResponse:
            finish = response.choices[0].finish_reason if response.choices else None
            self._judge_draft(response.usage)
            self._record(
                request_id=response.id, model=model, started=started,
                finish=finish or "stop", response=response, ttft_ms=ttft_ms,
            )
            return response

        try:
            for event in events:
                if event["type"] == "token":
                    if ttft_ms is None:
                        ttft_ms = (time.monotonic() - started) * 1000.0
                    text = _visible(event["text"])
                    if text:
                        yield text
                    continue
                tail = think.flush()
                if parser is not None:
                    tail = (parser.push(tail) if tail else "") + parser.flush()
                if tail:
                    yield tail
                reasoning, answer = split_reasoning(event.get("text") or think.full)
                if parser is not None:
                    content, calls = keep_runnable(*parse_tool_calls(answer), active_tools, answer)
                    if not calls and recheck is not None and event.get("routed") != "answer":
                        # The prose has already been streamed, and cannot be
                        # taken back; what the recheck can still do is end the
                        # turn with the call, so a caller's loop runs the tool
                        # and asks again, exactly as it would have buffered.
                        promoted = recheck(answer)
                        if promoted:
                            calls = promoted
                    if calls:
                        # A call outranks a document: the model answered by
                        # asking for information, so there is nothing to check
                        # a schema against yet. Same resolution as the buffered
                        # round and as the engine's door.
                        yield _final(
                            _to_response(
                                event, model, content=content,
                                tool_calls=calls, reasoning=reasoning,
                            )
                        )
                        return
                if scan is not None:
                    # Checked now that it is whole, which is as early as a
                    # stream allows. Nothing can be retried (the document has
                    # already been handed over piece by piece), so the verdict
                    # is what the caller gets: the parsed value, or the same
                    # ExtractionError the buffered path raises, carrying the
                    # reply so an invalid document can still be looked at.
                    document = scan.seen
                    data, errors = _decide.check_json_reply(json_schema, document)
                    _final(
                        _to_response(
                            event, model, content=document, reasoning=reasoning
                        )
                    )
                    if errors:
                        raise _decide.ExtractionError(errors, answer)
                    yield data
                    return
                yield _final(
                    _to_response(event, model, content=answer, reasoning=reasoning)
                )
        except LocalEngineError as failure:
            self._record(
                request_id=f"local-{uuid.uuid4().hex}", model=model,
                started=started, finish="error",
                error_code=failure.error_code, ttft_ms=ttft_ms,
            )
            raise


def _slide_window(
    wire: typing.List[typing.Dict[str, typing.Any]]
) -> typing.Optional[typing.List[typing.Dict[str, typing.Any]]]:
    """A shorter history: the oldest droppable turns removed, or None.

    System turns are never dropped (they are configuration, not history), and
    neither is the final message, which is the request itself. Half of what
    remains goes per call rather than one turn, so a deeply overflowed
    conversation converges in a few cheap retries instead of many.

    Operates on flattened wire turns (plain system/user/assistant), so there
    are no tool-call/tool-result pairs left to orphan.
    """
    droppable = [
        index
        for index, message in enumerate(wire[:-1])
        if message["role"] != "system"
    ]
    if not droppable:
        return None
    dropped = set(droppable[: max(1, len(droppable) // 2)])
    return [m for index, m in enumerate(wire) if index not in dropped]


def _to_wire(message: typing.Any) -> typing.Dict[str, typing.Any]:
    """One message, typed or plain dict, to a wire dict.

    Read field-by-field rather than via `to_json()` because that helper stamps
    a `created_at` the engine has no use for. Dicts are accepted so the
    response's own message and a `{"role": "tool", ...}` literal append back
    into a history without conversion, as the hosted dialect allows.
    """
    if isinstance(message, dict):
        # `directive` is a named substitution the engine renders itself: the
        # SDK sends the intent, never the words.
        return {
            key: message[key]
            for key in ("role", "content", "tool_calls", "tool_call_id", "directive")
            if message.get(key) is not None
        }
    out: typing.Dict[str, typing.Any] = {"role": message.role, "content": message.content}
    calls = getattr(message, "tool_calls", None)
    if calls:
        out["tool_calls"] = [c.to_json() for c in calls]
    call_id = getattr(message, "tool_call_id", None)
    if call_id:
        out["tool_call_id"] = call_id
    return out


def _build_payload(
    wire: typing.List[typing.Dict[str, typing.Any]],
    context: typing.Optional[str],
    settings: typing.Optional[Settings],
) -> typing.Dict[str, typing.Any]:
    """Assemble the server request around already-flattened wire messages.

    Typed `MessageRequest`s are tolerated and converted, so the helper can be
    used directly with the same message values `generate()` takes.
    """
    wire = [m if isinstance(m, dict) else _to_wire(m) for m in wire]
    if context is not OMIT and context:
        # The hosted API takes `context` as a separate field; locally the
        # equivalent is to fold it into the system turn.
        if wire and wire[0]["role"] == "system":
            wire[0] = {"role": "system", "content": f"{wire[0]['content']}\n\n{context}"}
        else:
            wire.insert(0, {"role": "system", "content": context})

    payload: typing.Dict[str, typing.Any] = {"id": uuid.uuid4().hex, "messages": wire}

    if settings is not OMIT and settings is not None:
        values = settings.dict() if hasattr(settings, "dict") else dict(settings)
        for key in _WIRE_SETTINGS:
            if values.get(key) is not None:
                payload[key] = values[key]
        if values.get("stop"):
            payload["stop"] = list(values["stop"])

    return payload


def _to_response(
    event: typing.Dict[str, typing.Any],
    model: typing.Optional[str],
    content: typing.Optional[str] = OMIT,
    tool_calls: typing.Optional[typing.List[typing.Dict[str, typing.Any]]] = None,
    reasoning: typing.Optional[str] = None,
) -> ChatCompletionResponse:
    """Build the hosted API's response shape from a `done` event.

    Reusing `ChatCompletionResponse.from_json` (rather than constructing the
    model directly) keeps local and hosted responses parsed by the same code
    path, so they cannot drift apart.
    """
    prompt_tokens = event.get("prompt_tokens", 0)
    completion_tokens = event.get("completion_tokens", 0)
    generation_ms = event.get("generation_ms", 0.0)

    message: typing.Dict[str, typing.Any] = {
        "role": "assistant",
        "content": event.get("text", "") if content is OMIT else content,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning:
        message["reasoning"] = reasoning

    return ChatCompletionResponse.from_json(
        {
            "data": {
                "id": f"local-{event.get('id', uuid.uuid4().hex)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model or "local",
                "choices": [
                    {
                        "message": message,
                        "finish_reason": "tool_calls" if tool_calls else event.get("finish_reason"),
                        "index": 0,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    # Prompt tokens answered from the previous request's KV
                    # cache rather than recomputed.
                    "cached_tokens": event.get("cached_tokens", 0),
                    # Which cache answered this, if one did. Absent on an
                    # answer the model actually wrote, so the presence of the
                    # field is the whole signal.
                    "served_from": event.get("served_from"),
                    # Completion tokens proposed by the draft model and
                    # confirmed by the main one; 0 without a draft_model.
                    "accepted_draft_tokens": event.get("accepted_draft_tokens", 0),
                    # How many it proposed at all. The denominator the
                    # acceptance rate wants, and the one number that separates
                    # "the draft never ran" from "it ran and missed".
                    "proposed_draft_tokens": event.get("proposed_draft_tokens", 0),
                    "prefill_ms": event.get("prefill_ms"),
                    "generation_ms": generation_ms,
                    "tokens_per_second": (
                        completion_tokens / (generation_ms / 1000.0)
                        if generation_ms
                        else None
                    ),
                },
            }
        }
    )
