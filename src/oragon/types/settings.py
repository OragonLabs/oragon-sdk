import datetime as dt
import typing

from .._core.datetime_utils import serialize_datetime
from .._core.pydantic_utilities import pydantic_v1


class Settings(pydantic_v1.BaseModel):
    """Sampling settings for a generation request.

    Every field is optional; a field left unset falls back to the engine's
    default. An unknown field name is an error, not a silent no-op: a
    typo'd `max_token=` should fail at the call site, not sample with the
    default forever. Tool definitions are not settings; pass `tools=` and
    `tool_choice=` directly to `generate()` alongside `messages`.
    """

    temperature: typing.Optional[float] = None
    """0 (or unset) is greedy and deterministic; below 0 is greedy too. Above 0
    samples, and there is no upper limit: high values read as noise."""

    max_tokens: typing.Optional[int] = None
    """The most tokens the answer may use: a whole number, 0 or more. 0 answers
    nothing (the prompt is still read)."""

    stop: typing.Optional[typing.List[str]] = None
    top_p: typing.Optional[float] = None
    """Sample only from the likeliest tokens whose chances add up to this: a
    number from 0 to 1."""

    top_k: typing.Optional[int] = None
    """Sample only from this many likeliest tokens. 0 or below turns it off."""

    seed: typing.Optional[int] = None
    """Fixes the sampling draw, so a temperature above 0 stays reproducible:
    a whole number, 0 or more."""

    reproducible: typing.Optional[bool] = None
    """Answer without reusing work from earlier requests.

    A seed alone is not enough to repeat a run. The first time the engine
    meets a prompt it works it out; after that it answers from its cache,
    which is slightly different arithmetic, and that can resolve a close
    call the other way. So even at temperature 0 an occasional answer does
    not repeat word for word; with this set, it does.

    Costs a full re-read of the prompt, because the saving is exactly what
    it turns off. Set it on the requests that must repeat, not on all of
    them.

    A GPU model server decides prefix caching when it starts, so there it
    cannot be chosen per request: build the client with
    `Oragon(..., reproducible=True)` for that."""

    cache_key: typing.Optional[str] = None
    """Your own name for this question, so rewordings of it share an answer.

    The engine will not decide that two differently-worded questions are the
    same, because it cannot do that safely.
    Your application often can: it already has an intent label, a canonical
    form, or a template it filled in. Give the same `cache_key` to requests you
    consider the same question and the engine matches that exactly, the way it
    matches everything else.

    It stands in for the final question and nothing more: the model, the
    settings, the system prompt, every earlier turn and your key all still have
    to match, and a request that could not be cached anyway still is not. Needs
    the server to be running with a cache; without one it is ignored.

    **`cache_scope` is required alongside it.** A named question is reachable by
    a name you chose rather than by the words you sent, and that name is usually
    an intent label shared across everyone on your key, so who the answer
    belongs to has to be said. Set it to the user's id, or to `"tenant"` where
    the answer genuinely is the same for everybody."""

    cache_scope: typing.Optional[str] = None
    """Who a cached answer belongs to, beneath your API key.

    Two callers sharing a key and sending byte-identical requests already share
    an answer, and no content leaks by it: they sent the same bytes. What does
    leak is timing: an answer in half a millisecond says somebody else asked
    that exact question. Where the question itself is sensitive (a name, a
    record number), set this to the user's id and they get separate
    namespaces."""

    thinking: typing.Optional[bool] = None
    """Answer, then think again: a second opinion on the model's own reply.

    With the "choice" response_format the model answers as it always does,
    is then shown its answer and asked to check it, and may revise. The
    first answer is the floor: a check that reaches no clear verdict leaves
    it standing, so the mode cannot cost accuracy. It costs at least one
    more round: roughly twice the latency, or more.

    Not every model can use it. `qwen2.5-0.5b` and `qwen3-0.6b` are too
    small to review their own answer (they hand the first one back
    unchanged), so they refuse the flag rather than charge double for the
    same result. Use qwen2.5-1.5b or larger for decisions worth it.

    On a free-form reply (no response_format) it means the other thing a
    reasoning model can do: reason in its own <think> block first. The
    reasoning is stripped from `content` and kept in `reasoning`, and the
    token budget is raised to fit it unless you set `max_tokens` yourself."""

    frequency_penalty: typing.Optional[float] = None
    """Penalty scaled by how often a token has already appeared. 0 disables."""

    presence_penalty: typing.Optional[float] = None
    """Flat penalty on any token that has appeared at all. 0 disables."""

    repeat_penalty: typing.Optional[float] = None
    """Multiplicative repetition penalty, above 0. 1.0 disables."""

    penalty_window: typing.Optional[int] = None
    """How far back the penalties look, in tokens. -1 means the whole context.

    A value the engine cannot read (a negative `max_tokens` or `seed`, a
    wrong type) is refused at once with a `MalformedRequestError`; nothing
    is generated."""

    penalty_last_n: typing.Optional[int] = None
    """The earlier name of `penalty_window`; still accepted for one release."""

    @pydantic_v1.root_validator(pre=True, allow_reuse=True)
    def _penalty_window(cls, values: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
        if values.get("penalty_last_n") is not None:
            import warnings

            warnings.warn(
                "penalty_last_n is renamed penalty_window; the old name goes in a future release",
                DeprecationWarning, stacklevel=2,
            )
        elif values.get("penalty_window") is not None:
            values = {**values, "penalty_last_n": values["penalty_window"]}
        return values

    def json(self, **kwargs: typing.Any) -> str:
        kwargs_with_defaults: typing.Any = {"by_alias": True, "exclude_unset": True, **kwargs}
        return super().json(**kwargs_with_defaults)

    def dict(self, **kwargs: typing.Any) -> typing.Dict[str, typing.Any]:
        kwargs_with_defaults: typing.Any = {"by_alias": True, "exclude_unset": True, **kwargs}
        return super().dict(**kwargs_with_defaults)

    class Config:
        frozen = True
        smart_union = True
        # forbid, not allow: every accepted field is either forwarded to the
        # engine (_WIRE_SETTINGS) or handled by the SDK (thinking); a field
        # that is neither would be accepted and then do nothing.
        extra = pydantic_v1.Extra.forbid
        json_encoders = {dt.datetime: serialize_datetime}
