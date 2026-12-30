"""Question answering over documents: cited answers, or an honest refusal.

Configure once, ask many times:

    qa = DocumentQA(client, model=MODEL, retriever=retriever,
                    system="You are the HR assistant. Answer briefly.")
    result = qa.ask("How many vacation days do new hires get?")

    if result.refused:
        ...                      # the documents don't answer it; say so
    else:
        print(result.text)       # cites sources like [1]
        result.sources           # the exact spans that were on the table
        result.citations         # which of them the answer actually cited

Every collaborator is injected, none is assumed: the client (any engine,
sync or async-wrapped), the retriever (engine-side index, pure-Python BM25,
or a vector-database adapter: anything with `search(query, k)`), the
system prompt, and even the grounding instruction itself. The one thing
that is not configurable is the honesty contract: the model answers only
from retrieved sources or refuses, fabricated citation markers are flagged
and never repaired, and when retrieval comes back empty no generation runs
at all, because a model shown zero sources answers anyway.
"""

import re
import typing

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .._messages import warn
from ..local.errors import ContextOverflowError
from ..types.settings import Settings
from .store import Retriever, ScoredChunk
from .verify import verify_citations

log = _root_logger.getChild("rag")

# A citation: [1], and the ways models write several at once: [1, 2], [1-3],
# [source 1].
_CITATION_RE = re.compile(
    r"\[(?:sources?\s+)?(\d{1,2}(?:\s*[,;\u2013-]\s*(?:sources?\s+)?\d{1,2})*)\]",
    re.IGNORECASE,
)
_MARKERS_RE = re.compile(r"\[(?:sources?\s+)?[\d\s,;\u2013-]*(?:\]|$)", re.IGNORECASE)
_CITED_RANGE_RE = re.compile(r"(\d{1,2})\s*[\u2013-]\s*(\d{1,2})")

# The exact string the model is told to emit when the sources do not answer
# the question. Chosen to never occur in natural prose.
_NO_ANSWER = "NO_ANSWER"

# On local engines the grounding instruction is not assembled here at all:
# the SDK sends a structured intent ({"kind": "grounded", ...}) and the
# engine renders the wording from its built-in template, the same way
# choice and JSON directives work.
#
# This scaffold is the fallback for clients that have no engine to render
# for them: a remote API and third-party stand-ins. It is the bare contract
# any implementation of this feature would state (numbered sources only,
# cite like the exemplar, the refusal sentinel) and deliberately nothing
# more.
_PORTABLE_INSTRUCTION = (
    "Answer using ONLY the numbered sources below, citing the sources you "
    f"used like {{example}}. If the sources do not contain the answer, "
    f"reply with exactly {_NO_ANSWER}.\n\n{{sources}}"
)


# What the model is asked when its answer named no source. A person would ask
# the same thing: where does that come from?
_CITE_AGAIN = (
    "Answer the question again, and put the number of the source each "
    "statement comes from in square brackets after it, like [1]. If the "
    f"sources do not contain the answer, reply with exactly {_NO_ANSWER}."
)


class Answer(typing.NamedTuple):
    """What `DocumentQA.ask` returns, refusal included.

    `refused` is the honesty bit: True means there is no answer, because
    retrieval found nothing above the bar (`text is None`, no generation
    happened), the model looked at the sources and declined, or it answered
    without naming a source, even when asked again. `sources` are the spans
    that were on the table either way, so even a refusal is reviewable.

    `citations` are the `[n]` markers in the text that name a source that
    actually exists, as 1-based indices into `sources`, in order of first
    mention. Markers pointing at sources that were never provided are *not*
    in this list; they are logged as fabricated and left visible in the
    text, never silently repaired into looking legitimate. An answer that is
    not refused has at least one citation, unless you replaced the
    `instruction` with one that asks for none.
    """

    text: typing.Optional[str]
    sources: typing.List[ScoredChunk]
    refused: bool
    # A tuple default: NamedTuple defaults are shared class-wide, and a
    # shared mutable list is a bug waiting for its first .append().
    citations: typing.Sequence[int] = ()


#: The answer checker a document question names when the catalogue names
#: none (offline, or automatic downloads off).
_CHECKER_FALLBACK = "oragon-answer-checker"


def _answer_checker(engine: typing.Any) -> typing.Optional[str]:
    """The answer checker this engine checks document answers with: the
    catalogue's, fetched on first use. None for an engine that checks none,
    a remote engine (its checker is its operator's), or when it cannot be
    fetched (the answer is then not checked)."""
    if engine is None or getattr(engine, "_tcp", None) is not None:
        return None
    try:
        if "answer_check" not in engine.features():
            return None
        from ..local.download import default_model, installed_name, maybe_download_speech

        model = installed_name(default_model("checker", _CHECKER_FALLBACK))
        return model if maybe_download_speech(model) is not None else None
    except Exception as exc:  # a checker that cannot be had leaves answers unchecked
        log.debug("the answer checker is not available: %s", exc)
        return None


def _parse_citations(
    text: str, source_count: int
) -> typing.Tuple[typing.List[int], typing.List[int]]:
    """(valid, fabricated) citation numbers found in `text`, each deduped
    and in order of first mention."""
    valid: typing.List[int] = []
    fabricated: typing.List[int] = []
    for match in _CITATION_RE.finditer(text):
        for item in re.split(r"[,;]", match.group(1)):
            ranged = _CITED_RANGE_RE.search(item)
            if ranged:
                low, high = int(ranged.group(1)), int(ranged.group(2))
                # "[9-17]" can be opening hours: a range is a citation only
                # when every number in it is a source.
                if not 1 <= low <= high <= source_count:
                    continue
                numbers = range(low, high + 1)
            else:
                number = int(re.sub(r"\D", "", item))
                numbers = range(number, number + 1)
            for number in numbers:
                bucket = valid if 1 <= number <= source_count else fabricated
                if number not in bucket:
                    bucket.append(number)
    return valid, fabricated


def _says_something(text: str) -> bool:
    """Whether anything is left of `text` without its citation markers, the
    one a length limit cut short included."""
    return re.search(r"\w", _MARKERS_RE.sub("", text)) is not None


def _is_refusal(text: str) -> bool:
    """Whether the model declined, however it spelled the sentinel."""
    # Case-insensitive: models emit "No_ANSWER" and friends, and a refusal
    # that goes unrecognised over letter case becomes a nonsense "answer".
    # A reply that *ends* with the sentinel counts too: small models
    # write a sentence and then invoke the escape hatch ("...does not
    # answer this. [NO_ANSWER]"), and treating that as an answer would
    # hand the caller text containing an internal marker. The guard
    # against a reply merely *mentioning* the token stays: mid-text
    # occurrences are still an answer.
    upper = text.upper()
    tail = upper.rstrip(" \t\r\n.!]})\"'*")
    short = len(text) <= len(_NO_ANSWER) + 16
    # "No answer." (the sentinel spelled with a space) is only a
    # refusal when the reply is essentially nothing else; a real answer
    # can legitimately *end* in those words, so the space spelling never
    # gets the trailing-sentinel rule.
    spaced = tail.replace(" ", "_").replace("-", "_")
    return (
        tail.endswith(_NO_ANSWER)
        or (short and _NO_ANSWER in upper)
        or (short and spaced.endswith(_NO_ANSWER))
    )


def _render_sources(hits: typing.Sequence[ScoredChunk]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        where = (
            f"{chunk.source}:{chunk.start}-{chunk.end}"
            if chunk.source
            else f"{chunk.start}-{chunk.end}"
        )
        blocks.append(f"[{number}] ({where})\n{chunk.text}")
    return "\n\n".join(blocks)


#: How close, in meaning, the nearest passage must be before an answer is
#: generated at all. A cosine similarity: questions the documents answer
#: score above it, questions they do not answer score below. The floor sits
#: nearer the uncovered side, because a question wrongly refused is rephrased
#: in seconds while a wrong answer carrying a citation is believed.
#:
#: It applies only where the retriever can rank by meaning. Word-matching
#: scores say nothing comparable across questions, and the fused scores of a
#: hybrid ranking are built from positions rather than distances, so they
#: read the same for a question the documents answer and one they have never
#: heard of. That is why this is a separate probe rather than a threshold on
#: the hits already in hand.
_MEANING_FLOOR = 0.47


def _close_enough(retriever: typing.Any, question: str) -> bool:
    """Is anything retrievable actually about this question?

    True when the retriever cannot rank by meaning: there is then no distance
    to judge, and refusing on word overlap alone would turn every question
    phrased differently into "not covered". Also True when the retriever says
    it has no measured floor (`meaning_floor = None`): a cosine from an
    embedding model nobody measured cannot be read against this one's.
    """
    floor = getattr(retriever, "meaning_floor", _MEANING_FLOOR)
    if floor is None:
        return True
    try:
        hits = retriever.search(question, k=1, mode="semantic")
    except Exception:  # noqa: BLE001 - no embeddings, or a retriever without modes
        return True
    if not hits:
        return False
    score = getattr(hits[0], "score", None)
    if not isinstance(score, (int, float)):
        return True
    return float(score) >= float(floor)


class DocumentQA:
    """Ask questions of a document collection; get cited answers or refusals.

    Arguments, all set once and reusable across every `ask`:

    - `client`: an `Oragon` instance, any engine, or one built with
      `base_url=` for any server that speaks the OpenAI API.
    - `model`: passed through to `generate`; None uses the client's model.
    - `retriever`: anything with `search(query, k)`: `EngineRetriever`
      (index in the engine), `MemoryRetriever` (in this process, any
      server), `BM25Store` (pure Python), or a vector-database adapter.
    - `system`: your own system prompt, if you want one. It travels as the
      conversation's system turn; the grounding instruction is appended to
      it, so persona and honesty contract compose instead of competing.
    - `k`: how many chunks to retrieve per question.
    - `min_score`: your own retrieval floor, compared against the scores
      your retriever returns. Those are backend-specific, so setting it
      replaces the default check rather than adding to it. Left unset, a
      question that is not close in meaning to anything retrieved is refused
      before generation, which is what keeps a citation from appearing
      beside an answer the sources do not support.
    - `settings`: sampling settings; defaults to greedy (temperature 0),
      which is what a factual answer wants.
    - `instruction`: replace the grounding instruction entirely (advanced).
      Must contain `{sources}`, where the numbered spans are rendered. Keep
      the `NO_ANSWER` escape hatch if you replace it, or refusal stops
      working and `DocumentQA` cannot keep its contract for you.
    """

    def __init__(
        self,
        client: typing.Any,
        *,
        model: typing.Any = None,
        retriever: Retriever,
        system: typing.Optional[str] = None,
        k: int = 4,
        min_score: typing.Optional[float] = None,
        settings: typing.Optional[Settings] = None,
        instruction: typing.Optional[str] = None,
    ):
        if instruction is not None and "{sources}" not in instruction:
            raise ApiError(
                body="a custom instruction must contain '{sources}': that is "
                "where the retrieved spans are rendered"
            )
        self._client = client
        self._model = model
        self._retriever = retriever
        self._system = system
        self._k = k
        self._min_score = min_score
        self._settings = settings
        # None means the default contract; kept as None rather than resolved
        # here because *where* the default is rendered depends on the client:
        # a local engine renders it from its compiled-in template.
        self._instruction = instruction

    def ask(
        self,
        question: str,
        *,
        k: typing.Optional[int] = None,
        settings: typing.Optional[Settings] = None,
    ) -> Answer:
        """One question in, one `Answer` out: cited, or refused."""
        hits = list(self._retriever.search(question, k=k or self._k))
        if self._min_score is not None:
            hits = [hit for hit in hits if hit.score >= self._min_score]
        elif hits and not _close_enough(self._retriever, question):
            # Retrieval returns its best few passages however poor they are,
            # so "something came back" is not evidence that the documents
            # cover the question. For example, asked "who won the 2018 World
            # Cup?" of a staff handbook, retrieval returns the handbook, the
            # model answers France from memory, and the answer carries a
            # citation to a page that says nothing of the sort. A wrong
            # answer wearing a citation is worse than no answer, because the
            # citation is what makes it look checked.
            log.info(
                "qa: nothing close enough to %r; refusing without generating",
                question[:80],
            )
            return Answer(text=None, sources=[], refused=True)
        if not hits:
            # Nothing to ground on: refusing without generating is the point.
            log.info(
                "qa: retrieval empty for %r; refusing without generating",
                question[:80],
            )
            return Answer(text=None, sources=[], refused=True)

        messages: typing.List[typing.Dict[str, typing.Any]] = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        messages.append({"role": "user", "content": question})

        # The citation exemplar matches the real source count: a literal
        # "like [1] or [2]" teaches the model to write [2] against a single
        # source.
        example = "[1]" if len(hits) == 1 else "[1] or [2]"
        if self._instruction is None and getattr(self._client, "_local_engine", None):
            # A local engine renders the grounding instruction itself, from
            # its built-in template; the SDK sends only the intent and
            # the data. The engine folds the rendered text into the system
            # turn after any system prompt of yours: persona first, honesty
            # contract second.
            directive = {
                "kind": "grounded",
                "sources": _render_sources(hits),
                "example": example,
            }
            checker = _answer_checker(self._client._local_engine)
            if checker is not None:
                directive["checker"] = checker
            grounding = {"directive": directive}
        else:
            # No engine to render for us (hosted, or a third-party client),
            # or the caller supplied their own wording. As `context` rather
            # than inline, so it lands in the same system-turn position.
            instruction = self._instruction or _PORTABLE_INSTRUCTION
            grounding = {
                "context": instruction.format(
                    sources=_render_sources(hits), example=example
                )
            }
        def generate(messages: typing.List[typing.Dict[str, typing.Any]]) -> typing.Any:
            return self._client.chat.generate(
                model=self._model,
                messages=messages,
                settings=settings or self._settings or Settings(temperature=0.0),
                **grounding,
            )

        def reply(messages: typing.List[typing.Dict[str, typing.Any]]) -> str:
            if "directive" in grounding and "checker" in grounding["directive"]:
                # Checking answers can need a short check-in with Oragon first;
                # the engine asks for one before it generates.
                from ..local.audio import _checking_in

                response = _checking_in(
                    self._client._local_engine, lambda: generate(messages)
                )
            else:
                response = generate(messages)
            return (response.choices[0].message.content or "").strip()

        text = reply(messages)
        if _is_refusal(text):
            # The model looked and declined. The sources still come back:
            # "we checked these and they do not answer it" is reviewable too.
            return Answer(text=None, sources=hits, refused=True)

        citations = self._cited(text, len(hits))
        if self._instruction is None and not (citations and _says_something(text)):
            # The contract is a cited answer or a refusal, and a small model
            # sometimes forgets the marker. Ask it once where the answer comes
            # from; an answer still tied to no source is not handed over as if
            # it were. A caller's own instruction may ask for no citations, so
            # what it produces is returned as it is.
            log.info("qa: no cited answer to %r; asking again", question[:80])
            text, citations = self._ask_again(reply, messages, text, hits)
            if not citations:
                log.info("qa: still no cited answer to %r; refusing", question[:80])
                return Answer(text=None, sources=hits, refused=True)
        return Answer(text=text, sources=hits, refused=False, citations=citations)

    def _ask_again(
        self,
        reply: typing.Callable[[typing.List[typing.Dict[str, typing.Any]]], str],
        messages: typing.List[typing.Dict[str, typing.Any]],
        first: str,
        hits: typing.Sequence[ScoredChunk],
    ) -> typing.Tuple[str, typing.List[int]]:
        """The answer with the sources the model names when asked for them;
        no citations when it names none."""
        answered = _says_something(first)
        if answered:
            asked = [
                *messages,
                {"role": "assistant", "content": first},
                {"role": "user", "content": _CITE_AGAIN},
            ]
        else:
            # Nothing to show back, and some chat formats refuse two user
            # turns in a row: ask within the question itself.
            *before, question = messages
            asked = [
                *before,
                {**question, "content": f"{question['content']}\n\n{_CITE_AGAIN}"},
            ]
        try:
            second = reply(asked)
        except ContextOverflowError:  # the first question only just fitted
            return first, []
        if _is_refusal(second):
            return first, []
        citations = self._cited(second, len(hits))
        if not citations or _says_something(second):
            return second, citations
        if not answered:
            return first, []
        # Only markers came back: the sources of the answer already given.
        # Small models list every source there is, so keep the ones that hold
        # what the answer says, when any does.
        held = [n for n in citations if verify_citations(f"{first} [{n}]", hits).supported]
        citations = held or citations
        return " ".join([first, *(f"[{n}]" for n in citations)]), citations

    @staticmethod
    def _cited(text: str, source_count: int) -> typing.List[int]:
        """The sources `text` cites; markers that name none are logged."""
        citations, fabricated = _parse_citations(text, source_count)
        if fabricated:
            warn(log, "citation_not_in_sources",
                "answer cites %s but only %d source(s) were provided; "
                "fabricated citation marker(s), excluded from Answer.citations",
                ", ".join(f"[{n}]" for n in fabricated),
                source_count,
            )
        return citations


__all__ = ["Answer", "DocumentQA"]
