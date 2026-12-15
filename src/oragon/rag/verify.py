"""Check an answer's citations and quotes against the sources, with no model.

    from oragon.rag import verify_citations

    check = verify_citations(
        'New hires get "25 days of paid leave" [1]. Parking is free [3].',
        ["Every employee gets 25 days of paid leave a year.", "Parking costs $5."],
    )
    check.ok           # False
    check.supported    # [1]: the quote is in source 1
    check.made_up      # [3]: there is no source 3

Works on any model's output, from any server: it reads only the answer and
the source texts you pass.
"""

import collections.abc
import difflib
import re
import typing
import unicodedata

# A citation marker: [1], [1, 2], [1-3], [doc2]. Not a markdown link [x](url).
_MARKER_RE = re.compile(r"\[([^\[\]\n]{1,60})\](?!\()")
_NUMBER_ITEM = re.compile(r"^\d{1,3}$")
_RANGE_ITEM = re.compile("^(\\d{1,3})\\s*[-\u2013]\\s*(\\d{1,3})$")
# A quotation, in straight or typographic double quotes, or guillemets. A
# line break may fall inside one; a blank line may not.
_QUOTE_RE = re.compile(
    '"((?:[^"\\n]|\\n(?!\\n)){2,}?)"'
    "|\u201c((?:[^\u201c\u201d\\n]|\\n(?!\\n)){2,}?)\u201d"
    "|\u00ab((?:[^\u00ab\u00bb\\n]|\\n(?!\\n)){2,}?)\u00bb"
)
# Where one sentence ends and the next begins.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"\w+")
_NUMBER_RE = re.compile(r"^\d[\d.,]*$")

_FOLD = {
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'", "`": "'",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2015": "-", "\u2212": "-", "\u00a0": " ",
}

# Words that say little about whether a source supports a claim.
_STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been "
    "being it its this that these those there their they them he she his her we our you "
    "your i me my not no do does did have has had will would can could should may might "
    "must shall so than then too very also just about into over under up down out get gets "
    "got which who whom what when where why how all any each some such only own same per "
    "according source sources states stated says said".split()
)

SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
MADE_UP = "made_up"


class CitationResult(typing.NamedTuple):
    """One citation or quote in the answer, and what the sources say about it.

    - `citation`: the marker as written (`"[2]"`), or the quote itself for a
      quote with no marker.
    - `kind`: `"citation"` for a marker, `"quote"` for quoted text.
    - `source`: the source it was checked against and found in: its 1-based
      number, or its key when the sources were a mapping. For a marker this
      is the source it names, found or not.
    - `claim`: the text that was checked: the quote, or the sentence the
      marker is attached to.
    - `status`: `"supported"`, `"unsupported"` or `"made_up"` (a marker that
      names a source that was not given).
    - `match`: how it was supported: `"exact"` (the same words, ignoring
      spacing, quote style and letter case), `"fuzzy"` (nearly the same
      words) or `"overlap"` (a reworded sentence whose key words and every
      number are in the source). None when unsupported.
    - `score`: how close the best match was, from 0 to 1.
    - `span`: `(start, end)` character offsets of the supporting text in the
      source. For a `Chunk` source these are offsets in the document the
      chunk came from, like the chunk's own `start` and `end`.
    - `at`: `(start, end)` offsets of the marker or quote in the answer.
    """

    citation: str
    kind: str
    source: typing.Optional[typing.Union[int, str]]
    claim: str
    status: str
    match: typing.Optional[str]
    score: float
    span: typing.Optional[typing.Tuple[int, int]]
    at: typing.Tuple[int, int]


class CitationCheck(typing.NamedTuple):
    """What `verify_citations` found.

    `ok` is True when nothing is unsupported or made up. An answer with no
    citations and no quotes is `ok` with nothing checked: look at `results`
    when an answer must cite something.
    """

    ok: bool
    supported: typing.List[CitationResult]
    unsupported: typing.List[CitationResult]
    made_up: typing.List[CitationResult]
    results: typing.List[CitationResult]


class _Source(typing.NamedTuple):
    key: typing.Union[int, str]
    text: str
    offset: int


class _Norm:
    """A text folded for comparison, with a way back to the original offsets."""

    __slots__ = ("text", "where", "words")

    def __init__(self, raw: str):
        chars: typing.List[str] = []
        where: typing.List[int] = []
        space_at = -1
        for index, ch in enumerate(raw):
            for piece in unicodedata.normalize("NFKC", ch):
                piece = _FOLD.get(piece, piece)
                if piece.isspace():
                    if chars and space_at < 0:
                        space_at = index
                    continue
                if space_at >= 0:
                    chars.append(" ")
                    where.append(space_at)
                    space_at = -1
                for folded in piece.casefold():
                    chars.append(folded)
                    where.append(index)
        self.text = "".join(chars)
        self.where = where
        self.words = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(self.text)]

    def original(self, start: int, end: int) -> typing.Tuple[int, int]:
        """Offsets in the original text for `text[start:end]`."""
        if not self.where or end <= start:
            return (0, 0)
        return (self.where[start], self.where[end - 1] + 1)


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _numbers(words: typing.Iterable[str]) -> typing.Set[str]:
    return {w.replace(",", "") for w in words if _NUMBER_RE.match(w)}


def _content(words: typing.Iterable[str]) -> typing.List[str]:
    return [_stem(w) for w in words if w not in _STOPWORDS and (len(w) > 1 or w.isdigit())]


def _edge_trim(text: str) -> str:
    return text.strip(" \t\r\n\"'.,;:!?()[]-")


class _Match(typing.NamedTuple):
    match: str
    score: float
    span: typing.Tuple[int, int]


def _find(claim: str, source: _Source, norm: _Norm, threshold: float,
          claim_threshold: typing.Optional[float]) -> typing.Optional[_Match]:
    """The best support for `claim` in one source, or None."""
    wanted = _Norm(_edge_trim(claim))
    if not wanted.text:
        return None
    offset = source.offset
    at = norm.text.find(wanted.text)
    if at >= 0:
        start, end = norm.original(at, at + len(wanted.text))
        return _Match("exact", 1.0, (start + offset, end + offset))

    claim_words = [w for w, _, _ in wanted.words]
    source_words = [w for w, _, _ in norm.words]
    if not claim_words or not source_words:
        return None
    claim_numbers = _numbers(claim_words)

    # Nearly the same words: the best window of the claim's length.
    size = len(claim_words)
    anchors = set(claim_words[:3]) | set(claim_words[-3:])
    starts: typing.Set[int] = set()
    for index, word in enumerate(source_words):
        if word in anchors:
            for position, candidate in enumerate(claim_words):
                if candidate == word and (position < 3 or position >= size - 3):
                    starts.add(max(0, index - position))
    best: typing.Optional[typing.Tuple[float, int]] = None
    matcher = difflib.SequenceMatcher(autojunk=False)
    # Words pick the candidate windows; letters score them, so a typo costs
    # one letter rather than a whole word.
    matcher.set_seq2(" ".join(claim_words))
    for start in sorted(starts):
        window = source_words[start:start + size]
        matcher.set_seq1(" ".join(window))
        if matcher.real_quick_ratio() < threshold or matcher.quick_ratio() < threshold:
            continue
        ratio = matcher.ratio()
        if ratio >= threshold and (best is None or ratio > best[0]):
            # Numbers are where a near-copy goes wrong: 25 days is not 20.
            if claim_numbers <= _numbers(window):
                best = (ratio, start)
    if best is not None:
        ratio, start = best
        last = min(start + size, len(norm.words)) - 1
        begin, end = norm.original(norm.words[start][1], norm.words[last][2])
        return _Match("fuzzy", round(ratio, 3), (begin + offset, end + offset))

    if claim_threshold is None:
        return None
    # Reworded: the claim's key words are in the source, and every number.
    key = _content(claim_words)
    if not key or not claim_numbers <= _numbers(source_words):
        return None
    present = {_stem(w) for w in source_words}
    coverage = sum(1 for w in key if w in present) / len(key)
    if coverage < claim_threshold:
        return None
    return _Match("overlap", round(coverage, 3), _best_sentence(key, source, norm))


def _best_sentence(key: typing.List[str], source: _Source, norm: _Norm) -> typing.Tuple[int, int]:
    """The source sentence holding most of the claim's key words."""
    wanted = set(key)
    best, best_span = -1, (0, len(source.text))
    start = 0
    bounds = [m.start() for m in _SENTENCE_BREAK.finditer(norm.text)] + [len(norm.text)]
    for stop in bounds:
        piece = norm.text[start:stop]
        words = {_stem(w) for w in _WORD_RE.findall(piece)}
        hits = len(wanted & words)
        if hits > best and piece.strip():
            best = hits
            lead = len(piece) - len(piece.lstrip())
            best_span = norm.original(start + lead, stop)
        start = stop
    return (best_span[0] + source.offset, best_span[1] + source.offset)


def _as_sources(sources: typing.Any) -> typing.List[_Source]:
    if sources is None:
        return []
    if isinstance(sources, str):
        sources = [sources]
    if isinstance(sources, collections.abc.Mapping):
        pairs: typing.Iterable[typing.Tuple[typing.Any, typing.Any]] = sources.items()
    else:
        pairs = ((number, item) for number, item in enumerate(sources, start=1))
    out = []
    for key, item in pairs:
        inner = getattr(item, "chunk", None)  # a ScoredChunk
        if inner is not None and hasattr(inner, "text"):
            item = inner
        offset = 0
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            text = item["text"]
        elif isinstance(getattr(item, "text", None), str):
            text = item.text
            start = getattr(item, "start", None)
            offset = start if isinstance(start, int) else 0
        else:
            raise TypeError(
                f"source {key!r} is a {type(item).__name__}; pass text, a Chunk, "
                "a ScoredChunk or a dict with 'text'"
            )
        out.append(_Source(key if not isinstance(key, bool) else str(key), text, offset))
    return out


def _marker_items(
    content: str, keys: typing.Dict[str, typing.Union[int, str]], shapes: typing.Set[str]
) -> typing.Optional[typing.List[typing.Tuple[str, typing.Optional[typing.Union[int, str]]]]]:
    """(item as written, the source it names or None) for a citation marker,
    or None when the brackets hold something that is not a citation."""
    items: typing.List[typing.Tuple[str, typing.Optional[typing.Union[int, str]]]] = []
    for raw in re.split(r"[,;]", content):
        item = raw.strip()
        if not item:
            return None
        ranged = _RANGE_ITEM.match(item)
        if ranged:
            low, high = int(ranged.group(1)), int(ranged.group(2))
            if high < low or high - low > 50:
                return None
            items.extend((str(number), keys.get(str(number))) for number in range(low, high + 1))
            continue
        if item in keys:
            items.append((item, keys[item]))
        elif _NUMBER_ITEM.match(item) or (
            re.search(r"\d$", item) and re.sub(r"\d+$", "", item) in shapes
        ):
            items.append((item, None))
        else:
            return None
    return items


def verify_citations(
    answer: typing.Any,
    sources: typing.Any = None,
    *,
    threshold: float = 0.85,
    claim_threshold: typing.Optional[float] = 0.5,
) -> CitationCheck:
    """Check every citation and quote in `answer` against `sources`.

    `answer` is the model's text, or an `Answer` from `DocumentQA` (its own
    sources are then used when `sources` is left out). `sources` is a list
    of texts, `Chunk`s or `ScoredChunk`s, cited as `[1]`, `[2]`, ... in
    order, or a mapping of key to text, cited as `[key]`.

    For each marker, the sentence it is attached to (or the quotes in that
    sentence) must be found in the source it names. For each quote without a
    marker, it must be found in some source. Found means:

    - exactly, ignoring spacing, quote style and letter case;
    - or nearly, with at least `threshold` (0 to 1) of the words the same
      and every number the same;
    - or, for a sentence that is not a quote, reworded: at least
      `claim_threshold` of its key words and every number appear in the
      source. Set `claim_threshold=None` to accept only exact and near
      copies.

    A marker naming a source that was not given is `made_up`. Nothing calls
    a model, so the check is quick and works on any model's output.
    """
    if sources is None and hasattr(answer, "sources") and hasattr(answer, "refused"):
        sources = list(answer.sources or ())
    text = answer.text if hasattr(answer, "refused") else answer
    text = text or ""
    if not isinstance(text, str):
        raise TypeError("answer must be text, or an Answer from DocumentQA")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be above 0 and at most 1")

    found = _as_sources(sources)
    by_key = {str(source.key): source for source in found}
    shapes = {re.sub(r"\d+$", "", key) for key in by_key if re.search(r"\D", key)}
    norms: typing.Dict[str, _Norm] = {}

    def norm_of(source: _Source) -> _Norm:
        key = str(source.key)
        if key not in norms:
            norms[key] = _Norm(source.text)
        return norms[key]

    def check(claim: str, source: _Source, quote: bool) -> typing.Optional[_Match]:
        return _find(claim, source, norm_of(source), threshold, None if quote else claim_threshold)

    quoted = [(m.start(), m.end()) for m in _QUOTE_RE.finditer(text)]
    # Sentences, as (start, end) in the answer. A break inside a quote is
    # part of the quote, not the end of a sentence.
    bounds: typing.List[typing.Tuple[int, int]] = []
    start = 0
    for brk in _SENTENCE_BREAK.finditer(text):
        if any(q_start < brk.start() < q_end for q_start, q_end in quoted):
            continue
        bounds.append((start, brk.start()))
        start = brk.end()
    bounds.append((start, len(text)))

    keys = {key: source.key for key, source in by_key.items()}
    markers: typing.List[typing.Tuple[int, int, int, typing.List[typing.Tuple[str, typing.Any]]]] = []
    for match in _MARKER_RE.finditer(text):
        items = _marker_items(match.group(1), keys, shapes)
        if items is None:
            continue
        sentence = next((i for i, (s, e) in enumerate(bounds) if s <= match.start() < max(e, s + 1)), len(bounds) - 1)
        # "...25 days. [1]": a marker opening a sentence belongs to the one before.
        lead = text[bounds[sentence][0]:match.start()]
        if sentence > 0 and not _MARKER_RE.sub("", lead).strip():
            sentence -= 1
        markers.append((match.start(), match.end(), sentence, items))

    quotes: typing.List[typing.Tuple[int, int, int, str]] = []
    for match in _QUOTE_RE.finditer(text):
        body = next(group for group in match.groups() if group is not None)
        if len(_WORD_RE.findall(body)) < 2:
            continue  # a single quoted word is emphasis, not a quotation
        sentence = next((i for i, (s, e) in enumerate(bounds) if s <= match.start() < max(e, s + 1)), len(bounds) - 1)
        quotes.append((match.start(), match.end(), sentence, body))

    results: typing.List[CitationResult] = []
    for index, (s_start, s_end) in enumerate(bounds):
        here = [m for m in markers if m[2] == index]
        said = [q for q in quotes if q[2] == index]
        if not here and not said:
            continue
        claim = " ".join(_MARKER_RE.sub("", text[s_start:s_end]).split())
        cited: typing.List[_Source] = []
        for _, _, _, items in here:
            for _, key in items:
                if key is not None and by_key[str(key)] not in cited:
                    cited.append(by_key[str(key)])

        for q_start, q_end, _, body in said:
            pool = cited or found
            best: typing.Optional[typing.Tuple[_Source, _Match]] = None
            for source in pool:
                hit = check(body, source, True)
                if hit is not None and (best is None or hit.score > best[1].score):
                    best = (source, hit)
            if here and best is not None:
                continue  # reported through the marker that cites it
            results.append(CitationResult(
                citation=f'"{body}"', kind="quote",
                source=best[0].key if best else None, claim=body,
                status=SUPPORTED if best else UNSUPPORTED,
                match=best[1].match if best else None,
                score=best[1].score if best else 0.0,
                span=best[1].span if best else None, at=(q_start, q_end),
            ))

        for m_start, m_end, _, items in here:
            for written, key in items:
                marker = text[m_start:m_end] if len(items) == 1 else f"[{written}]"
                if key is None:
                    results.append(CitationResult(
                        citation=marker, kind="citation", source=None, claim=claim,
                        status=MADE_UP, match=None, score=0.0, span=None, at=(m_start, m_end),
                    ))
                    continue
                source = by_key[str(key)]
                if said:
                    bodies = [body for _, _, _, body in said]
                    hits = [h for h in (check(body, source, True) for body in bodies) if h is not None]
                    hit = max(hits, key=lambda h: h.score) if hits else None
                    checked = " ... ".join(bodies)
                else:
                    hit = check(claim, source, False)
                    checked = claim
                results.append(CitationResult(
                    citation=marker, kind="citation", source=source.key, claim=checked,
                    status=SUPPORTED if hit else UNSUPPORTED,
                    match=hit.match if hit else None, score=hit.score if hit else 0.0,
                    span=hit.span if hit else None, at=(m_start, m_end),
                ))

    results.sort(key=lambda r: r.at)
    supported = [r for r in results if r.status == SUPPORTED]
    unsupported = [r for r in results if r.status == UNSUPPORTED]
    made_up = [r for r in results if r.status == MADE_UP]
    return CitationCheck(
        ok=not unsupported and not made_up,
        supported=supported, unsupported=unsupported, made_up=made_up, results=results,
    )


__all__ = ["CitationCheck", "CitationResult", "verify_citations"]
