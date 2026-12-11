"""Retrieval: one small protocol, one built-in store that needs nothing.

`Retriever` is the seam `DocumentQA` is written against. The
built-in `BM25Store` implements it in pure Python (lexical BM25, fully
offline, zero dependencies) and is the floor: it makes document chat work
with nothing installed but this SDK, and it is the right ranker for queries
that quote the documents exactly.

For meaning rather than words, `VectorStore` and `HybridStore` (in
`oragon.rag.vector`) embed the same chunks through the engine's own model,
and `EngineRetriever` does both inside the engine. Vector databases plug
into the same protocol through the adapters module.
"""

import json
import math
import re
import typing
from pathlib import Path

from .chunking import Chunk, CorruptIndexError, chunks_from_payload

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Standard BM25 constants; not exposed because tuning them is never the fix
# anyone actually needs.
_K1 = 1.5
_B = 0.75


class ScoredChunk(typing.NamedTuple):
    chunk: Chunk
    score: float


class Retriever(typing.Protocol):
    """What `DocumentQA` needs from any retrieval backend.

    `search` returns the best-matching chunks, highest score first. Scores
    only need to be comparable within one backend: they are used for
    ordering and optional thresholds, never across backends.
    """

    def search(self, query: str, k: int = 4) -> typing.List[ScoredChunk]:
        ...


def _tokens(text: str) -> typing.List[str]:
    return _TOKEN_RE.findall(text.lower())


def _read_index(path: typing.Union[str, "Path"]) -> typing.Any:
    """The JSON behind a saved index, or a refusal that names the file."""
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise CorruptIndexError(f"{path}: cannot be read ({exc.strerror}).") from None
    try:
        return json.loads(text)
    except ValueError:
        raise CorruptIndexError(
            f"{path}: is not valid JSON. It was most likely truncated by an "
            "interrupted write. Rebuild the index from the source documents."
        ) from None


class BM25Store:
    """In-memory lexical retriever: offline, dependency-free, and the ranker
    to reach for when queries quote the documents: an error code, a part
    number, a clause. Pair it with meaning by using `HybridStore` instead.

    `save`/`load` persist the chunks as JSON; the index is rebuilt on load,
    because chunks are the data and the index is arithmetic.
    """

    def __init__(self) -> None:
        self._chunks: typing.List[Chunk] = []
        # Term counts, not token lists: a counts dict is a fraction of the
        # memory of the tokens it summarises, and it is all BM25 ever reads.
        # The chunks themselves are the only full text held.
        self._doc_counts: typing.List[typing.Dict[str, int]] = []
        self._doc_lengths: typing.List[int] = []
        self._df: typing.Dict[str, int] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        for chunk in chunks:
            counts: typing.Dict[str, int] = {}
            length = 0
            for token in _tokens(chunk.text):
                counts[token] = counts.get(token, 0) + 1
                length += 1
            self._chunks.append(chunk)
            self._doc_counts.append(counts)
            self._doc_lengths.append(length)
            self._total_len += length
            for term in counts:
                self._df[term] = self._df.get(term, 0) + 1

    def chunk(self, index: int) -> Chunk:
        """The chunk behind an index returned by `rank`."""
        return self._chunks[index]

    def search(self, query: str, k: int = 4) -> typing.List[ScoredChunk]:
        return [
            ScoredChunk(chunk=self._chunks[index], score=score)
            for index, score in self.rank(query, k)
        ]

    def rank(self, query: str, k: int = 4) -> typing.List[typing.Tuple[int, float]]:
        """The best matches as `(chunk index, score)`, highest first.

        What `HybridStore` fuses on: fusion ranks positions, and needs to
        know which chunk placed where without copying the ones it is about
        to discard.
        """
        if not self._chunks or k <= 0:
            return []
        query_terms = _tokens(query)
        if not query_terms:
            return []
        n = len(self._chunks)
        average_length = self._total_len / n if n else 0.0

        scored: typing.List[typing.Tuple[int, float]] = []
        for index in range(n):
            length = self._doc_lengths[index]
            if not length:
                continue
            counts = self._doc_counts[index]
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term)
                if not frequency:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                score += idf * (
                    frequency
                    * (_K1 + 1)
                    / (frequency + _K1 * (1 - _B + _B * length / average_length))
                )
            if score > 0.0:
                scored.append((index, score))
        # Descending score; ties broken by insertion order, so the same query
        # always comes back in the same order.
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    def save(self, path: typing.Union[str, Path]) -> None:
        payload = [chunk._asdict() for chunk in self._chunks]
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: typing.Union[str, Path]) -> "BM25Store":
        """Reload a saved index, or refuse with a reason naming the file.

        Raises `CorruptIndexError` (a `ValueError`) if the file is missing,
        unreadable, not JSON, or not the shape `save` writes.
        """
        store = cls()
        store.add(chunks_from_payload(_read_index(path), path))
        return store


__all__ = ["BM25Store", "Retriever", "ScoredChunk"]
