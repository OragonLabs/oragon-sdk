"""Semantic and hybrid retrieval held in this process.

`VectorStore` ranks by meaning, `HybridStore` runs meaning and words together
and fuses the two rankings. Both take an `Embedder` (normally
`EngineEmbedder`, so the vectors come from the engine already running), and
both satisfy the same `Retriever` protocol as `BM25Store`, so `DocumentQA`
cannot tell them apart.

    from oragon.rag import EngineEmbedder, HybridStore, ingest

    store = HybridStore(EngineEmbedder())
    ingest(["handbook.md", "policy.pdf"], store)
    store.search("how much time off do I get")

Which to use:

- `HybridStore` unless you know otherwise. Words and meaning fail in
  opposite directions (BM25 alone misses the passage that answers the
  question in different words; vectors alone miss the error code, part
  number or clause the question quotes exactly), and fusing their rankings
  is better than either at both.
- `VectorStore` when queries are conversational and never quote the
  documents.
- `BM25Store` when there is no embedding model, or the corpus is all exact
  terms.
- `EngineRetriever` for the same thing held inside the engine instead of
  here: one copy of the index shared by every process on the machine, ranked
  in native code. These are the portable version: they work against any
  engine and can be saved and loaded as files.
"""

import json
import math
import typing
from pathlib import Path

from .chunking import Chunk, CorruptIndexError, chunks_from_payload
from .embedding import Embedder
from .store import BM25Store, _read_index, ScoredChunk

# Rank-fusion constant, matching the engine's so a hybrid
# search returns the same order wherever it runs. The classic RRF value:
# large enough that the top few positions are not winner-take-all, small
# enough that rank 50 contributes almost nothing.
_RRF_K = 60.0

# How deep each ranker looks before fusion, as a multiple of k. Fusion can
# only promote what one of them surfaced, and the chunk that BM25 puts 12th
# and the vectors put 2nd is exactly what hybrid exists to find.
_FUSION_DEPTH = 5


def _dot(a: typing.Sequence[float], b: typing.Sequence[float]) -> float:
    """Cosine similarity of two unit-length vectors. Mismatched widths score
    0: two models' vectors are not comparable, and pretending otherwise
    ranks noise."""
    if len(a) != len(b):
        return 0.0
    return math.fsum(x * y for x, y in zip(a, b))


class VectorStore:
    """Semantic retrieval over chunks embedded by `embedder`.

    Exhaustive rather than approximate: every chunk is scored on every
    search. An index that fits in one process's memory is scored in a pass
    over a list of floats, and an approximate structure would trade exact
    answers for a speedup that does not show at that size.
    """

    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._chunks: typing.List[Chunk] = []
        self._vectors: typing.List[typing.List[float]] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            return
        vectors = self._embedder.embed([chunk.text for chunk in chunks])
        # A short answer would silently file chunks under the wrong vectors,
        # which is unfindable later; refuse instead.
        if len(vectors) != len(chunks):
            raise ValueError(
                f"embedded {len(vectors)} vectors for {len(chunks)} chunks"
            )
        self._chunks.extend(chunks)
        self._vectors.extend(vectors)

    def search(self, query: str, k: int = 4) -> typing.List[ScoredChunk]:
        return [
            ScoredChunk(chunk=self._chunks[index], score=score)
            for index, score in self.rank(query, k)
        ]

    def rank(self, query: str, k: int = 4) -> typing.List[typing.Tuple[int, float]]:
        """The best matches as `(chunk index, similarity)`, highest first.

        What `HybridStore` fuses on: positions, not text.
        """
        if not self._chunks or k <= 0:
            return []
        query_vector = self._embedder.embed([query])
        if not query_vector:
            return []
        target = query_vector[0]
        scored = [
            (index, _dot(target, vector))
            for index, vector in enumerate(self._vectors)
        ]
        # A negative cosine is actively dissimilar; keeping it would let a
        # chunk about something else place purely because nothing better was
        # indexed.
        scored = [pair for pair in scored if pair[1] > 0.0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    def save(self, path: typing.Union[str, Path]) -> None:
        """Persist chunks and vectors together: recomputing the vectors is
        the expensive half, and the two are only valid as a pair."""
        payload = {
            "chunks": [chunk._asdict() for chunk in self._chunks],
            "vectors": self._vectors,
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(
        cls, path: typing.Union[str, Path], embedder: Embedder
    ) -> "VectorStore":
        """Reload a saved index. `embedder` must be the same model that wrote
        it. Vectors from two models are not comparable, and mixing them
        degrades search silently rather than failing."""
        store = cls(embedder)
        payload = _read_index(path)
        if not isinstance(payload, dict):
            raise CorruptIndexError(
                f"{path}: saved index is not an object (found "
                f"{type(payload).__name__}). Rebuild it from the source documents."
            )
        store._chunks = chunks_from_payload(payload.get("chunks"), path)
        try:
            store._vectors = [
                [float(value) for value in vector] for vector in payload.get("vectors") or []
            ]
        except (TypeError, ValueError):
            raise CorruptIndexError(
                f"{path}: the stored vectors are not numbers. Rebuild the index "
                "from the source documents."
            ) from None
        # A vector per chunk, or search indexes past the end of the list and
        # fails somewhere with no connection back to this file.
        if len(store._vectors) != len(store._chunks):
            raise CorruptIndexError(
                f"{path}: has {len(store._chunks)} chunks but "
                f"{len(store._vectors)} vectors. The file is incomplete; "
                "rebuild it from the source documents."
            )
        return store


class HybridStore:
    """Words and meaning, fused into one ranking.

    Holds a `BM25Store` and a `VectorStore` over the same chunks and combines
    their rankings by reciprocal rank fusion: each list contributes
    `1 / (60 + rank)` to the chunks it ranked, and the sums decide the order.

    Positions are fused rather than scores because the two have no common
    unit: a BM25 score of 8.3 and a cosine of 0.71 cannot be averaged, and
    every scheme that normalises them makes the result depend on the rest of
    the batch. Rank fusion needs no tuning and is what production hybrid
    search settled on.

    `mode` picks what runs: `"hybrid"` (the default), `"lexical"` or
    `"semantic"`. `search(query, k, mode=...)` overrides it for one call, so
    a single index can answer both an exact-term lookup and a conversational
    question.
    """

    def __init__(self, embedder: Embedder, *, mode: str = "hybrid"):
        self.mode = _check_mode(mode)
        self.lexical = BM25Store()
        self.semantic = VectorStore(embedder)

    def __len__(self) -> int:
        return len(self.lexical)

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        chunks = list(chunks)
        # The vectors first: if embedding fails, nothing has been indexed and
        # the caller can retry the same call. The reverse order would leave a
        # lexical-only tail that no semantic search could ever reach.
        self.semantic.add(chunks)
        self.lexical.add(chunks)

    def search(
        self, query: str, k: int = 4, *, mode: typing.Optional[str] = None
    ) -> typing.List[ScoredChunk]:
        mode = _check_mode(mode) if mode is not None else self.mode
        if mode == "lexical":
            return self.lexical.search(query, k)
        if mode == "semantic":
            return self.semantic.search(query, k)

        depth = max(k * _FUSION_DEPTH, k)
        lexical = self.lexical.rank(query, depth)
        semantic = self.semantic.rank(query, depth)
        return [
            ScoredChunk(chunk=self.lexical.chunk(index), score=score)
            for index, score in fuse_by_rank(lexical, semantic)[:k]
        ]


def fuse_by_rank(
    lexical: typing.Sequence[typing.Tuple[int, float]],
    semantic: typing.Sequence[typing.Tuple[int, float]],
) -> typing.List[typing.Tuple[int, float]]:
    """Reciprocal rank fusion of two `(index, score)` rankings.

    Returns `(index, fused score)`, best first. Ties break on index, so the
    same two rankings always fuse to the same order.
    """
    fused: typing.Dict[int, float] = {}
    for ranking in (lexical, semantic):
        for position, (index, _) in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (_RRF_K + position + 1)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


_MODES = ("hybrid", "lexical", "semantic")


def _check_mode(mode: str) -> str:
    """Reject a mode nobody implements rather than quietly picking one: a
    typo that downgrades a search to word matching is a quality bug that
    never announces itself."""
    if mode not in _MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(_MODES)}")
    return mode


__all__ = ["HybridStore", "VectorStore", "fuse_by_rank"]
