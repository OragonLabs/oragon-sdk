"""Engine-side retrieval: the index lives in the engine process, not here.

Same `Retriever` protocol as `BM25Store`, but tokenizing, embedding, indexing
and ranking happen in native code inside the resident engine; Python only
serialises chunks out and hits back. That is the project's division of
labour: native code wherever speed and memory matter, Python as the
orchestration layer. The rankers are deliberately identical on both sides
(same tokenizer, same BM25 constants, same rank fusion), so swapping one for
the other never changes what a query matches.

Three ways to rank, chosen with `mode`:

- `"auto"` (the default) uses everything the engine has: hybrid where the
  chunks were embedded, word matching where they were not.
- `"hybrid"` runs word matching and meaning together and fuses the rankings.
  The best answer for most corpora, and what `"auto"` resolves to.
- `"semantic"` ranks by meaning alone; `"lexical"` by words alone.

Anything but `"lexical"` needs an engine with an embedding model. Without
one, `"auto"` quietly stays lexical and the explicit modes fail with a
message saying how to install one, since silence there would mean shipping worse
answers with no sign of why.

    client = Oragon(engine="embedded", model=MODEL, embed_model="embed-small")
    retriever = EngineRetriever()        # finds the client's engine itself
    ingest(paths, retriever)
    qa = DocumentQA(client, model=MODEL, retriever=retriever)
    result = qa.ask(question)

No argument means the engine this process already made: the client named
it once, and asking again would be ceremony. A process running several
engines passes the one it means (the client, or its engine) explicitly.

The index is held by the engine process, so with `engine="shared"` every
worker on the machine queries one copy (the same economics as the model
weights), and it lives exactly as long as the engine does.
"""

import typing

from .._core.api_error import ApiError
from ._engine import require_feature, resolve_engine
from .chunking import Chunk
from .store import ScoredChunk

# One index_add per batch of this many chunks: bounds the size of a single
# JSONL line rather than trusting a whole book to one write.
_BATCH = 512


class EngineRetriever:
    """`Retriever` backed by the engine's in-process BM25 index.

    `source` may be omitted (the process's engine), an `Oragon` /
    `AsyncOragon` client, or a `LocalEngine`.
    """

    def __init__(
        self,
        source: typing.Any = None,
        index: str = "default",
        *,
        mode: str = "auto",
        persist: bool = False,
    ):
        engine = resolve_engine(source, what="EngineRetriever")
        if "retrieval" not in engine.features():
            raise ApiError(
                body="this engine does not advertise retrieval; rebuild/upgrade "
                "the engine, or use oragon.rag.BM25Store, which works "
                "against any engine"
            )
        self.mode = _check_mode(mode)
        self._engine = engine
        self._index = index
        # Kept on disk by the engine and loaded when it starts again: for an
        # index that has nowhere else to come from (an app's memory), not for
        # one rebuilt from documents, whose text would then be on disk too.
        if persist:
            require_feature(
                engine,
                "index_persist",
                "this engine cannot keep an index across restarts; upgrade the engine",
            )
        self._persist = persist
        self._embedded = 0

    def __len__(self) -> int:
        # The cheapest honest count: an empty search is refused engine-side,
        # so track via the last indexed total instead of a wire round-trip.
        return getattr(self, "_total", 0)

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        batch: typing.List[typing.Dict[str, typing.Any]] = []
        for chunk in chunks:
            batch.append(
                {
                    "text": chunk.text,
                    "source": chunk.source,
                    "start": chunk.start,
                    "end": chunk.end,
                }
            )
            if len(batch) >= _BATCH:
                self._flush(batch)
                batch = []
        if batch:
            self._flush(batch)

    def _flush(self, batch: typing.List[typing.Dict[str, typing.Any]]) -> None:
        event = self._engine.control(
            {"type": "index_add", "index": self._index, "chunks": batch,
             **({"persist": True} if self._persist else {})}
        )
        self._total = int(event.get("total", 0))
        # The engine embeds as it indexes when it has a model to do it with,
        # and reports how much of the index carries vectors. Worth knowing
        # before trusting a semantic search: a lexical engine answers every
        # ingest happily and every semantic question badly.
        self._embedded = int(event.get("embedded", 0))

    @property
    def embedded(self) -> int:
        """How many indexed chunks carry an embedding. 0 means this index can
        only match on words."""
        return self._embedded

    def search(
        self, query: str, k: int = 4, *, mode: typing.Optional[str] = None
    ) -> typing.List[ScoredChunk]:
        event = self._engine.control(
            {
                "type": "index_search",
                "index": self._index,
                "query": query,
                "k": k,
                "mode": _check_mode(mode) if mode is not None else self.mode,
            }
        )
        return [
            ScoredChunk(
                chunk=Chunk(
                    text=hit.get("text", ""),
                    start=int(hit.get("start", 0)),
                    end=int(hit.get("end", 0)),
                    source=str(hit.get("source", "")),
                ),
                score=float(hit.get("score", 0.0)),
            )
            for hit in event.get("results", [])
        ]

    def drop(self) -> None:
        """Free the index and everything in it, engine-side."""
        self._engine.control({"type": "index_drop", "index": self._index})
        self._total = 0
        self._embedded = 0

    def remove(self, source: str) -> int:
        """Take one document out of the index: every chunk added under this
        `source`. Returns how many chunks went (0 if it was not there).

        For a file that changed, remove it and add it again; for something a
        user asked to forget, remove it. The rest of the index is untouched,
        and searches afterwards rank as if the document had never been
        added, so nothing has to be dropped and rebuilt.
        """
        require_feature(
            self._engine,
            "index_remove",
            "this engine cannot remove one document from an index; upgrade "
            "the engine, or drop() the index and add the rest again",
        )
        event = self._engine.control(
            {"type": "index_remove", "index": self._index, "source": source}
        )
        self._total = int(event.get("total", 0))
        return int(event.get("removed", 0))


_MODES = ("auto", "hybrid", "lexical", "semantic")


def _check_mode(mode: str) -> str:
    """Reject a mode nobody implements, here rather than at the engine: a
    typo that silently downgrades a search to word matching is a quality bug
    that never announces itself."""
    if mode not in _MODES:
        raise ApiError(
            body=f"unknown mode {mode!r}; expected one of {', '.join(_MODES)}"
        )
    return mode


__all__ = ["EngineRetriever"]
