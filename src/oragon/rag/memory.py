"""Retrieval held in this process, for any client on any server.

`MemoryRetriever` is the retriever to reach for when the client talks to a
server that is not Oragon's engine (Ollama, vLLM, LM Studio, a cloud API),
or when you simply want the index in your own process:

    from oragon import Oragon
    from oragon.rag import DocumentQA, MemoryRetriever, ingest

    client = Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")
    retriever = MemoryRetriever(client)
    ingest(["handbook.md", "policy.pdf"], retriever)

    qa = DocumentQA(client, retriever=retriever)
    result = qa.ask("How many vacation days do new hires get?")

When the server has an embedding model, chunks are embedded through it and
ranked by words and meaning together. When it has none, ranking is by words
alone (BM25), so document questions always work and only the quality of the
ranking depends on the server.
"""

import typing

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from ..local.errors import ModelNotFoundError
from .chunking import Chunk
from .embedding import ClientEmbedder, Embedder, EngineEmbedder
from .store import BM25Store, ScoredChunk
from .vector import VectorStore, fuse_by_rank

log = _root_logger.getChild("rag")

_MODES = ("auto", "hybrid", "lexical", "semantic")

# How deep each ranker looks before fusion, as a multiple of k (the same
# depth HybridStore uses, so both fuse the same way).
_FUSION_DEPTH = 5

# The engine's own embedding model is the one the default "close enough"
# floor in DocumentQA was measured on. Another server's model scores on its
# own scale, so no floor is assumed for it unless the caller sets one.
_ENGINE_FLOOR = object()


def _embedder_for(client: typing.Any, model: typing.Optional[str]) -> typing.Optional[Embedder]:
    """The embedder a client can offer, or None when it has none."""
    if client is None:
        return None
    embeddings = getattr(client, "embeddings", None)
    if callable(getattr(embeddings, "create", None)):
        return ClientEmbedder(client, model=model)
    if getattr(client, "_local_engine", None) is not None:
        try:
            return EngineEmbedder(client)
        except ApiError:
            return None  # the engine has no embedding model loaded
    return None


def _server_says_no_embeddings(client: typing.Any) -> bool:
    """True when the server's known profile says it cannot embed."""
    transport = getattr(client, "_transport", None)
    if transport is None:
        return False
    try:
        profile = transport.server.profile
    except Exception:  # noqa: BLE001 - not reachable yet: the embed call will say why
        return False
    return profile.supports("embeddings") is False


class MemoryRetriever:
    """Words and meaning, ranked in this process, over any client.

    - `client`: an `Oragon` client. With `base_url=` its server's embeddings
      are used; on Oragon's engine, the engine's embedding model. Leave it
      out (or pass None) to rank by words only.
    - `embed_model`: the server's embedding model to use, when it lists more
      than one or names it in a way that is not recognised.
    - `mode`: `"auto"` (the default) ranks by words and meaning when
      embeddings work and by words alone when they do not. `"hybrid"` and
      `"semantic"` insist on embeddings and fail with a clear error without
      them; `"lexical"` never embeds.
    - `meaning_floor`: how close in meaning (a cosine similarity) the best
      passage must be before `DocumentQA` answers at all. Every embedding
      model scores on its own scale, so this is unset for another server's
      model (the model's own refusal still applies) and set to the measured
      default for the engine's. Set it once you have measured your model.

    `search(query, k, mode=...)` overrides the mode for one call.
    """

    def __init__(
        self,
        client: typing.Any = None,
        *,
        embed_model: typing.Optional[str] = None,
        mode: str = "auto",
        meaning_floor: typing.Any = _ENGINE_FLOOR,
    ):
        if mode not in _MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(_MODES)}")
        self.mode = mode
        self.lexical = BM25Store()
        self._client = client
        self._checked = False
        self._embedder = None if mode == "lexical" else _embedder_for(client, embed_model)
        self.semantic: typing.Optional[VectorStore] = (
            VectorStore(self._embedder) if self._embedder is not None else None
        )
        if mode in ("hybrid", "semantic") and self.semantic is None:
            raise ApiError(body=self._no_embeddings(mode))
        if meaning_floor is _ENGINE_FLOOR:
            from .qa import _MEANING_FLOOR

            meaning_floor = _MEANING_FLOOR if isinstance(self._embedder, EngineEmbedder) else None
        self.meaning_floor: typing.Optional[float] = meaning_floor

    @staticmethod
    def _no_embeddings(mode: str) -> str:
        return (
            f"mode={mode!r} ranks by meaning, and this client has no embedding model. "
            "Load one on the server (for example an embedding model in Ollama) or pass "
            "embed_model=, or use mode='auto' to rank by words"
        )

    def __len__(self) -> int:
        return len(self.lexical)

    @property
    def embedded(self) -> bool:
        """True while chunks are being ranked by meaning as well as words."""
        return self.semantic is not None

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            return
        if self.semantic is not None and not self._checked:
            self._checked = True
            if self.mode == "auto" and _server_says_no_embeddings(self._client):
                log.info("the server has no embeddings; ranking by words only")
                self.semantic = None
        if self.semantic is not None:
            try:
                # The vectors first, as HybridStore does: both rankers must
                # hold the same chunks in the same order to be fused.
                self.semantic.add(chunks)
            except Exception as exc:  # noqa: BLE001 - any failure to embed
                if self.mode != "auto" or len(self.lexical):
                    # Chunks already held vectors: dropping them now would
                    # quietly change how everything ranks, so say it failed.
                    raise
                if isinstance(exc, ModelNotFoundError):
                    log.info("no embedding model on the server (%s); ranking by words only", exc)
                else:
                    log.warning(
                        "the server could not embed the documents (%s); ranking by words only", exc
                    )
                self.semantic = None
        self.lexical.add(chunks)

    def search(
        self, query: str, k: int = 4, *, mode: typing.Optional[str] = None
    ) -> typing.List[ScoredChunk]:
        """The best-matching chunks for `query`, highest score first."""
        mode = mode or self.mode
        if mode not in _MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(_MODES)}")
        if mode == "auto":
            mode = "hybrid" if self.semantic is not None else "lexical"
        if mode == "lexical":
            return self.lexical.search(query, k)
        if self.semantic is None:
            raise ApiError(body=self._no_embeddings(mode))
        if mode == "semantic":
            return self.semantic.search(query, k)
        depth = max(k * _FUSION_DEPTH, k)
        fused = fuse_by_rank(self.lexical.rank(query, depth), self.semantic.rank(query, depth))
        return [
            ScoredChunk(chunk=self.lexical.chunk(index), score=score)
            for index, score in fused[:k]
        ]


__all__ = ["MemoryRetriever"]
