"""`client.embeddings` for the built-in engine.

The same calls as a client built with `base_url=` (`remote/embeddings.py`):
`create()` returns one vector per text, `rerank()` orders documents by
relevance. The vectors come from the engine's own embedding model, the one
the document tools use, so nothing else is started.
"""

from __future__ import annotations

import typing

from ..remote.embeddings import Ranked, _cosine
from .errors import ModelNotFoundError


class LocalEmbeddingsClient:
    """`client.embeddings` for `Oragon(engine=Engine.EMBEDDED, ...)`."""

    def __init__(self, engine: typing.Any):
        self._engine = engine
        self._embedder: typing.Any = None

    def _embed(self, texts: typing.List[str]) -> typing.List[typing.List[float]]:
        if self._embedder is None:
            from ..rag.embedding import EngineEmbedder

            self._embedder = EngineEmbedder(self._engine)
        return self._embedder.embed(texts)

    def _check_model(self, model: typing.Optional[str]) -> None:
        """A model other than the engine's is refused by name, never ignored:
        the engine embeds with the one it was started with."""
        if not model:
            return
        running = getattr(self._engine, "_requested_embed", None)
        if running is None:
            raise ModelNotFoundError(
                body=f"this engine was started without a named embedding model, so it cannot promise {model!r}; "
                f"create the client with embed_model={model!r}"
            )
        if str(model) != str(running):
            raise ModelNotFoundError(
                body=f"this engine embeds with {running!r}, not {model!r}; create the client with embed_model={model!r}"
            )

    def create(
        self, input: typing.Union[str, typing.Sequence[str]], *, model: typing.Optional[str] = None
    ) -> typing.List[typing.List[float]]:
        """One vector per input text, in input order."""
        texts = [input] if isinstance(input, str) else [str(text) for text in input]
        if not texts:
            return []
        self._check_model(model)
        return self._embed(texts)

    def rerank(
        self,
        query: str,
        documents: typing.Sequence[str],
        *,
        model: typing.Optional[str] = None,
        top_n: typing.Optional[int] = None,
    ) -> typing.List[Ranked]:
        """`documents` ordered by relevance to `query`, best first."""
        docs = list(documents)
        if not docs:
            return []
        vectors = self.create([query, *docs], model=model)
        ranked = sorted(
            (Ranked(i, _cosine(vectors[0], v), docs[i]) for i, v in enumerate(vectors[1:])),
            key=lambda r: r.score,
            reverse=True,
        )
        return ranked[:top_n] if top_n is not None else ranked
