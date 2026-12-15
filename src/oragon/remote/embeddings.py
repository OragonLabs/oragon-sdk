"""Embeddings and reranking on any server, through one call each.

`create()` uses `/v1/embeddings`, which Ollama, vLLM, LM Studio, LocalAI and
the cloud APIs share. `rerank()` uses the server's rerank route where it has
one (`/v1/rerank` or `/rerank`, as vLLM and LocalAI serve), and otherwise
ranks by embedding similarity, so the call works everywhere and only the
quality of the ranking depends on the server.
"""

from __future__ import annotations

import math
import typing

from ..local.errors import FeatureUnsupportedError, LocalEngineError, ModelNotFoundError
from ._transport import Transport

_EMBED_HINTS = ("embed", "bge", "e5-", "gte", "nomic", "minilm", "mxbai")
_RERANK_HINTS = ("rerank",)


class Ranked(typing.NamedTuple):
    """One document's place in a reranking."""

    index: int
    score: float
    document: str


def _cosine(a: typing.Sequence[float], b: typing.Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class RemoteEmbeddingsClient:
    """`client.embeddings` for a client built with `base_url=`."""

    def __init__(self, transport: Transport):
        self._transport = transport

    def _pick(self, model: typing.Optional[str], hints: typing.Sequence[str], what: str) -> str:
        if model:
            return model
        server = self._transport.server
        for name in server.models:
            if any(hint in name.lower() for hint in hints):
                return name
        raise ModelNotFoundError(body=f"{server.name} lists no {what} model; pass model= with the one to use")

    def create(
        self, input: typing.Union[str, typing.Sequence[str]], *, model: typing.Optional[str] = None
    ) -> typing.List[typing.List[float]]:
        """One vector per input text, in input order."""
        texts = [input] if isinstance(input, str) else list(input)
        if not texts:
            return []
        name = self._pick(model, _EMBED_HINTS, "embedding")
        body = self._transport.post_json("/embeddings", {"model": name, "input": texts}, name)
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise LocalEngineError(body=f"{self._transport.server.name} returned no embeddings")
        ordered = sorted(
            (d for d in data if isinstance(d, dict)),
            key=lambda d: d.get("index", 0) if isinstance(d.get("index"), int) else 0,
        )
        vectors = []
        for item in ordered:
            vector = item.get("embedding")
            if not isinstance(vector, list):
                raise LocalEngineError(body="an embedding in the server's answer was not a list of numbers")
            vectors.append([float(v) for v in vector])
        return vectors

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
        server = self._transport.server
        ranked: typing.Optional[typing.List[Ranked]] = None
        if server.profile.supports("rerank") is not False:
            try:
                name = self._pick(model, _RERANK_HINTS, "rerank")
            except ModelNotFoundError:
                name = None
            if name is not None:
                ranked = self._server_rerank(name, query, docs)
        if ranked is None:
            vectors = self.create([query, *docs], model=None if model and any(h in model.lower() for h in _RERANK_HINTS) else model)
            ranked = sorted(
                (Ranked(i, _cosine(vectors[0], v), docs[i]) for i, v in enumerate(vectors[1:])),
                key=lambda r: r.score, reverse=True,
            )
        return ranked[:top_n] if top_n else ranked

    def _server_rerank(self, model: str, query: str, docs: typing.List[str]) -> typing.Optional[typing.List[Ranked]]:
        for path in ("/rerank", "@/rerank", "@/v1/rerank"):
            try:
                body = self._transport.post_json(path, {"model": model, "query": query, "documents": docs}, model)
            except (FeatureUnsupportedError, LocalEngineError):
                continue
            results = body.get("results") if isinstance(body, dict) else None
            if not isinstance(results, list):
                continue
            ranked = []
            for item in results:
                if not isinstance(item, dict) or not isinstance(item.get("index"), int):
                    continue
                score = item.get("relevance_score", item.get("score", 0.0))
                index = item["index"]
                if 0 <= index < len(docs):
                    ranked.append(Ranked(index, float(score) if isinstance(score, (int, float)) else 0.0, docs[index]))
            if ranked:
                return sorted(ranked, key=lambda r: r.score, reverse=True)
        return None
