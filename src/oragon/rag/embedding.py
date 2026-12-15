"""Turning text into vectors, on this machine, with no second stack to run.

An embedding is what lets retrieval find the passage that *answers* a
question rather than the one that repeats its words: "how much time off do I
get" and "annual leave entitlement is 25 days" share no vocabulary and nearly
all their meaning.

The engine holds a small embedding model beside the one it generates with, so
this is a call into a process that is already running: no embedding API to
call (which would take your documents off the machine), no second inference
library to install next to this one.

    from oragon import Oragon, LocalModel, EmbeddingModel
    from oragon.rag import EngineEmbedder

    client = Oragon(engine="embedded", model=LocalModel.QWEN2_5_1_5B,
                    embed_model=EmbeddingModel.EMBED_SMALL)
    embed = EngineEmbedder()

    vectors = embed(["the first passage", "the second passage"])
    len(vectors[0])                      # embed.dim

Vectors come back unit-length, so a dot product is the cosine similarity and
every vector database's default distance behaves the way its documentation
says it does.

Use it directly to fill a vector database you already run (`ChromaRetriever`,
`QdrantRetriever`), or hand it to `HybridStore` / `VectorStore` to keep the
index in this process.
"""

import math
import typing

from .._core.api_error import ApiError
from ._engine import require_feature, resolve_engine

# Texts per round-trip. Bounds the size of a single request without making an
# ingest chatty: a batch of chunks is one call, a book is a handful.
_BATCH = 64

_NO_MODEL = (
    "this engine has no embedding model loaded, so it can only match on "
    "words. Download one (python -m oragon download embed-small), then "
    "build the client with embed_model='embed-small'. Word matching still "
    "works with no embedding model at all: use oragon.rag.BM25Store."
)


class Embedder(typing.Protocol):
    """What the stores need from anything that produces vectors.

    One method, taking many texts at once, because batching is where the
    time goes: embedding 500 chunks one call at a time is dominated by the
    round-trips, not the model.
    """

    def embed(self, texts: typing.Sequence[str]) -> typing.List[typing.List[float]]:
        ...


class EngineEmbedder:
    """Embeddings from the engine's own model.

    `source` may be omitted (the engine this process already made), an
    `Oragon` / `AsyncOragon` client, or a `LocalEngine`.

    Callable as well as explicit (`embedder(texts)` and
    `embedder.embed(texts)` are the same call), so it drops straight into
    libraries that expect an embedding function.
    """

    def __init__(self, source: typing.Any = None, *, batch: int = _BATCH):
        engine = resolve_engine(source, what="EngineEmbedder")
        require_feature(engine, "embeddings", _NO_MODEL)
        self._engine = engine
        self._batch = max(1, int(batch))
        self._dim: typing.Optional[int] = None

    @property
    def dim(self) -> int:
        """Width of the vectors this engine produces.

        Known after the first call, and asked for with a one-word probe
        before that: a vector-database collection has to be created with
        its width, and measuring it by embedding something is what everyone
        ends up doing anyway.
        """
        if self._dim is None:
            self.embed(["dimension"])
        return int(self._dim or 0)

    def embed(
        self, texts: typing.Sequence[str]
    ) -> typing.List[typing.List[float]]:
        """One unit-length vector per text, in the order the texts came in."""
        if isinstance(texts, str):
            raise ApiError(
                body="embed() takes a list of texts, not one string; "
                "pass [text] to embed a single one"
            )
        out: typing.List[typing.List[float]] = []
        batch: typing.List[str] = []
        for text in texts:
            batch.append(str(text))
            if len(batch) >= self._batch:
                out.extend(self._flush(batch))
                batch = []
        if batch:
            out.extend(self._flush(batch))
        return out

    def embed_one(self, text: str) -> typing.List[float]:
        """The vector for a single text."""
        vectors = self.embed([text])
        return vectors[0] if vectors else []

    def __call__(
        self, texts: typing.Sequence[str]
    ) -> typing.List[typing.List[float]]:
        return self.embed(texts)

    def _flush(self, texts: typing.List[str]) -> typing.List[typing.List[float]]:
        event = self._engine.control({"type": "embed", "texts": texts})
        vectors = [
            [float(value) for value in vector] for vector in event.get("vectors", [])
        ]
        dim = int(event.get("dim", 0)) or (len(vectors[0]) if vectors else 0)
        if dim:
            self._dim = dim
        return vectors


def _unit(vector: typing.Sequence[float]) -> typing.List[float]:
    """`vector` scaled to length 1, so a dot product is its cosine."""
    values = [float(value) for value in vector]
    norm = math.sqrt(math.fsum(value * value for value in values))
    return [value / norm for value in values] if norm else values


class ClientEmbedder:
    """Embeddings from whatever server a client talks to.

    For a client built with `base_url=` (Ollama, vLLM, LM Studio, a cloud
    API), this calls the server's embeddings route through
    `client.embeddings.create`. `model` names the embedding model to use;
    left out, the first model the server lists that looks like one is used.

    Vectors come back unit-length whatever the server returns, so the stores
    in this package can compare them directly.
    """

    def __init__(self, client: typing.Any, *, model: typing.Optional[str] = None, batch: int = _BATCH):
        embeddings = getattr(client, "embeddings", None)
        if not callable(getattr(embeddings, "create", None)):
            raise ApiError(
                body="this client has no embeddings to call; build it with "
                "base_url= for a server, or use EngineEmbedder for the engine"
            )
        self._embeddings = embeddings
        self._model = model
        self._batch = max(1, int(batch))
        self._dim: typing.Optional[int] = None

    @property
    def dim(self) -> int:
        """Width of the vectors this server produces, measured on first use."""
        if self._dim is None:
            self.embed(["dimension"])
        return int(self._dim or 0)

    def embed(self, texts: typing.Sequence[str]) -> typing.List[typing.List[float]]:
        """One unit-length vector per text, in the order the texts came in."""
        if isinstance(texts, str):
            raise ApiError(
                body="embed() takes a list of texts, not one string; "
                "pass [text] to embed a single one"
            )
        items = [str(text) for text in texts]
        out: typing.List[typing.List[float]] = []
        for start in range(0, len(items), self._batch):
            part = items[start:start + self._batch]
            vectors = self._embeddings.create(part, model=self._model)
            if not isinstance(vectors, list) or len(vectors) != len(part):
                raise ApiError(body="the server returned a different number of embeddings than texts sent")
            out.extend(_unit(vector) for vector in vectors)
        if out:
            self._dim = len(out[0])
        return out

    def embed_one(self, text: str) -> typing.List[float]:
        """The vector for a single text."""
        vectors = self.embed([text])
        return vectors[0] if vectors else []

    def __call__(self, texts: typing.Sequence[str]) -> typing.List[typing.List[float]]:
        return self.embed(texts)


__all__ = ["ClientEmbedder", "Embedder", "EngineEmbedder"]
