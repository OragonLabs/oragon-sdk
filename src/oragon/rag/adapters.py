"""Vector-database adapters: the `Retriever` protocol over clients you own.

Deliberately dependency-free: each adapter wraps a client object the caller
constructs with whatever embedding setup they already use, so this package
imports neither `chromadb` nor `qdrant_client` and adds nothing to the
install. The adapters translate shapes: your database's results in, span-
tracked `ScoredChunk`s out, so `DocumentQA` cannot tell the backends
apart.

Where the embeddings come from is the caller's choice, and now includes
`EngineEmbedder`: the engine's own model, already resident, so filling a
Chroma or Qdrant collection needs no second inference stack and never sends
a document off the machine. Pass `embedder=EngineEmbedder()` and both
adapters use it for indexing and for queries. Left unset, each database
keeps doing whatever it already does (Chroma's own embedding function; for
Qdrant, the `embed` callable you pass).
"""

import typing
import uuid

from .chunking import Chunk
from .store import ScoredChunk


class ChromaRetriever:
    """`Retriever` over a `chromadb` collection the caller created.

        import chromadb
        collection = chromadb.PersistentClient(path="./index").get_or_create_collection("docs")
        retriever = ChromaRetriever(collection)
        ingest(paths, retriever)                  # or query an existing index

    With `embedder=`, the engine's model does the embedding and the vectors
    are handed to Chroma directly:

        retriever = ChromaRetriever(collection, embedder=EngineEmbedder())

    Without it, the collection's own embedding function does the embedding,
    exactly as it would for any other Chroma user. Chroma returns distances
    (lower is better); scores are `1 / (1 + distance)` so higher is better
    like every other retriever.
    """

    def __init__(
        self, collection: typing.Any, *, embedder: typing.Optional[typing.Any] = None
    ):
        self._collection = collection
        self._embedder = embedder

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            return
        extra: typing.Dict[str, typing.Any] = {}
        if self._embedder is not None:
            extra["embeddings"] = self._embedder.embed([chunk.text for chunk in chunks])
        self._collection.add(
            **extra,
            ids=[uuid.uuid4().hex for _ in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {"source": chunk.source, "start": chunk.start, "end": chunk.end}
                for chunk in chunks
            ],
        )

    def search(self, query: str, k: int = 4) -> typing.List[ScoredChunk]:
        # Query the same way the collection was filled: a query embedded by a
        # different model than the documents matches nothing in particular,
        # and does it without erroring.
        if self._embedder is not None:
            result = self._collection.query(
                query_embeddings=self._embedder.embed([query]), n_results=k
            )
        else:
            result = self._collection.query(query_texts=[query], n_results=k)
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        out: typing.List[ScoredChunk] = []
        for index, text in enumerate(documents):
            meta = metadatas[index] if index < len(metadatas) else {}
            distance = distances[index] if index < len(distances) else 0.0
            out.append(
                ScoredChunk(
                    chunk=Chunk(
                        text=text,
                        start=int(meta.get("start", 0)),
                        end=int(meta.get("end", 0)),
                        source=str(meta.get("source", "")),
                    ),
                    score=1.0 / (1.0 + float(distance)),
                )
            )
        return out


class QdrantRetriever:
    """`Retriever` over a `qdrant_client` client plus something that embeds.

        from qdrant_client import QdrantClient
        client = QdrantClient(path="./index")     # local mode, no server
        retriever = QdrantRetriever(client, "docs", embedder=EngineEmbedder())

    `embedder` is anything with `embed(texts) -> list of vectors`, normally
    `EngineEmbedder`, so the vectors come from the model already resident.
    `embed=` remains for a caller who has a per-text callable of their own
    (`embed(text) -> sequence of floats`); one of the two is required.

    Qdrant similarity scores are used as-is (higher is better).
    """

    def __init__(
        self,
        client: typing.Any,
        collection: str,
        *,
        embedder: typing.Optional[typing.Any] = None,
        embed: typing.Optional[typing.Callable[[str], typing.Sequence[float]]] = None,
    ):
        if embedder is None and embed is None:
            raise ValueError(
                "QdrantRetriever needs vectors: pass embedder=EngineEmbedder() "
                "or embed=<your callable>"
            )
        self._client = client
        self._collection = collection
        self._embedder = embedder
        self._embed_one = embed

    def _vectors(self, texts: typing.Sequence[str]) -> typing.List[typing.List[float]]:
        """Batch through the embedder when there is one, or call the
        per-text callable once each when there is not."""
        if self._embedder is not None:
            return [list(vector) for vector in self._embedder.embed(list(texts))]
        assert self._embed_one is not None
        return [list(self._embed_one(text)) for text in texts]

    def add(self, chunks: typing.Iterable[Chunk]) -> None:
        chunks = list(chunks)
        vectors = self._vectors([chunk.text for chunk in chunks]) if chunks else []
        points = [
            {
                "id": uuid.uuid4().hex,
                "vector": vectors[index],
                "payload": {
                    "text": chunk.text,
                    "source": chunk.source,
                    "start": chunk.start,
                    "end": chunk.end,
                },
            }
            for index, chunk in enumerate(chunks)
        ]
        if points:
            self._client.upsert(collection_name=self._collection, points=points)

    def search(self, query: str, k: int = 4) -> typing.List[ScoredChunk]:
        hits = self._client.search(
            collection_name=self._collection,
            query_vector=self._vectors([query])[0],
            limit=k,
        )
        out: typing.List[ScoredChunk] = []
        for hit in hits:
            payload = getattr(hit, "payload", None) or {}
            out.append(
                ScoredChunk(
                    chunk=Chunk(
                        text=str(payload.get("text", "")),
                        start=int(payload.get("start", 0)),
                        end=int(payload.get("end", 0)),
                        source=str(payload.get("source", "")),
                    ),
                    score=float(getattr(hit, "score", 0.0)),
                )
            )
        return out


__all__ = ["ChromaRetriever", "QdrantRetriever"]
