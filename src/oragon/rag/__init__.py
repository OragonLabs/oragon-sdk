"""Question answering over local documents, fully offline.

    from oragon import Oragon, LocalModel, EmbeddingModel
    from oragon.rag import DocumentQA, EngineRetriever, ingest

    client = Oragon(engine="embedded", model=LocalModel.QWEN2_5_1_5B,
                    embed_model=EmbeddingModel.EMBED_SMALL)
    retriever = EngineRetriever()
    ingest(["handbook.md", "policy.pdf"], retriever)

    qa = DocumentQA(client, model=LocalModel.QWEN2_5_1_5B, retriever=retriever,
                    system="You are the HR assistant. Answer briefly.")
    result = qa.ask("How many vacation days do new hires get?")

Retrieval runs two rankers over the same chunks, because they fail in
opposite directions. Word matching (BM25) finds the passage that repeats the
question's rare terms (an error code, a part number, a clause) and misses
the one that answers it in different words. Embeddings find that one and are
weakest exactly where a rare term carries the answer. The default fuses both
rankings, which beats either alone; with no embedding model installed
everything still works, on words.

The pieces, separable on purpose:

- `chunk_text` / `Chunk`: splitting with exact source spans, so every answer
  can cite `file:start-end` offsets a reviewer can open.
- `ingest` / `read_document`: files to chunks in a store (.txt/.md built in,
  .pdf via `pip install pypdf`; PDF, Word and HTML with tables kept via
  `pip install "oragon[docling]"`).
- `read_pages` / `Page`: a document page by page, each with its number and
  its own heading, so answers can say which page a fact is on and which
  pages are only pictures.
- `EngineRetriever`: the preferred retriever: the index lives inside the
  engine, embedded and ranked in native code, shared by every client of that
  engine. `mode=` picks hybrid, semantic or lexical ranking.
- `EngineEmbedder`: text to vectors from the engine's own embedding model,
  for filling a vector database you already run.
- `MemoryRetriever`: the retriever for any client, including one built with
  `base_url=` for Ollama, vLLM, LM Studio or a cloud API. Ranks by words and
  meaning when the server has an embedding model, by words when it has none.
- `ClientEmbedder`: text to vectors from the server a client talks to.
- `verify_citations`: checks an answer's citations and quotes against the
  source texts, with no model, so it works on any model's output.
- `BM25Store`: the pure-Python word-matching fallback: works against any
  engine at all, zero dependencies, no embedding model needed.
- `VectorStore` / `HybridStore`: the same semantic and fused ranking as the
  engine's, held in this process, saveable to a file.
- `Retriever`: the protocol; anything with `search(query, k)` plugs in.
- `ChromaRetriever` / `QdrantRetriever`: the same protocol over vector
  databases you already run, wrapping client objects you construct.
- `DocumentQA`: configure once (client, retriever, your system prompt),
  ask many times; every answer cited, or an honest refusal.
"""

from .adapters import ChromaRetriever, QdrantRetriever
from .chunking import Chunk, chunk_text
from .embedding import ClientEmbedder, Embedder, EngineEmbedder
from .ingest import Page, ingest, read_document, read_pages
from .memory import MemoryRetriever
from .native import EngineRetriever
from .qa import Answer, DocumentQA
from .store import BM25Store, Retriever, ScoredChunk
from .vector import HybridStore, VectorStore
from .verify import CitationCheck, CitationResult, verify_citations

__all__ = [
    "Answer",
    "BM25Store",
    "Chunk",
    "ChromaRetriever",
    "CitationCheck",
    "CitationResult",
    "ClientEmbedder",
    "DocumentQA",
    "Embedder",
    "EngineEmbedder",
    "EngineRetriever",
    "HybridStore",
    "MemoryRetriever",
    "Page",
    "QdrantRetriever",
    "Retriever",
    "ScoredChunk",
    "VectorStore",
    "chunk_text",
    "ingest",
    "read_document",
    "read_pages",
    "verify_citations",
]
