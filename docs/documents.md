# Questions over your documents

```python
from oragon import Oragon, Engine, LocalModel
from oragon.rag import DocumentQA, EngineRetriever, ingest

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B, embed_model="embed-small")
retriever = EngineRetriever(index="handbook")
ingest(["handbook.md", "policy.pdf"], retriever)

qa = DocumentQA(client, model=LocalModel.QWEN2_5_1_5B, retriever=retriever)
result = qa.ask("How many vacation days do new hires get?")

if result.refused:
    print("The documents don't say.")
else:
    print(result.text)               # with citations like [1]
    for hit in result.sources:       # the exact place in each file
        print(hit.chunk.source, hit.chunk.start, hit.chunk.end)
```

- **Search by words and by meaning**, entirely on your machine. A small
  embedding model runs inside the same engine, so there is no second service.
- **A cited answer, or a refusal.** When nothing relevant is found, or the model
  cannot say which source its answer came from, `result.refused` is `True`.
- **Citations you can open.** Each one points at an exact span of a file. A
  citation the model made up is flagged, never quietly fixed.

Use a model of at least 1.5B for document questions: smaller models are less
reliable at saying "the documents don't answer this".

Already run a vector database? `oragon serve` exposes `/v1/embeddings` for it.

See [examples/05-documents](../examples/05-documents/).
