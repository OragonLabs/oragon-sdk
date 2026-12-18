from pathlib import Path

from oragon import Oragon
from oragon.rag import DocumentQA, EngineRetriever, ingest

with Oragon(model="phi-4-mini", embed_model="embed-small") as client:
    retriever = EngineRetriever(index="handbook")
    ingest(["handbook.md"], retriever)
    qa = DocumentQA(client, model="phi-4-mini", retriever=retriever)
    for question in ("How many vacation days do new hires get?", "What is the CEO's salary?"):
        result = qa.ask(question)
        print("Q:", question)
        print("A:", "(the documents do not say)" if result.refused else result.text)
        for number in result.citations:
            print("   cited:", Path(result.sources[number - 1].chunk.source).name)
    retriever.drop()
