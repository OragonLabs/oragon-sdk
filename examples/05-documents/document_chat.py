"""Ask questions about a document: cited answers, and a refusal when it doesn't say.

    pip install oragon
    python examples/05-documents/document_chat.py

It writes a short handbook beside this file, so the citations point at
something you can open. Swap in your own files to try it on real documents.
"""

from pathlib import Path

from oragon import Engine, LocalModel, Oragon
from oragon.rag import DocumentQA, EngineRetriever, ingest

# Not the smallest model on purpose: answering from documents needs a model
# strong enough to say "the documents don't answer this".
MODEL = LocalModel.QWEN2_5_1_5B

HANDBOOK = """\
# Employee Handbook (excerpt)

## Time off

New hires receive 25 vacation days per year, accruing monthly from the
start date. Unused days carry over into the next year up to a cap of 10.
Sick leave is separate and does not count against vacation days.

## Remote work

Remote stretches longer than two consecutive weeks require written manager
approval. Equipment for a home office is reimbursed up to 500 euros once
every three years.
"""


def main() -> None:
    doc = Path(__file__).parent / "handbook.md"
    doc.write_text(HANDBOOK)

    with Oragon(engine=Engine.EMBEDDED, model=MODEL, embed_model="embed-small") as client:
        retriever = EngineRetriever(index="demo")
        added = ingest([doc], retriever)
        print(f"ingested {doc.name}: {added} chunks\n")

        qa = DocumentQA(client, model=MODEL, retriever=retriever,
                        system="You are the company's HR assistant. Answer briefly.")

        for question in (
            "How many vacation days do new hires get per year?",
            "How much home-office equipment cost is reimbursed?",
            "What is the salary of the CEO?",   # not in the document: must refuse
        ):
            result = qa.ask(question)
            print(f"Q: {question}")
            if result.refused:
                print("A: (refused: the document does not answer this)\n")
                continue
            print(f"A: {result.text}")
            for number, hit in enumerate(result.sources, start=1):
                chunk = hit.chunk
                status = "cited" if number in result.citations else "retrieved, not cited"
                print(f"   [{number}] ({status}) {chunk.source}:{chunk.start}-{chunk.end}")
            print()

        retriever.drop()


if __name__ == "__main__":
    main()
