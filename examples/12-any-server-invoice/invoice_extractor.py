"""Turn invoices into checked JSON with the model server you already run.

    ollama pull qwen2.5:1.5b
    uv run invoice_extractor.py invoices/*.txt

Works with Ollama, LM Studio, vLLM, the llama.cpp server or any server that
speaks the OpenAI API: `base_url="auto"` finds the one running on this
machine. Set ORAGON_BASE_URL to name one (for example
http://localhost:8000/v1), and INVOICE_MODEL to pick a model.

Each invoice comes back as data that matches the `Invoice` class, or is sent
to a person for review: never half-valid data.
"""

from __future__ import annotations

import json
import os
import sys
import typing
from pathlib import Path

from pydantic import BaseModel, Field

from oragon import ExtractionError, Oragon, system, user


class LineItem(BaseModel):
    description: str
    quantity: float = Field(description="How many, 1 when not stated")
    amount: float = Field(description="The line's total, not the unit price")


class Invoice(BaseModel):
    invoice_number: str
    issued: str = Field(description="The invoice date as written")
    seller: str
    customer: str
    currency: str = Field(description="ISO code such as USD or NGN")
    items: typing.List[LineItem]
    total: float


INSTRUCTIONS = (
    "You extract invoices. Copy names and numbers exactly as written. "
    "Amounts are plain numbers without currency signs or thousands separators."
)


def client(base_url: typing.Optional[str] = None, model: typing.Optional[str] = None) -> Oragon:
    """A client for the server at `base_url`, or the first one running here."""
    return Oragon(
        base_url=base_url or os.environ.get("ORAGON_BASE_URL") or "auto",
        model=model or os.environ.get("INVOICE_MODEL") or None,
    )


def extract(llm: Oragon, text: str) -> typing.Dict[str, typing.Any]:
    """One invoice: `{"invoice": {...}, "checks": [...]}`, or
    `{"needs_review": [...]}` when the model's answer did not match."""
    try:
        invoice = llm.chat.generate(
            messages=[system(INSTRUCTIONS), user(text)],
            response_schema=Invoice,
            settings={"temperature": 0, "max_tokens": 600},
        )
    except ExtractionError as failure:
        return {"needs_review": [str(error) for error in failure.errors]}
    checks = []
    added = round(sum(item.amount for item in invoice.items), 2)
    if abs(added - invoice.total) > 0.01:
        checks.append(f"items add up to {added}, the invoice says {invoice.total}")
    return {"invoice": invoice.model_dump(), "checks": checks}


def main(paths: typing.Sequence[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    with client() as llm:
        print(f"using {llm.server.name} at {llm.server.base_url}", file=sys.stderr)
        for path in paths:
            result = extract(llm, Path(path).read_text(encoding="utf-8"))
            print(json.dumps({"file": path, **result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
