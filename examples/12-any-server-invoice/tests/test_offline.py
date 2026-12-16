"""The invoice extractor against a stand-in Ollama: no model, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from invoice_extractor import client, extract  # noqa: E402
from stub_server import StubOllama  # noqa: E402

GOOD = {
    "invoice_number": "2026-0412",
    "issued": "3 November 2026",
    "seller": "Bright Office Supplies Ltd",
    "customer": "Lagoon Clinic",
    "currency": "USD",
    "items": [
        {"description": "Ergonomic chair", "quantity": 2, "amount": 360.0},
        {"description": "Printer paper (box)", "quantity": 5, "amount": 62.5},
        {"description": "Desk lamp", "quantity": 1, "amount": 45.0},
    ],
    "total": 467.5,
}
INVOICE = (HERE.parent / "invoices" / "office-supplies.txt").read_text(encoding="utf-8")


@pytest.fixture
def stub(tmp_path, monkeypatch):
    # Keep what the SDK learns about servers out of the user's own folders.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    server = StubOllama()
    yield server
    server.close()


def test_a_matching_answer_comes_back_as_checked_data(stub):
    stub.replies.append(json.dumps(GOOD))
    with client(base_url=stub.base_url) as llm:
        result = extract(llm, INVOICE)
    assert result["invoice"]["total"] == 467.5
    assert result["checks"] == []
    sent = stub.requests[0]
    assert sent["response_format"]["type"] == "json_schema"
    assert "Lagoon Clinic" in sent["messages"][-1]["content"]


def test_a_total_that_does_not_add_up_is_flagged(stub):
    stub.replies.append(json.dumps({**GOOD, "total": 500.0}))
    with client(base_url=stub.base_url) as llm:
        result = extract(llm, INVOICE)
    assert result["checks"] == ["items add up to 467.5, the invoice says 500.0"]


def test_a_wrong_answer_is_asked_again_then_sent_for_review(stub):
    stub.replies += [json.dumps({"total": "a lot"}), "I cannot read this invoice."]
    with client(base_url=stub.base_url) as llm:
        result = extract(llm, INVOICE)
    assert "needs_review" in result and result["needs_review"]
    assert len(stub.requests) == 2
