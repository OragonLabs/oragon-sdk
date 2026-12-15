# Invoices to checked JSON, on the model server you already run

Reads invoices (plain text) and returns each one as data that matches a
Pydantic class, or sends it to a person for review. It never returns
half-valid data. It runs against Ollama, LM Studio, vLLM, the llama.cpp
server or any server that speaks the OpenAI API, found on this machine by
`Oragon(base_url="auto")`.

## Features

- Checked JSON: the answer must match the `Invoice` class; a wrong answer is
  asked again once with the errors, then sent for review.
- Works with any local server; nothing is sent anywhere else.
- A sum check: line items that do not add up to the total are flagged.
- Offline tests against a stand-in server: no model, no network.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a model server. With Ollama:

```sh
ollama pull qwen2.5:1.5b
uv run invoice_extractor.py invoices/*.txt
```

Another server:

```sh
ORAGON_BASE_URL=http://localhost:8000/v1 uv run invoice_extractor.py invoices/*.txt   # vLLM
ORAGON_BASE_URL=http://localhost:1234/v1 uv run invoice_extractor.py invoices/*.txt   # LM Studio
INVOICE_MODEL=llama3.2:3b uv run invoice_extractor.py invoices/office-supplies.txt   # another model
```

Output, one document per invoice:

```json
{
  "file": "invoices/office-supplies.txt",
  "invoice": {"invoice_number": "2026-0412", "total": 467.5, "items": ["..."]},
  "checks": []
}
```

Small models miss sometimes. Those invoices come back as
`{"needs_review": [...]}` with what was wrong, rather than as wrong data.

## Test it

```sh
uv run pytest
```

The tests start a stand-in Ollama on 127.0.0.1 (`tests/stub_server.py`) and
check the three paths: a matching answer, a total that does not add up, and
an answer that never matches.

## How it works

`invoice_extractor.py` passes the `Invoice` class as `response_schema`. The
`oragon` package sends the schema in the form the server accepts, checks the
answer against it, asks once more with the errors if it does not match, and
raises `ExtractionError` if it still does not. With Oragon's own engine the
schema is enforced while the model writes instead.

Licence: Apache 2.0.
