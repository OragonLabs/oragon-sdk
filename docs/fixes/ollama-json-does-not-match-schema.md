# Fix: Ollama returns JSON that does not match my schema

**Symptom.** You pass a JSON schema to Ollama (`response_format` with
`json_schema`, or `format`), and sometimes the answer is not valid JSON, is
missing a required field, has a string where a number should be, or stops
halfway. Small models do it more often.

**Cause.** A schema in the request steers the model, but a reply can still
come back that does not match: the output ran out of tokens, the model
wrote prose around the JSON, or the model ignored a constraint. Your code
then fails far from the cause, or worse, stores half-valid data.

## Fix it: check every answer

The `oragon` package checks the answer against your schema and gives you
valid data or an error, never something in between:

```python
from pydantic import BaseModel
from oragon import ExtractionError, Oragon, user

class Invoice(BaseModel):
    invoice_number: str
    total: float

client = Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")
try:
    invoice = client.chat.generate(
        messages=[user("Invoice 2026-0412, total due 467.50 USD")],
        response_schema=Invoice,           # a Pydantic class or a JSON Schema dict
    )
    print(invoice.total)                   # an Invoice instance, already validated
except ExtractionError as failure:
    print(failure.errors)                  # what did not match: send it to a person
```

What happens on each call:

| Step | What the SDK does |
|---|---|
| 1 | Sends the schema in the form the server accepts (`json_schema`, or plain JSON mode where a server refuses schemas) |
| 2 | Turns reasoning off for the answer where the model has a switch for it, so the budget goes to the JSON |
| 3 | Validates the reply against the schema |
| 4 | If it does not match, asks once more with the exact errors |
| 5 | Still no match: raises `ExtractionError` with the errors. An answer cut off by `max_tokens` raises `TruncatedError` instead of being repaired |

## Make misses rarer

- Very small models (under 1B) miss more often, above all on nested schemas; try 1.5B or more.
- Keep the schema small: only the fields you need, with `description`s.
- Leave room: set `settings={"max_tokens": ...}` above the longest answer.
- Set `temperature` to 0 for extraction.

## When a miss is not acceptable

Checking catches a bad answer; it cannot stop the model writing one. Oragon's
own engine enforces the schema while the model writes, so an invalid answer
cannot be produced. Same code, different `Oragon(...)` line. See
[structured-output.md](../structured-output.md).

A runnable example: [examples/12-any-server-invoice](../../examples/12-any-server-invoice/).
