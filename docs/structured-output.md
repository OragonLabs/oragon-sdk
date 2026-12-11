# Structured output and decisions

## Data that matches your schema

Pass a JSON schema. You get data that matches it, or an `ExtractionError`,
nothing in between. The schema is enforced while the model writes, so output
that would break it cannot be produced.

```python
from oragon import ExtractionError, LocalModel, user

try:
    rows = client.chat.generate(
        model=LocalModel.QWEN2_5_1_5B,
        messages=[user(f"Extract every line item:\n\n{invoice_text}")],
        response_schema={"type": "array", "items": {
            "type": "object",
            "required": ["description", "amount"],
            "properties": {"description": {"type": "string"}, "amount": {"type": "number"}},
        }},
    )
except ExtractionError as failure:
    print(failure.errors)   # what was wrong; failure.text is the model's last reply
else:
    for row in rows:
        print(row["description"], row["amount"])
```

## One of your labels

```python
decision = client.chat.generate(
    model=LocalModel.QWEN2_5_1_5B,
    messages=[user(f"Which team should handle this message?\n\n{message}")],
    response_format={"type": "choice", "choices": {
        "BILLING": "payments, charges, refunds, invoices",
        "TECHNICAL": "crashes, errors, something in the app not working",
        "OTHER": "anything that is not a question about our product",
    }},
)
if decision.matched:
    print(decision.choice)
```

You get back exactly one of the labels you offered, spelled as you spelled
it, or `matched=False` when the reply was none of them. Two things make the
labels work well:

- **Say what each label is for.** Pass a dict of label to a short
  description. A bare label invites guessing from single words.
- **Offer a way out.** The model picks from the labels it is given, so if a
  message may fit none of them, add a label such as `OTHER` for it.

A plain list works too: `"choices": ["SAME", "DIFFERENT"]`.

See [examples/02-structured-output](../examples/02-structured-output/) and
[examples/03-decisions](../examples/03-decisions/).
