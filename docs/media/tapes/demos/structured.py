import json

from oragon import Oragon, user

INVOICE = {"type": "object", "required": ["seller", "total", "due"],
           "properties": {"seller": {"type": "string"},
                          "total": {"type": "number"},
                          "due": {"type": "string"}}}

with Oragon(model="qwen2.5-0.5b") as client:
    data = client.chat.generate(
        messages=[user("Bright Office Ltd. Total due: 467.50 USD by 3 December 2026.")],
        response_schema=INVOICE,   # data that matches, or ExtractionError
    )
print(json.dumps(data, indent=2))
