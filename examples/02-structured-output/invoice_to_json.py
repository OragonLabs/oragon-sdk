"""Turn an invoice into validated JSON: data that matches the schema, or an error.

    pip install oragon
    python examples/02-structured-output/invoice_to_json.py
"""

import json

from oragon import Engine, ExtractionError, LocalModel, Oragon, user

MODEL = LocalModel.QWEN2_5_1_5B

INVOICE = """\
INVOICE 2026-0412            Bright Office Supplies Ltd
Date: 3 November 2026        Customer: Lagoon Clinic

2 x Ergonomic chair            @ 180.00   = 360.00
5 x Printer paper (box)        @  12.50   =  62.50
1 x Desk lamp                  @  45.00   =  45.00

Total due: 467.50 USD
"""

SCHEMA = {
    "type": "object",
    "required": ["invoice_number", "date", "items", "total"],
    "properties": {
        "invoice_number": {"type": "string"},
        "date": {"type": "string"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["description", "quantity", "amount"],
                "properties": {
                    "description": {"type": "string"},
                    "quantity": {"type": "integer"},
                    "amount": {"type": "number"},
                },
            },
        },
        "total": {"type": "number"},
    },
}


def main() -> None:
    with Oragon(engine=Engine.EMBEDDED, model=MODEL) as client:
        try:
            data = client.chat.generate(
                messages=[user(f"Extract this invoice:\n\n{INVOICE}")],
                response_schema=SCHEMA,
            )
        except ExtractionError as failure:
            # No half-valid data: route it to a person instead of guessing.
            print("could not extract:", failure.errors)
            return
    print(json.dumps(data, indent=2))
    print("items add up:", round(sum(item["amount"] for item in data["items"]), 2) == data["total"])


if __name__ == "__main__":
    main()
