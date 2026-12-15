"""Exercise 2: text in, checked data out. Valid data, or an error you can handle.

    python 02_checked_json.py
"""

from typing import List

from _server import connect
from pydantic import BaseModel

from oragon import ExtractionError, user


class Order(BaseModel):
    customer: str
    items: List[str]
    deliver_to: str
    pay_on_delivery: bool


MESSAGE = (
    "Hello, na Chioma. Abeg send 2 bags of rice and 1 carton of indomie "
    "to 14 Ojuelegba Road, Surulere. I go pay when e reach."
)

with connect() as client:
    try:
        order = client.chat.generate(messages=[user(f"Read this order:\n{MESSAGE}")], response_schema=Order)
        print(order)
    except ExtractionError as failure:
        print("needs a person:", failure.errors)
