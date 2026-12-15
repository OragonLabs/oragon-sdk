"""Exercise 3: the model calls your Python functions; the SDK runs the loop.

    python 03_tools.py
"""

from _server import connect

PRICES = {"rice": 78000, "beans": 52000, "garri": 31000}


def price_of(item: str) -> str:
    """The price in naira of one 50 kg bag of an item."""
    price = PRICES.get(item.strip().lower())
    return f"{price} naira" if price else "not sold here"


with connect() as client:
    final = client.chat.act(
        messages="How much are one bag of rice and one bag of garri together?",
        tools=[price_of],
        on_tool=lambda name, arguments, result: print(f"  tool {name}({arguments}) -> {result}"),
    )
    print(final.choices[0].message.content)
