"""Exercise 1: a reply, then the same reply as it is written.

    python 01_chat.py
"""

from _server import connect

from oragon import user

with connect() as client:
    print("server:", client.server.name, client.server.base_url)
    reply = client.chat.generate(messages=[user("Give three tips for saving phone data.")])
    print(reply.choices[0].message.content)

    print("\nstreamed:")
    for piece in client.chat.generate(messages=[user("Write one line about Lagos traffic.")], stream=True):
        if isinstance(piece, str):
            print(piece, end="", flush=True)
    print()
