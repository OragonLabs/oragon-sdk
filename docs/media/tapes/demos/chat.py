from oragon import Oragon, user

with Oragon(model="qwen2.5-0.5b") as client:
    question = user("In two sentences, why do lighthouses flash?")
    for piece in client.chat.generate(messages=[question], stream=True):
        if isinstance(piece, str):
            print(piece, end="", flush=True)
    print()
