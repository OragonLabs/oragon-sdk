"""Chat with a local model: one reply, a stream, then several at once.

    pip install oragon
    python examples/01-chat/chat.py
"""

import asyncio

from oragon import AsyncOragon, Engine, LocalModel, Oragon, system, user

MODEL = LocalModel.QWEN2_5_1_5B


def one_reply_and_a_stream() -> None:
    with Oragon(engine=Engine.EMBEDDED, model=MODEL) as client:
        reply = client.chat.generate(messages=[user("Name one primary color.")])
        print("reply:", reply.choices[0].message.content)

        print("stream: ", end="")
        for chunk in client.chat.generate(
            messages=[system("Answer in one sentence."), user("Why is the sky blue?")],
            stream=True,
        ):
            if isinstance(chunk, str):
                print(chunk, end="", flush=True)
        print()


EMAILS = [
    "Hi team, the quarterly report is attached. Please review it before Friday's meeting.",
    "Your order #4821 has shipped and should arrive on Tuesday.",
    "Reminder: the office will be closed on Monday for the public holiday.",
    "Thanks for applying. We would like to invite you to a second interview next week.",
]


async def several_at_once() -> None:
    ask = "Write a subject line of at most six words for this email. Reply with the subject line only.\n\n"
    async with AsyncOragon(engine=Engine.EMBEDDED, model=MODEL) as client:
        replies = await asyncio.gather(*(
            client.chat.generate(messages=[user(ask + email)]) for email in EMAILS
        ))
    for email, reply in zip(EMAILS, replies):
        print(f"{reply.choices[0].message.content.strip():45} <- {email[:40]}...")


if __name__ == "__main__":
    one_reply_and_a_stream()
    asyncio.run(several_at_once())
