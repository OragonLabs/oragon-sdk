"""Send 16 requests at once and watch the engine share the work.

    pip install oragon
    python examples/08-concurrency/many_requests.py

All 16 share one system prompt, so it is computed once. The engine runs as
many at the same time as the model's memory allows, up to 16 free (from the
next release; 4 on 0.1.10; more needs a paid plan); the rest wait in the
queue and start as lanes free up. Nothing is dropped.
"""

import asyncio
import time

from oragon import AsyncOragon, Engine, LocalModel, system, user

MODEL = LocalModel.QWEN2_5_0_5B
SYSTEM = system("You are a support assistant for a telecom company. Reply in one short sentence.")
QUESTIONS = [f"Customer {n}: my data bundle ran out early. What can I do?" for n in range(1, 17)]


async def ask(client, question: str):
    started = time.perf_counter()
    reply = await client.chat.generate(messages=[SYSTEM, user(question)])
    return time.perf_counter() - started, reply


async def main() -> None:
    async with AsyncOragon(engine=Engine.EMBEDDED, model=MODEL) as client:
        await ask(client, "warm-up")   # loads the model before the clock starts

        started = time.perf_counter()
        results = await asyncio.gather(*(ask(client, q) for q in QUESTIONS))
        wall = time.perf_counter() - started

    cached = sum(reply.usage.cached_tokens or 0 for _, reply in results)
    print(f"{len(results)} requests in {wall:.1f}s "
          f"(slowest {max(t for t, _ in results):.1f}s, fastest {min(t for t, _ in results):.1f}s)")
    print(f"prompt tokens read from cache: {cached}")
    print("first answer:", results[0][1].choices[0].message.content.strip())


if __name__ == "__main__":
    asyncio.run(main())
