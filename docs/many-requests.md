# Many requests at once

Oragon is built to serve traffic, not one chat window. When requests pile up:

1. **Several run at the same time.** The engine has lanes; each generates one
   request at a time. Up to 16 lanes free; more
   than 16 needs a paid plan. With no `lanes=`, the engine runs as many as
   the model's memory allows on this machine, and says so when that is fewer.
   Requests in different lanes share the same passes over the model, so four
   requests cost far less than four times one.
2. **Shared prompts are computed once.** Requests that start with the same
   text, such as a system prompt, reuse it. Eight agents sharing one
   instruction went from 11 s to 2.2 s in our test.
3. **The rest wait in a queue.** When every lane is busy, a new request waits
   for one. Nothing is dropped or cut off partway.
4. **The queue has limits.** By default 256 requests per lane, within a memory
   budget. A chat request waits as long as its own `timeout=` allows, or ten
   minutes from a client that sends none. Set `max_queue_wait=` to turn a
   request away when it would wait longer than that.
5. **A request turned away was never started**, so sending it again is safe.
6. **The SDK retries it for you**, up to three times with short random
   pauses. You only see `EngineBusyError` when the overload lasts.
7. **Over HTTP it is a `429`**, which OpenAI client libraries retry on their own.

## Settings

```python
from oragon import Oragon, Engine, LocalModel

client = Oragon(
    engine=Engine.EMBEDDED,
    model=LocalModel.QWEN2_5_1_5B,
    lanes=4,             # unset, the engine sizes it: up to 16 free
    max_queue=512,       # how many may wait for a lane
    max_queue_wait=10,   # seconds a caller will wait; 0 = always wait
)

client.stats()   # lanes busy, requests waiting, queue limits, cache reuse
client.ping()    # health check, answered even while busy
```

Asking for more lanes than your plan allows runs with what it allows and says
so; it is not an error.

`AsyncOragon` behaves the same: `asyncio.gather` over many calls really does
overlap. Over HTTP, the same figures are at `/metrics` (Prometheus) and
`/v1/status` (JSON).

See [examples/08-concurrency](../examples/08-concurrency/).
