# What Oragon is built on

Oragon runs models with two open-source engines, and adds the parts you need
to serve many people at once. We name them because you should know what you
are running.

| Where | Engine underneath | Licence |
|---|---|---|
| Laptops, servers, CPUs, Apple and most other GPUs | [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| NVIDIA GPU servers, with `oragon[gpu]` | [vLLM](https://github.com/vllm-project/vllm) | Apache 2.0 |

Oragon is not affiliated with or endorsed by either project.

## llama.cpp

The Oragon engine runs llama.cpp inside itself, through its Rust bindings.
llama.cpp does the arithmetic: it reads the model and computes each token.
We set it up and changed it for serving many requests at once:

- **One model, many lanes.** Requests in different lanes share each pass over
  the model, so four requests cost far less than four times one.
- **One shared pool of memory.** With `--kv-pool auto`, all lanes draw on the
  same memory, so requests that start with the same prompt store it once and
  more lanes fit.
- **Threads chosen per step.** On CPUs with fast and slow cores the engine
  measures both ways of running a step and uses the faster one.
- **Newer Apple GPU code.** We carry a newer way of sending work to Apple
  GPUs from upstream llama.cpp, ahead of its release in the version we use.

The changes are about speed and sharing, not about what the model says:
accuracy comes from the model.

llama.cpp's MIT licence notice ships beside the engine, in
`THIRD-PARTY-NOTICES-engine.txt`.

## vLLM, on NVIDIA servers

`pip install "oragon[gpu]"` installs vLLM, and Oragon starts it as its model
server on NVIDIA cards. We use vLLM as it ships: we have not changed it, and
its speed on the GPU is vLLM's own. vLLM is licensed under Apache 2.0; its
licence comes with the package pip installs.

The Oragon engine stays in front of it, so your code does not change when you
move to a GPU: the same API, the same errors, the same limits.

## What Oragon adds on top

These are ours, and they work the same on both engines:

- **Scheduler.** Decides which requests run together, in how many lanes, so
  more lanes give more answers per second.
- **Bounded queue.** When every lane is busy, new work waits in a queue with
  limits. When the queue is full, a request is turned away at once with a
  `429` and was never started, so retrying is safe. See
  [many-requests.md](many-requests.md).
- **Shared-prompt cache.** A prompt many requests start with, such as a system
  prompt, is computed once and reused.
- **Enforced output.** JSON that matches your schema, exactly one of the
  labels you offered, or a cited answer from your documents. Otherwise a clear
  error. See [structured-output.md](structured-output.md).
- **Licensing.** Free and paid plans are checked inside the engine, so they
  work the same from Python or plain HTTP.
- **Sealed models.** Some Oragon models ship encrypted and open only inside
  the engine.

Plus the parts around them: an OpenAI-compatible server, typed errors,
document search with citations, speech to text, and the SDK itself.

## Questions

**Can I see your changes to llama.cpp?**
They are part of the engine, which is closed source. Auditors can review it
under a confidentiality agreement, as part of a paid contract. The Python
package and this repository are open (Apache 2.0). See
[LICENSING.md](../LICENSING.md).

**Is Oragon faster than vLLM on a GPU?**
No. On NVIDIA servers it is vLLM doing the work. What Oragon adds there is
everything around it: the queue, enforced output, typed errors, licensing and
one API across all your machines.
