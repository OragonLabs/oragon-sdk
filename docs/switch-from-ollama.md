# Switch from Ollama in 5 minutes

Oragon serves the OpenAI API. If your code talks to Ollama through Ollama's
OpenAI-compatible endpoint (`/v1`), or through any OpenAI client library,
switching is two changes: the address and the model name.

## 1. Install and start

```sh
pip install oragon
oragon serve qwen2.5-1.5b
```

The first start downloads the model, checks it and keeps it for next time.
The API is at `http://127.0.0.1:8080/v1`, and a browser playground at
`http://127.0.0.1:8080/`.

## 2. Point your code at it

```python
from openai import OpenAI

# Before: OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

reply = client.chat.completions.create(
    model="qwen2.5-1.5b",                      # was "qwen2.5:1.5b"
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

On this machine only, no token is needed and any `api_key` value works. To
serve other machines, see [Serving over HTTP](http-api.md).

## 3. Bring your models

| You have | Use with Oragon |
|---|---|
| A model from the catalog | its name: `oragon serve qwen2.5-1.5b` |
| A GGUF model on Hugging Face | the repository: `oragon serve Qwen/Qwen2.5-1.5B-Instruct-GGUF` |
| A `.gguf` file on disk | its path: `oragon serve ./models/my-model.gguf` |
| Your own fine-tune | `oragon import ./my-finetune/`, then use it by name |

## If you use the `ollama` Python or JavaScript library

Those libraries speak Ollama's own API, which Oragon does not serve. Move the
calls to an OpenAI client, which works with Oragon, Ollama and most other
servers:

| `ollama` library | OpenAI client |
|---|---|
| `ollama.chat(model=..., messages=...)` | `client.chat.completions.create(model=..., messages=...)` |
| `ollama.chat(..., stream=True)` | `client.chat.completions.create(..., stream=True)` |
| `ollama.embed(model=..., input=...)` | `client.embeddings.create(model=..., input=...)` |
| `ollama.list()` | `client.models.list()` |

Or use the Oragon Python SDK directly (`from oragon import Oragon`), which
adds typed errors, validated structured output and document search.

## What changes under load

| | Ollama default | Oragon |
|---|---|---|
| Requests generating at once | 1 (raise with `OLLAMA_NUM_PARALLEL`) | up to 16 lanes free, sized from the model's memory (next release; 4 before); more than 16 needs a paid plan |
| When it is full | requests wait, with no limit | a bounded queue; past it, an immediate `429` that clients retry |
| Shared system prompts | recomputed per request | computed once and shared |

Run [the benchmark](../benchmarks/) on your own machine to see the
difference for your workload.
