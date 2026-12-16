# Use Oragon from other frameworks

Each adapter points a framework at Oragon's engine or at any server that
speaks the OpenAI API. Give it `base_url` (or `"auto"` to use the first server
running on this machine) and, if you like, `model`.

| Framework | Gives you | Install |
|---|---|---|
| LangChain | `OragonChatModel` (chat, tools, streaming), `OragonChat` (text in, text out) | `pip install "oragon[langchain]"` |
| Pydantic AI | `model()`, `provider()` | `pip install "oragon[pydantic-ai]"` |
| LlamaIndex | `OragonLLM` | `pip install "oragon[llama-index]"` |
| Cactus, in this process | `CactusChat` (tool calls and checked JSON) | `pip install "oragon[cactus]"` |
| The `llm` command-line tool | Every local server's models, as `runtime/model` | `pip install "oragon[llm]"` |

Each adapter also has a package of its own, under the name its framework's
users search for, with the same classes: `langchain-oragon`
(`from langchain_oragon import ChatOragon`), `llama-index-llms-oragon`
(`from llama_index.llms.oragon import OragonLLM`) and `llm-oragon`
(`llm install llm-oragon`). Their sources are in [packages/](../packages/).

```python
from oragon.integrations.langchain import OragonChatModel

chat = OragonChatModel(base_url="auto")
print(chat.invoke("Name one primary color.").content)
```

LangChain, LlamaIndex and the `llm` tool go through Oragon's client, so they
get the same typed errors, checked JSON and tool-call cleanup, and appear in
`oragon stats`. Pydantic AI uses its own client, pointed at the server found.

With the `llm` tool installed, `llm models` lists the models of every server
Oragon finds; `ORAGON_LLM_DISCOVER=0` turns that off.

## More from the SDK

| Want | See |
|---|---|
| Tracing into your own tools | `ORAGON_OTEL=1` with `pip install "oragon[otel]"`: one OpenTelemetry span per request, with model, token counts and duration |
| Usage on this machine | `oragon stats`, grouped by server |
| Better tables from documents | `pip install "oragon[docling]"` (Python 3.10 and newer) |

Cactus sends anonymous usage counts by default; Oragon turns them off unless
you pass `telemetry=True`.

## Your own logs

Each request is one record on the `oragon.requests` logger (no prompts or
answers); attach a handler to see it. `oragon.set_request_filter(fn)` drops or
masks fields in that record and in the JSONL log. `ORAGON_OTEL_SEMCONV` picks
the OpenTelemetry naming version.
