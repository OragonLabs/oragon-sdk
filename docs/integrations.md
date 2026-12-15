# Use Oragon from other frameworks

Each adapter points a framework at Oragon's engine or at any server that
speaks the OpenAI API. Give it `base_url` (or `"auto"` to use the first server
running on this machine) and, if you like, `model`.

| Framework | Gives you | Install |
|---|---|---|
| LangChain | `OragonChatModel` (chat, tools, streaming), `OragonChat` (text in, text out) | `pip install "oragon[langchain]"` |
| Pydantic AI | `model()`, `provider()` | `pip install "oragon[pydantic-ai]"` |
| LlamaIndex | `OragonLLM` | `pip install "oragon[llama-index]"` |
| The `llm` command-line tool | Every local server's models, as `runtime/model` | `pip install "oragon[llm]"` |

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
