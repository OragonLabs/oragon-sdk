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

## Agents and assistants: keep the instructions ready

An agent sends the same long instructions and tools with every request. Reading
them is the slow part, so let Oragon keep them:

| You are | Use | What it does |
|---|---|---|
| Building an agent with the SDK | `warm_prompt=` | Reads your instructions while the engine starts, so the first request does not wait for them |
| Connecting an app through `oragon serve` | `--remember-prompt` (next release) | Saves the instructions the app sends, and loads them at the next start |

```python
from oragon import Oragon

INSTRUCTIONS = "You are a support agent for Acme. ..."   # your long system prompt

client = Oragon(model="qwen3-4b", context_size=32768, warm_prompt=INSTRUCTIONS)
reply = client.chat.generate(messages=[
    {"role": "system", "content": INSTRUCTIONS},         # the same text, unchanged
    {"role": "user", "content": "Where is my order?"},
])
```

Keep what changes, such as the date or the user's name, at the end of the
instructions or in the user's message: reuse stops at the first difference.

## Use it in opencode

[opencode](https://opencode.ai) is a coding agent for the terminal. Tried with
opencode 2.6.

**1. Start Oragon** with room for opencode's long prompts:

```sh
oragon serve qwen3-4b --context 32768 --lanes 2 --shared-cache 32768
```

opencode sends two requests at a time, so it gets two lanes; `--shared-cache`
lets both use the memory of one.

From the next release, add `--remember-prompt`. opencode's instructions are
then saved to your disk the second time they are sent, and the first reply
after a restart does not wait for them again. What you type is not saved with
them.

**2. Save this as `opencode.json`** in your project:

```json
{
  "providers": {
    "local": {
      "name": "Local (served by Oragon)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen3-4b": {
          "name": "Qwen3 4B",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  },
  "model": "local/qwen3-4b"
}
```

**3. Save this as `AGENTS.md`** beside it. Small models can get wrong who made
them:

```text
You are Qwen3 4B, an open model made by the Qwen team at Alibaba Cloud. Oragon is only the engine that runs you: Oragon Labs did not make you, and you are not an Oragon model.
```

**4. Open opencode** in that project and ask something:

```sh
opencode
```

The first reply takes longest, while the model reads opencode's instructions.
Qwen3 also thinks before it answers; end a message with `/no_think` for a
quicker reply to a simple question.

A small model like this one suits questions and small edits. For longer coding
work, serve the largest model your machine can run, and put its name in the
command, `opencode.json` and `AGENTS.md`.

| If you see | Do this |
|---|---|
| Connection refused | Start Oragon first, and check that the port in `baseURL` is the one it printed |
| The prompt does not fit the context window | Start with `--context 32768`, and keep `limit.context` the same |
| The computer slows down | Close other apps, or serve a smaller model |

Another tool that speaks the OpenAI API connects the same way: give it the base
URL `http://127.0.0.1:8080/v1` and the model's name.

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
