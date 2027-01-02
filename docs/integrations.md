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

## Use it in opencode

[opencode](https://opencode.ai) is a coding agent for the terminal. Tried with
opencode 2.6.

**1. Start Oragon** with room for opencode's long prompts:

```sh
oragon serve qwen3-4b --context 32768 --lanes 2 --shared-cache 32768
```

opencode sends two requests at a time, so it gets two lanes; `--shared-cache`
lets both use the memory of one.

From Oragon 0.1.16, add `--remember-prompt`. opencode's instructions are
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

Building your own agent instead? See
[make your agent answer sooner](../README.md#make-your-agent-answer-sooner).

## Use it in Hermes Agent

[Hermes Agent](https://hermes-agent.nousresearch.com) is an open-source agent
from Nous Research: it reads and writes files, runs terminal commands and
keeps memory. Oragon runs the model it thinks with, on your machine. Tried
with Hermes Agent 0.19.

**1. Install both:**

```sh
pip install oragon hermes-agent
```

**2. Start Oragon with a 64K window.** Hermes refuses a model with less:

```sh
oragon serve qwen3-instruct-4b --context 65536 --shared-cache 65536 --profile memory
```

`qwen3-instruct-4b` is Qwen3-4B-Instruct-2507: accurate, reliable at tool
calls, and its window goes up to 262K tokens. The first run downloads it
(2.5 GB). `--profile memory` halves the memory the window takes; leave it out
on a machine with 24 GB or more.

| Setting | Memory in all |
|---|---|
| With `--profile memory` | about 7.5 GB |
| Without | about 12.5 GB |

**3. Point Hermes at Oragon** in `~/.hermes/config.yaml`:

```yaml
model:
  provider: custom
  default: qwen3-instruct-4b
  base_url: http://127.0.0.1:8080/v1
  api_key: unused
```

Any key works while Oragon listens only on this machine. If you start Oragon
with `--auth-token`, put that token here.

**4. Run it:**

```sh
hermes                                          # interactive
hermes -z "How many lines are in notes.txt?"    # one task, then exit
hermes -t file,terminal -z "..."                # only the tools this task needs
```

What we tested, on an Apple M4 with 16 GB and a real 64K window:

| Task | Result | Time |
|---|---|---|
| Read a file and report a word in it | Correct | 13 s |
| Count a file's lines in the terminal and write the count to a new file | Correct | 13 s |
| The same file question with all 27 Hermes tools loaded | Correct | 52 s |

Tool calls, tool results, streaming and multi-step tasks all work with no
changes. Later turns start faster, because the part of Hermes' long prompt
already read is not read again.

| If you see | Do this |
|---|---|
| Hermes says the context window is too small | Start Oragon with `--context 65536` |
| Slow turns | Load fewer tools: all 27 add about 12K tokens to every turn, `-t file,terminal` keeps them short |
| 404s for `/api/tags` and similar at start-up | Normal: Hermes checks addresses other servers use, then moves on |

Smaller models usually fail at multi-step tool use: they guess file paths or
copy tool output instead of reading it. Use 4B and up for agent work.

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
