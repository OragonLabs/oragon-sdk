# Move from Ollama to vLLM without changing code

**Situation.** You built on Ollama on a laptop and now need a GPU server
with vLLM for more users. Both speak the OpenAI API, but they differ in ways
that break code quietly: vLLM rejects a forced `tool_choice` unless it was
started with tool options, puts reasoning text in another field, reports
truncation differently, and names models by their Hugging Face id.

## Write the code once

Use the `oragon` package and take the server's address from configuration:

```python
import os
from oragon import Oragon, user

client = Oragon(base_url=os.environ.get("LLM_URL", "auto"), model=os.environ.get("LLM_MODEL"))
reply = client.chat.generate(messages=[user("Summarise this ticket: ...")])
print(reply.choices[0].message.content)
```

| | On the laptop | On the server |
|---|---|---|
| `LLM_URL` | unset (`auto` finds Ollama) | `http://gpu-1:8000/v1` |
| `LLM_MODEL` | `qwen2.5:7b` | `Qwen/Qwen2.5-7B-Instruct` |

## What stays the same

| Behaviour | Ollama | vLLM | Your code sees |
|---|---|---|---|
| Reasoning text | `reasoning` or `<think>` tags | `reasoning_content` or `reasoning` | Always `message.reasoning` |
| Tool calls | Sometimes written as text by small models | Needs `--enable-auto-tool-choice` and a parser | Always `message.tool_calls` |
| Forced `tool_choice` | Ignored | Rejected without the tool options | Asked for and checked by the SDK |
| JSON output | `json_schema` | `json_schema` | Checked: valid data or `ExtractionError` |
| Input too long | Cut from the start, silently | Refused, or a short answer with `length` | `ContextOverflowError` before sending where the size is known |
| Server busy | 503 after 512 queued | Its own queue | `EngineBusyError` with `retry_after`, retried for you |
| Model missing | 404 | 404 | `ModelNotFoundError`, with how to get it |

## Check before you switch

```sh
oragon doctor --base-url http://gpu-1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
```

It lists what the server can and cannot do with that model. In code,
`client.capabilities.lacks()` says the same in plain words, so a missing
feature fails at start-up instead of under load.

Start vLLM with the options your code needs, for example:

```sh
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-auto-tool-choice --tool-call-parser hermes
```

## Compare them on your hardware

```sh
oragon bench --base-url http://localhost:11434/v1 --compare http://gpu-1:8000/v1
```

See [any-server.md](../any-server.md) for every server's notes, and
[bench-and-eval.md](../bench-and-eval.md) for the benchmark.
