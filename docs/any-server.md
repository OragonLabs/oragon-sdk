# Use Oragon with the server you already run

The `oragon` package works with any server that speaks the OpenAI API:
Ollama, the llama.cpp server, vLLM, LM Studio, SGLang, LocalAI, Jan,
Docker Model Runner, or a cloud API. Nothing is downloaded and nothing is sent to Oragon.

```python
from oragon import Oragon, user

client = Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")  # Ollama
client = Oragon(base_url="auto")                                            # whatever is running here

reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## What you get on any server

| Feature | What it does |
|---|---|
| Finds the server | `base_url="auto"` checks the usual local ports; `oragon doctor` lists every server, its models and what each can do |
| One shape for every reply | Reasoning text always in `message.reasoning`, tool calls always in `tool_calls`, even when a model writes them as text |
| Checked JSON | `response_schema=` (a JSON Schema or a Pydantic class) gives valid data or `ExtractionError`, never half-valid data |
| Label decisions | `response_format={"type": "choice", ...}` gives exactly one of your labels |
| Tools | `client.chat.act(...)` runs your Python functions and MCP servers until the model answers |
| No silent cuts | Input too long for the model raises `ContextOverflowError` (or `overflow="slide"` drops the oldest turns); a server that cut the input anyway is named in a warning |
| One set of errors | `EngineBusyError`, `ContextOverflowError`, `ModelNotFoundError`, `ServerNotRunningError` and more, each with `retryable` and `retry_after` |
| Speech, embeddings, rerank | `client.audio.transcribe(...)`, `client.embeddings.create(...)`, `client.embeddings.rerank(...)` where the server has the route |
| Testing | `oragon eval` and `oragon bench` against any endpoint |

The SDK adds about 0.1 ms to each request: 0.09 ms at the median against a
0.33 ms raw HTTP call, on an Apple M4 in December 2026. Measure it on your
machine with `python benchmarks/sdk_overhead.py`.

## What only Oragon's engine adds

| | Another server | Oragon's engine |
|---|---|---|
| JSON output | Checked after the model writes, asked again once | Enforced while the model writes: invalid output cannot be produced |
| When busy | Whatever the server does (Ollama: queues 512, then answers 503) | A bounded queue and a busy answer that is safe to retry |
| Many requests at once | Depends on the server's settings | Batched, with shared prompts computed once |
| Live speech | Not available | On the same engine |
| Sealed models and licences | Not available | For vendors shipping to their customers |

`client.capabilities` says which of these the server in front of you has:

```python
print(client.capabilities.lacks())
# ['forced tool choice (the SDK asks and checks instead)',
#  'reporting its context size (input may be cut without warning)',
#  'output enforced while the model writes', 'a bounded queue that answers busy']
```

To compare on your own hardware, run `oragon bench --base-url auto --compare <engine address>`.

## Text to speech

```python
client = Oragon(base_url="http://localhost:8880")      # a Kokoro server, for example
speech = client.audio.speak("Your order is on its way.", voice="af_heart")
speech.save("order.wav")
```

Works on any server with `/v1/audio/speech`. `speak_stream()` gives audio as it
is made; `voices()` lists voices where the server says.

## Picking the server without code changes

Set `ORAGON_SERVER_URL` to an address, or `auto`, and `Oragon()` uses it. Code
that passes `base_url=` or `engine=` is never redirected. Discovery also follows
`OLLAMA_HOST` and finds Foundry Local, whose port changes each start.

## Fallback servers

```python
client = Oragon(base_url="http://gpu-box:8000/v1", fallback_urls=["http://localhost:11434/v1"])
```

Off unless you pass it. A request moves on when a server is down, stays busy
or fails with a 5xx, never when it rejected the request. Every switch is a
logged warning. Fallbacks should serve the same model names.

## Use it from any tool: `oragon proxy`

```sh
oragon proxy --upstream auto            # then point VS Code, opencode or Continue at http://127.0.0.1:11500/v1
```

Every tool then gets one reasoning field, real tool calls, input too long
refused before it is sent, and "busy" with a time to retry. Without
`--auth-token` it listens on this machine only and refuses web pages and other
host names (HTTP 403); set `--auth-token` to accept them.

## Notes per server

| Server | Usual address | Worth knowing |
|---|---|---|
| Ollama | `http://localhost:11434/v1` | Ignores `tool_choice` (the SDK asks and checks instead). Its context size depends on GPU memory and cannot be set through this API; longer input is cut from the start |
| llama.cpp server | `http://localhost:8080/v1` | Reports its context size, so input too long is caught before it is sent. Tool calls need the server started with `--jinja` |
| LM Studio | `http://localhost:1234/v1` | Structured output often fails on models under 7B |
| vLLM | `http://localhost:8000/v1` | Tool calls need the server started with tool-calling options |
| SGLang | `http://localhost:30000/v1` | |
| mistral.rs | `http://localhost:1234/v1` | Shares LM Studio’s default port. Use `mistralrs serve -m MODEL -p 1235` to run both |
| MLX server (`mlx_lm.server`) | `http://localhost:8080/v1` | For Apple silicon. Shares the llama.cpp server's default port; use `--port 8081` to run both. Ignores JSON schemas and `tool_choice` (the SDK asks and checks instead) |
| LocalAI | `http://localhost:8080/v1` | Listens on every network interface with no password by default |
| Jan | `http://localhost:1337/v1` | |
| Docker Model Runner | `http://localhost:12434/engines/v1` | |
| Kokoro-FastAPI | `http://localhost:8880/v1` | Text to speech only |
| Foundry Local | found automatically | Its port changes each start |
| Anthropic | `https://api.anthropic.com` | The SDK translates its API; set `settings={"max_tokens": N}`. Prompts go to that cloud |
| A cloud API | its address, with `api_key=` | Your prompts go to that cloud |

Inside a container, `localhost` is the container: use `host.docker.internal`.

A server not on this list works too; its features are checked when first
used. To teach the SDK about a runtime, see [runtimes.md](runtimes.md).

Common problems, step by step: [fixes/](fixes/).
