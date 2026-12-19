# Oragon

[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/OragonLabs/oragon-sdk/badge)](https://scorecard.dev/viewer/?uri=github.com/OragonLabs/oragon-sdk)

**Private voice agents and AI your code can trust, inside your own
software.** Laptop, server or datacenter, CPU or GPU, for many users at once.
With Oragon's engine, your data never leaves the machine.

**Docs:** [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs)

```sh
pip install oragon
```

![A Python script streams a chat answer word by word from a local model](docs/media/chat.gif)

## Try it

```sh
oragon try        # a small model, a chat
oragon serve      # an OpenAI-compatible API and a browser playground
oragon doctor     # what this machine can run
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## Speech and voice

Private voice agents on your own hardware: speech to text, text to speech
and voice calls in one install. On your own machine, the audio never leaves it.

```python
transcript = client.audio.transcribe("meeting.wav")   # WAV, MP3, M4A, FLAC, Ogg or Opus
print(transcript.text)
```

![A WAV file becomes text with timed segments](docs/media/transcribe.gif)

Text to speech and voice calls:

```python
client.audio.speak("Your order ships on March 3rd.").save("order.wav")

from oragon.voice import LocalAudio   # pip install "oragon[voice]"

with client.voice.open(instructions="You book tables at Mama's Kitchen.") as call:
    with LocalAudio(call):            # this computer's microphone and speaker
        for event in call.events():
            if event.type == "reply_text":
                print(event.text)
```

![client.audio.speak turns a sentence into a WAV file](docs/media/speak.gif)
![A voice call as its event stream: the caller's words, then the spoken reply's text](docs/media/voice-call.gif)

Guides: [speech](docs/speech.md), [voice](docs/voice.md),
[phone calls](docs/phone-calls.md), [browser calls](docs/browser-calls.md).

## Answers your code can trust

| You ask for | You get |
|---|---|
| `response_schema=` | Data that matches the schema, or `ExtractionError` |
| `response_format={"type": "choice", ...}` | Exactly one of your labels, or `matched=False` |
| `DocumentQA(...).ask()` | A cited answer, or `refused=True` |

![An invoice sentence comes back as JSON that matches the schema](docs/media/structured.gif)
![Four support messages each get one team label, and an off-topic one goes to a person](docs/media/decide.gif)
![A handbook question gets a cited answer, and a question it does not cover is refused](docs/media/documents.gif)

Guides: [structured output](docs/structured-output.md),
[documents](docs/documents.md).

## What you get

| | Your server¹ | Oragon free | Oragon paid |
|---|:---:|:---:|:---:|
| Chat, streaming, tool calling | ✅ | ✅ | ✅ |
| Open models and your fine-tunes | ✅ | ✅ | ✅ |
| Checked JSON, label decisions | ✅ | ✅ | ✅ |
| JSON enforced while writing | ✅² | ✅ | ✅ |
| Document answers with citations | ✅ | ✅ | ✅ |
| Embeddings, rerank | ✅ | ✅ | ✅ |
| MCP tools | ✅ | ✅ | ✅ |
| Speech to text | ✅ | ✅ | ✅ |
| Live speech, speech tidy | ❌ | ✅ | ✅ |
| Text to speech | ✅ | ✅ | ✅ |
| Voice agents | ❌ | ✅ | ✅ |
| Phone and browser calls | ❌ | ❌ | ✅ |
| Many requests at once | ✅³ | ✅ | ✅ |
| Turns away work it cannot start in time, with a retryable "busy" | ❌ | ✅ | ✅ |
| More than 4 lanes | ✅³ | ❌ | ✅ |
| One model for all processes | ✅ | ❌ | ✅ |
| Sealed models | ❌ | ❌ | ✅ |
| Usage records, audit export | ❌ | ❌ | ✅ |
| OpenAI-compatible API | ✅ | ✅ | ✅ |
| Fully offline | ✅ | ⚠️⁴ | ✅ |
| `doctor`, `bench`, `eval`, OpenTelemetry | ✅ | ✅ | ✅ |

¹ Ollama, vLLM, LM Studio, the llama.cpp server or a cloud API, through `base_url`.
² When the server takes JSON schemas, as Ollama, the llama.cpp server, vLLM,
LM Studio and OpenAI do. The SDK checks the output either way.
³ In the server's own way: vLLM batches; the llama.cpp server and Ollama run
parallel slots.
⁴ Free chat and speech check in about once a week and work offline in
between, and speech needs the internet to start. Fully offline needs a paid
licence.

Up to 4 lanes free; more than 4 needs a paid plan.

## How it fits

```mermaid
flowchart LR
    subgraph machine["Your laptop, server or datacenter"]
        app(["Your app"]) --> sdk["Oragon SDK<br/>Python, open source"]
        clients(["Any OpenAI client<br/>curl, JavaScript, LangChain"]) -->|"oragon serve"| engine
        sdk --> engine["Oragon engine<br/>free, closed source"]
        engine --> models[("Models on your disk<br/>chat, speech, voice")]
    end
    sdk -.->|"base_url"| other["Your model server<br/>Ollama, vLLM, LM Studio,<br/>llama.cpp server or<br/>a cloud API"]
```

The SDK and this repository are Apache 2.0. The engine downloads on first
use: no compiler, no API key. It is free under the [Oragon licence](LICENSING.md).

## Many requests at once

```mermaid
flowchart LR
    requests(["Requests"]) --> lanes["Lanes<br/>run side by side, batched"]
    lanes -->|"all lanes busy"| queue["Bounded queue<br/>waits its turn"]
    queue -->|"queue full"| busy["429 at once<br/>the SDK retries"]
```

Nothing is lost or left hanging. Up to 4 lanes free; more than 4 needs a paid
plan. See [docs/many-requests.md](docs/many-requests.md).

![Oragon with 4 lanes and Ollama with 16 and 4 parallel on an Apple M4, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](docs/media/benchmark-vs-ollama.svg)

Same model file, one runtime at a time, each with its best documented
settings. Each is ahead in some tests; every number and setting is in
[benchmarks/](benchmarks/README.md#scenarios).

![Answer quality on the same model files: tool calls right out of 115 for six small models, and, for four of them, document questions refused when the passage lacks the answer and answered right when it has it, out of 100](docs/media/quality-vs-ollama.svg)

Same model files, temperature 0, measured with the next release's engine.
Oragon gets more tool calls right on 5 of 6 small models, and with its answer
checker it refuses more questions the documents cannot answer on all 4;
Ollama answers more of the ones they can on 2 of 4. Method and every case:
[benchmarks/](benchmarks/README.md#answer-quality).

![python -m oragon bench measures a running server at 1, 2, 4 and 8 requests at once](docs/media/bench.gif)

Every number we publish comes from a script in [benchmarks/](benchmarks/),
with the machine it ran on. Run them on yours.

## Any model, including your own

```python
Oragon(engine=Engine.EMBEDDED, model="phi-4-mini")                            # the built-in list
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")  # any GGUF on Hugging Face
Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")                # a file on disk
```

```sh
oragon import ./my-finetune/ --name my-finetune   # your training run's folder, converted once
oragon serve my-finetune
```

See [docs/models.md](docs/models.md).

## Already running a model server?

Point Oragon at it. Nothing is downloaded and nothing is sent to Oragon.

```python
client = Oragon(base_url="auto")   # finds the server running on this machine
```

Coming from Ollama with an OpenAI client? Change the address and the model name:

```diff
- client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
+ client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
```

Guides: [any server](docs/any-server.md),
[switch from Ollama](docs/switch-from-ollama.md), [MCP](docs/mcp.md),
[integrations](docs/integrations.md), [bench and eval](docs/bench-and-eval.md).

## Examples

| | |
|---|---|
| [Chat and streaming](examples/01-chat/) | [Structured output](examples/02-structured-output/) |
| [Decisions](examples/03-decisions/) | [Tools and agents](examples/04-tools/) |
| [Questions over your documents](examples/05-documents/) | [Speech to text](examples/06-speech/) |
| [Any OpenAI client](examples/07-openai-clients/) | [Many requests at once](examples/08-concurrency/) |
| [LangChain](examples/09-langchain/) | [Any model](examples/10-any-model/) |
| [Invoices on any server](examples/12-any-server-invoice/) | [Voice](examples/13-voice/) |

## Platforms

| | GPU | CPU |
|---|:---:|:---:|
| macOS 11+, Apple silicon (speech and voice: macOS 14+) | ✅ Apple GPU | ✅ |
| Linux x86-64 (Ubuntu 24.04+, Debian 13+, Fedora 40+) | ✅ CUDA, Vulkan | ✅ |
| Linux arm64 (same versions) | ❌ | ✅ |

Python 3.9 to 3.13. No GPU needed; one is used when it is there. Servers,
Docker, Kubernetes and offline sites: [docs/deploy.md](docs/deploy.md) and
[deploy/](deploy/).

## Learn more

| | |
|---|---|
| Documentation | [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs) |
| Pricing | [oragonlabs.com](https://www.oragonlabs.com), [FAQ](docs/faq.md) |
| Your data | [docs/your-data.md](docs/your-data.md) |
| Install with no internet | [docs/air-gapped.md](docs/air-gapped.md) |
| The engine download | [docs/engine-download.md](docs/engine-download.md) |
| Check a release | [docs/verify-a-release.md](docs/verify-a-release.md) |
| Built on llama.cpp and vLLM | [docs/built-on.md](docs/built-on.md) |
| Licences | [LICENSE](LICENSE) (Apache 2.0), [LICENSING.md](LICENSING.md) |
| Questions and bugs | [GitHub Issues](../../issues) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md), [first issues](docs/contributing/first-issues.md) |
| Workshops with no mobile data | [docs/workshops/nigeria.md](docs/workshops/nigeria.md) |
| Security issues | [hello@oragonlabs.com](mailto:hello@oragonlabs.com), [SECURITY.md](SECURITY.md) |

Free in production, commercial included, up to US$1M a year in revenue,
money raised or budget, with no limit on users or servers.

Built by [Oragon Labs](https://www.oragonlabs.com).
