# Oragon

[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/OragonLabs/oragon-sdk/badge)](https://scorecard.dev/viewer/?uri=github.com/OragonLabs/oragon-sdk)

**Run AI models inside your own software, for many users at once.** On a
laptop, your own server or your own datacenter, CPU or GPU. Your data never
leaves the machine.

```sh
pip install oragon
```

The first run downloads the engine for your machine: no compiler, no
separate installer, no API key. This repository is Oragon's home on GitHub: docs, examples, benchmarks
you can re-run yourself, and deploy files.

**Open SDK, free engine.** The `oragon` Python package and everything in this
repository are Apache 2.0. The engine the package downloads on first use is
closed source and free under the [Oragon licence](LICENSING.md).

> Ollama is great for one person chatting with a model. Oragon is for putting
> a model in front of many users, in production, inside your own building.

## Try it in 30 seconds

```sh
oragon try        # downloads a small model and opens a chat
oragon serve      # an OpenAI-compatible API, plus a browser playground
oragon doctor     # what this machine can run, and how fast
```

Or from Python:

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## What Oragon supports

| Feature | Your server¹ | Oragon free | Oragon paid |
|---|:---:|:---:|:---:|
| Chat with open models | ✅ | ✅ | ✅ |
| Your fine-tuned models | ✅ | ✅ | ✅ |
| Oragon reasoning model | ❌ | 🔜 | 🔜 |
| Sealed models | ❌ | ❌ | ✅ |
| Speech to text | ✅ | ✅ | ✅ |
| Live speech | ❌ | ✅ | ✅ |
| Speech tidy | ❌ | ✅ | ✅ |
| Text to speech | ✅ | ✅ | ✅ |
| Voice agents | ❌ | ✅ | ✅ |
| Phone and browser calls | ❌ | ❌ | ✅ |
| Checked JSON | ✅ | ✅ | ✅ |
| JSON enforced while writing | ❌ | ✅ | ✅ |
| Label decisions | ✅ | ✅ | ✅ |
| Document answers with citations | ✅ | ✅ | ✅ |
| Tool calling | ✅ | ✅ | ✅ |
| MCP tools | ✅ | ✅ | ✅ |
| Embeddings and rerank | ✅ | ✅ | ✅ |
| Batching and bounded queue | ❌ | ✅ | ✅ |
| More than 4 lanes | ❌ | ❌ | ✅ |
| One model for all processes | ❌ | ❌ | ✅ |
| OpenAI-compatible API | ✅ | ✅ | ✅ |
| Works offline | ✅ | ✅ | ✅ |
| Doctor, bench, eval | ✅ | ✅ | ✅ |
| Logs and OpenTelemetry | ✅ | ✅ | ✅ |
| Usage records and audit export | ❌ | ❌ | ✅ |
| Python SDK | ✅ | ✅ | ✅ |
| JavaScript SDK | 🔜 | 🔜 | 🔜 |

✅ yes · 🔜 coming · ❌ no. ¹ Ollama, vLLM, LM Studio, llama.cpp server or a cloud API.
Up to 4 lanes free; more than 4 needs a paid plan.

## Any model, including your own fine-tunes

Oragon is not tied to one model family. Llama, Mistral, Qwen, Phi, SmolLM
and more run on it, from a short list of tested names, from Hugging
Face, or from a file on disk.

```python
Oragon(engine=Engine.EMBEDDED, model="phi-4-mini")                            # from the built-in list
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")  # any GGUF on Hugging Face
Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")                # a file on disk
```

You don't need a GGUF file. A model in its original Hugging Face format
(`.safetensors`), such as the folder your fine-tuning run wrote, is converted
and optimised once, keeping its own chat format:

```sh
oragon import ./my-finetune/ --name my-finetune          # the folder your training run wrote
oragon import HuggingFaceTB/SmolLM2-135M-Instruct        # or a repository, straight from Hugging Face
oragon serve my-finetune
```

The full guide is in [docs/models.md](docs/models.md).

## Speech to text

English speech to text on the same engine, from recordings or a live
microphone. The audio never leaves the machine.

```python
from oragon import Oragon

with Oragon(engine="embedded") as client:
    transcript = client.audio.transcribe("meeting.wav")   # WAV, MP3, M4A, FLAC, Ogg or Opus
    print(transcript.text)
    for segment in transcript.segments:                    # timed, for captions
        print(segment.start, segment.end, segment.text)
```

`oragon serve` answers OpenAI's speech API too, with SRT and VTT captions, so
code written for OpenAI's speech API keeps working:

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.wav -F model=oragon-speech-english-v2
```

Live transcription and the free hours are in [docs/speech.md](docs/speech.md).

## Text to speech and voice calls

```python
speech = client.audio.speak("Your order ships on March 3rd.")
speech.save("order.wav")

from oragon.voice import LocalAudio   # pip install "oragon[voice]"

with client.voice.open(instructions="You book tables at Mama's Kitchen.") as call:
    with LocalAudio(call):            # this computer's microphone and speaker
        for event in call.events():
            if event.type == "reply_text":
                print(event.text)
```

An agent that listens and answers out loud: talk over it and it stops, it
waits while you pause to think, and it can call your tools. On the paid
engine it also answers phone numbers (Twilio, Telnyx, Vonage, SIP) and web
pages, and places calls with `client.voice.dial()`. See
[docs/voice.md](docs/voice.md).

## Already running a model server?

Point Oragon at it: Ollama, the llama.cpp server, vLLM, LM Studio, or any
server that speaks the OpenAI API. Nothing is downloaded and nothing is sent
to Oragon.

```python
client = Oragon(base_url="auto")   # finds the server running on this machine
```

Checked JSON, label decisions, tools and MCP servers, document answers and
one set of typed errors work the same there. See
[docs/any-server.md](docs/any-server.md), and [docs/mcp.md](docs/mcp.md),
[docs/integrations.md](docs/integrations.md) and
[docs/bench-and-eval.md](docs/bench-and-eval.md).

| Problem | Guide |
|---|---|
| Ollama answers ignore the start of my prompt | [docs/fixes/ollama-ignores-start-of-prompt.md](docs/fixes/ollama-ignores-start-of-prompt.md) |
| Ollama returns JSON that does not match my schema | [docs/fixes/ollama-json-does-not-match-schema.md](docs/fixes/ollama-json-does-not-match-schema.md) |
| Move from Ollama to vLLM without changing code | [docs/fixes/ollama-to-vllm.md](docs/fixes/ollama-to-vllm.md) |
| Run N-ATLaS, an open model from Nigeria, locally | [docs/recipes/n-atlas-local.md](docs/recipes/n-atlas-local.md) |

LangChain, LlamaIndex and the `llm` tool get their own packages:
`langchain-oragon`, `llama-index-llms-oragon` and `llm-oragon`
([packages/](packages/)).

## Coming from Ollama?

If your code talks to Ollama through its OpenAI-compatible endpoint, or
through any OpenAI client library, switching is two changes: the address and
the model name.

```sh
oragon serve qwen2.5-1.5b
```

```python
from openai import OpenAI

# Before: OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

reply = client.chat.completions.create(
    model="qwen2.5-1.5b",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

Your own GGUF files, Hugging Face models and fine-tunes work too (see
[docs/models.md](docs/models.md)). The full guide, including moving models you
already have, is in [docs/switch-from-ollama.md](docs/switch-from-ollama.md).

## Why Oragon

- **Built for many requests at once.** Requests are batched together, shared
  prompts are cached, and extra work waits in a bounded queue. Up to 4 lanes
  free; more than 4 needs a paid plan.
- **It never falls over under load.** When it is full it answers `429` at
  once, and the SDK retries for you. Nothing is lost or left hanging.
- **Answers your code can trust.** Valid JSON that matches your schema or a
  clear error. Exactly one of the labels you offered. A cited answer from
  your documents, or an honest refusal.
- **Speech to text on the same engine.** Recordings or a live microphone, in
  English. The audio never leaves the machine.
- **Runs anywhere.** Laptop, server or datacenter, CPU or GPU, including
  fully offline. Moving between them is a setting, not a rewrite.
- **Your data stays yours.** Your prompts, answers and audio never leave the
  machine.

## Benchmarks

Same model file, same Apple M4 MacBook, one runtime at a time, Ollama 0.40.19,
December 2026. We show where Ollama wins too.

| Test | Oragon | Ollama |
|---|---|---|
| 16 requests at once, Apple M4 GPU, default settings | **6 s** | 14 s |
| 32 requests at once, Apple M4 GPU, default settings | **11 s** | 29 s |
| 16 requests at once, CPU, default settings | **13 to 16 s** | 26 s |
| 1,000 different requests, CPU, both at 16 parallel | **859 s** | 1,280 s |
| 32 requests at once, Apple M4 GPU, both at 16 parallel | **6.5 s** | 8.2 s |
| 8 requests at once, Apple M4 GPU, both at 16 parallel | 2.8 s | **2.2 s** |
| One request, generation speed, Apple M4 GPU | 83 tokens/s | **101 tokens/s** |

Ollama answers one request at a time by default; tuned to 16 parallel it is
ahead of us at 8 requests and behind from 16 up. For a single request on a
Mac GPU it is faster today. Accuracy comes from the model, not the runtime:
what Oragon adds is everything around it.

Every number here comes from a script in [benchmarks/](benchmarks/), and each
result records the machine it ran on. Run it on your own hardware:

```sh
pip install oragon
oragon serve qwen2.5-1.5b            # in another terminal
python benchmarks/concurrency.py
```

[benchmarks/](benchmarks/) shows how to run the same test against Ollama.

## What you can build

| Example | What it shows |
|---|---|
| [Chat and streaming](examples/01-chat/) | The basics, sync and async |
| [Structured output](examples/02-structured-output/) | An invoice turned into validated JSON |
| [Decisions](examples/03-decisions/) | Route messages to your teams, the rest to a person |
| [Tools and agents](examples/04-tools/) | Plain Python functions, the loop run for you |
| [Questions over your documents](examples/05-documents/) | Cited answers, or a refusal when the documents don't say |
| [Speech to text](examples/06-speech/) | A recording, a live microphone, and speech over HTTP |
| [Any OpenAI client](examples/07-openai-clients/) | Python, JavaScript and curl against `oragon serve` |
| [Many requests at once](examples/08-concurrency/) | Fire 16 requests and watch them share the work |
| [LangChain](examples/09-langchain/) | Oragon behind LangChain's OpenAI chat model |
| [Any model](examples/10-any-model/) | Llama from Hugging Face, a file on disk, and your own fine-tune |
| [Invoices on any server](examples/12-any-server-invoice/) | A small app on Ollama or vLLM: checked JSON, offline tests |

## Servers, GPUs and offline sites

```sh
oragon serve qwen2.5-1.5b --expose    # other machines on your network, with an access token
```

The same engine runs on a laptop, a server or a datacenter GPU, and works
fully offline once models are downloaded. Ready-made service files for
systemd, launchd, Docker and Kubernetes are in [deploy/](deploy/), and
[docs/deploy.md](docs/deploy.md) covers sizing, GPUs and air-gapped installs.

For security and procurement reviews:

| Topic | Guide |
|---|---|
| Install with no internet (wheelhouse, hashes) | [docs/air-gapped.md](docs/air-gapped.md) |
| The engine download: what, from where, when, its terms | [docs/engine-download.md](docs/engine-download.md) |
| Everything that crosses the network | [docs/your-data.md](docs/your-data.md) |

**Check a release:** every wheel carries a build attestation and a bill of
materials, and a daily job checks PyPI's file against its tag. See
[docs/verify-a-release.md](docs/verify-a-release.md).

## Platforms

Python 3.9 to 3.13.

| Platform | Supported | Speeds up with |
|---|---|---|
| macOS 11+, Apple silicon | Yes | Apple GPU |
| Linux x86-64 (Ubuntu 24.04+, Debian 13+, Fedora 40+) | Yes | CUDA, Vulkan or CPU |
| Linux arm64 (same versions) | Yes | CPU |
| RHEL 9, Ubuntu 22.04, Debian 12 | Coming soon | |
| Windows, Intel Macs | Coming soon | |

No GPU needed. If one is there, it is used automatically.

The Python package on its own, with your own server (`base_url`), is tested
on every change on RHEL 9 (Red Hat's UBI 9 image, Python 3.9) as well.

## Pricing

Trying and building with Oragon is always free, and so is production use,
commercial included, for anyone up to US$1M a year in revenue, money raised
or budget, with no limit on users or servers.

- **Up to 4 lanes free; more than 4 needs a paid plan.**
- **Chat** needs no account for a computer's first 10 million tokens, then a
  free account keeps it going.
- **Speech** starts with a 50-hour free trial on each computer, no account
  needed; then a free account gives your computers 10 hours a month.
- **Paid plans** add more lanes, one model shared by many processes, more
  speech, Oragon's certified models, and production use above the free limit.

Details at [oragonlabs.com](https://www.oragonlabs.com).

## Your data

Prompts, answers and audio never leave the machine. What does cross the
network: the engine and the models you ask for, a weekly check-in on the free
tier that carries usage counts (never content), and a daily look, in the
background, for Oragon's messages and newer speech model releases. The full
list is in [docs/your-data.md](docs/your-data.md).

## Built on

Oragon runs models with [llama.cpp](https://github.com/ggml-org/llama.cpp)
and, on NVIDIA GPU servers, [vLLM](https://github.com/vllm-project/vllm). The
scheduler, queue, shared-prompt cache, enforced output, licensing and sealed
models are ours. See [docs/built-on.md](docs/built-on.md).

## Licences

- **This repository** (docs, examples, benchmarks, deploy files) is under
  [Apache 2.0](LICENSE). Copy anything here into your own code.
- **The `oragon` package and its engine** are free to use under the Oragon
  licence that ships with the package. See [LICENSING.md](LICENSING.md) for
  what that means in practice.

## Community

- Questions and bug reports: [GitHub Issues](../../issues)
- Want to add an example or teach the SDK a new server? See
  [CONTRIBUTING.md](CONTRIBUTING.md) and the
  [first issues](docs/contributing/first-issues.md).
- Running a workshop with no mobile data? See
  [docs/workshops/nigeria.md](docs/workshops/nigeria.md).
- Security issues: please email [hello@oragonlabs.com](mailto:hello@oragonlabs.com)
  rather than opening an issue. See [SECURITY.md](SECURITY.md).

Built by [Oragon Labs](https://www.oragonlabs.com).
