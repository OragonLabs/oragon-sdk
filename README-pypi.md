# Oragon

**Production-grade inference engine for LLMs and voice.** Chat, tools, JSON and voice agents
for many users at once, on your own CPU or GPU. **2.2× Ollama's throughput on
CPU** at 16 concurrent users, same model file. Laptops, servers and
datacenters, one engine; your prompts, answers and audio never leave your
machines.

![Continuous batching](https://img.shields.io/badge/-Continuous%20batching-1A16E8?style=flat) ![Prefix caching](https://img.shields.io/badge/-Prefix%20caching-1A16E8?style=flat) ![JSON schema](https://img.shields.io/badge/-JSON%20schema-1A16E8?style=flat) ![Tool calling + MCP](https://img.shields.io/badge/-Tool%20calling%20%2B%20MCP-1A16E8?style=flat) ![Voice agents](https://img.shields.io/badge/-Voice%20agents-1A16E8?style=flat) ![OpenAI API](https://img.shields.io/badge/-OpenAI%20API-1A16E8?style=flat) ![NVIDIA CUDA](https://img.shields.io/badge/-NVIDIA%20CUDA-76B900?style=flat) ![vLLM](https://img.shields.io/badge/-vLLM-30A2FF?style=flat) ![Apple Metal](https://img.shields.io/badge/-Apple%20Metal-555555?style=flat) ![Vulkan](https://img.shields.io/badge/-Vulkan-A41E22?style=flat) ![CPU](https://img.shields.io/badge/-CPU-6E6E6E?style=flat) ![Docker + Kubernetes](https://img.shields.io/badge/-Docker%20%2B%20Kubernetes-2496ED?style=flat)

```sh
pip install oragon
```

No compiler, no API key. On macOS (Apple silicon) and Linux the free engine
comes inside the package, so nothing downloads on first use; elsewhere it
downloads once, checked against its hash.

## Oragon against Ollama

![Oragon and Ollama, same model file, same machine, both at 16 lanes, on an Apple M4 GPU, an NVIDIA T4 GPU and the Apple M4's CPU only: tokens per second at 16 at once (721 and 496, 553 and 525, 222 and 100), JSON that must match a schema at 8 at once (5.5 and 2.2, 5.0 and 1.9, 2.5 and 1.3 a second), peak memory during 2,000 requests at once (2.3 and 6.0, 1.2 and 9.1, 1.9 and 2.2 GB), start to the first word (0.32 and 0.68, 1.55 and 11.47, 0.53 and 0.88 s), the first request with a long prompt (40 and 470, 42 and 180, 111 and 3,640 ms) and the same question again (0.3 and 96, 0.7 and 72, 0.4 and 110 ms)](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/at-a-glance.png)

Built on [llama.cpp and vLLM](https://github.com/OragonLabs/oragon-sdk/blob/main/docs/built-on.md), with our own
scheduling and caching on top.

Also ahead: on CPU only, every one of 2,000 requests at once answered,
where Ollama left 1,546 unanswered after 10 minutes; on a Mac, speech to text
with fewer errors (7.3% against 8.1%) and 2.4 times faster, and text to
speech that says its first word sooner (158 ms against 187), Oragon on the
CPU against Ollama on the Apple GPU; more tool calls right on 5 of 6 small
models; voice agents that go quiet 0.1 s after you talk over them, live
speech, speech tidy, and phone and browser calls (paid plans), which Ollama
does not have.

Where Ollama is ahead: its voice runs 4.7 times faster once speaking, on the
Apple GPU (the only place it runs), and Ollama's own transcriber hears every
word of it (Oragon's voice: 1.6% missed); on the NVIDIA T4, tokens per second
at 32 at once (553 against 503); and, on the Apple M4's GPU, the mixed-traffic
test (short and long prompts together) at 32 at once, and a flood of 2,000
requests (5.6 min against 6.9).

Full charts, one per machine: [Apple M4 GPU](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png),
[NVIDIA T4 GPU](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-t4.png),
[Apple M4, CPU only](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-cpu.png). Every number,
setting and script is in
[benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md). Run them on your machine.

## What you can build

| | |
|---|---|
| **Chat** | Streaming, tools, MCP and an OpenAI-compatible API |
| **Voice agents** | Calls that listen, think and answer out loud; by phone or browser on paid plans |
| **Speech to text** | Files or live audio, with timed words and clean transcripts |
| **Text to speech** | Natural voices, streamed as they are made |
| **Answers your code can trust** | JSON that matches your schema, one of your labels, cited document answers |
| **Many users at once** | Lanes that batch; when full, a `429` at once and the SDK retries |

**Docs:** [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs)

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

![A Python script streams a chat answer word by word from a local model](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/chat.gif)

## Speech and voice

Speech is English only for now.

```python
transcript = client.audio.transcribe("meeting.wav")   # WAV, MP3, M4A, FLAC, Ogg or Opus
print(transcript.text)

client.audio.speak("Your order ships on March 3rd.").save("order.wav")

from oragon.voice import LocalAudio   # pip install "oragon[voice]"

with client.voice.open(instructions="You book tables at Mama's Kitchen.") as call:
    with LocalAudio(call):            # this computer's microphone and speaker
        for event in call.events():
            if event.type == "reply_text":
                print(event.text)
```

English speech to text, live or from a recording, text to speech and voice
calls, on the same engine. Phone and browser calls need a paid plan.

## Chat: answers your code can trust

| You ask for | You get |
|---|---|
| `response_schema=` | Data that matches the schema, or `ExtractionError` |
| `response_format={"type": "choice", ...}` | Exactly one of your labels, or `matched=False` |
| `DocumentQA(...).ask()` | A cited answer, or `refused=True` |
| `client.chat.act(tools=[...])` | The tool loop run for you, with your Python functions |

Every error is a typed exception that says whether a retry is safe.

![Voice on an Apple M4, Oragon on the CPU and Ollama on the Apple GPU: speech to text word errors 7.3% and 8.1%, speed 33.6 and 14.0 times real time; text to speech first word heard 158 and 187 ms, speed 9.3 and 44.0 times real time; each side's speech transcribed back with no word errors by Oragon, 1.6% and 0% by Ollama](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/voice-vs-ollama.png)

On an Apple M4: Oragon transcribes with fewer errors and 2.4
times faster, and its voice says its first word sooner, on the CPU against
Ollama on the Apple GPU (Ollama's voice runs only there). Once speaking,
Ollama's voice is faster. Numbers count as the words said for them.
Method: [benchmarks/voice.py](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/voice.py).

| Voice agent, full duplex, Apple M4 | p50 | p95 |
|---|---|---|
| You stop talking, then the agent's first word | 746 ms | 808 ms |
| You talk over the agent, then it goes quiet | 97 ms | 100 ms |
| You stop, then it answers the new question | 656 ms | 757 ms |

Ollama has no voice agent. Method: [benchmarks/voice_agent.py](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/voice_agent.py).

## Any model, including your own

```python
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")  # any GGUF on Hugging Face
Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")                # a file on disk
```

```sh
oragon import ./my-finetune/ --name my-finetune   # your training run's folder, converted once
oragon serve my-finetune
```

## Already running a model server?

Point Oragon at Ollama, vLLM, LM Studio, the llama.cpp server or a cloud API.
Nothing is downloaded and nothing is sent to Oragon.

```python
client = Oragon(base_url="auto")   # finds the server running on this machine
```

## Many requests at once

Requests run side by side in lanes and are batched together. When every lane
is busy, new ones wait in a bounded queue. When the queue is full, a request is
turned away at once with a retryable "busy" (`429` over HTTP), and the SDK
retries it for you.

Up to 16 lanes free; more than 16 needs a paid plan.

The same scenarios on three machines, both at 16 lanes:

| | Tokens per second, 1 / 16 / 32 at once | 2,000 requests at once | JSON to a schema, 8 at once |
|---|---|---|---|
| Apple M4 GPU, Oragon | **259 / 721 / 723** | all answered in 6.9 min | **5.5 a second** |
| Apple M4 GPU, Ollama | 155 / 496 / 569 | all answered in **5.6 min** | 2.2 a second |
| NVIDIA T4 (Kaggle), Oragon | **388 / 553** / 503 | all answered in **3.4 min** | **5.0 a second** |
| NVIDIA T4 (Kaggle), Ollama | 236 / 525 / **553** | all answered in 3.6 min | 1.9 a second |
| Apple M4, CPU only, Oragon | **118 / 222 / 206** | **all answered** in 19 min | **2.5 a second** |
| Apple M4, CPU only, Ollama | 74 / 100 / 99 | 1,546 still waiting at 10 min | 1.3 a second |

**Apple M4 GPU**

![Apple M4 GPU: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png)

**NVIDIA T4 GPU**

![NVIDIA T4 GPU on Kaggle: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-t4.png)

**NVIDIA T4 GPU, Oragon on vLLM**

![NVIDIA T4 GPU, one at a time: Oragon on vLLM (Qwen2.5-0.5B, 16-bit) and Ollama (qwen2.5:0.5b, 4-bit), both at 16: total tokens per second at 1 to 32 requests at once (173 and 238 at 1, 2,059 and 748 at 16, 2,019 and 730 at 32), time to first token, and peak memory (5.1 and 1.5 GB)](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vllm-vs-ollama-t4.png)

Not the same file: vLLM runs the model's original 16-bit weights and
reserves memory up front; Ollama runs its 4-bit file. In this comparison,
Oragon on vLLM has 2.8 times Ollama's tokens per second at 16 requests at
once, and Ollama is faster for one request alone.

**Apple M4, CPU only**

![Apple M4, CPU only: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once (Ollama left 1,546 unanswered after 10 minutes), the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-cpu.png)

![Answer quality on the same model files: tool calls right out of 115 for six small models, and, for four of them, document questions refused when the passage lacks the answer and answered right when it has it, out of 100](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/quality-vs-ollama.png)

Same model files, temperature 0.
Oragon gets more tool calls right on 5 of 6 small models, and with its answer
checker it refuses more questions the documents cannot answer on all 4;
Ollama answers more of the ones they can on 2 of 4. Method and every case are in the
[benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md#answer-quality).

## One server, many apps

A clinic runs one Oragon server for a public website chatbot and a staff
tool. Each app gets its own key and limits, so a busy website never slows
the staff down:

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

Each app sends its key as its API key. The chatbot runs at most 2 answers at
a time (more wait their turn) and starts at most 60 a minute (more are
refused with how long to wait). A leaked key is deleted without touching the
others. See [Serving over HTTP](https://github.com/OragonLabs/oragon-sdk/blob/main/docs/http-api.md#one-key-per-app).

## What you get

| | Your own model server¹ | Oragon free | Oragon paid |
|---|:---:|:---:|:---:|
| Chat and streaming | ✅ | ✅ | ✅ |
| Tool calling | ✅ | ✅ | ✅ |
| MCP tools | ✅ | ✅ | ✅ |
| Checked JSON | ✅ | ✅ | ✅ |
| Label decisions | ✅ | ✅ | ✅ |
| Cited document answers | ✅ | ✅ | ✅ |
| Document answers checked against their sources | ❌ | ✅⁴ | ✅ |
| Tool calls made only when the request needs one | ❌ | ✅ | ✅ |
| Speech to text | ✅ | ✅ | ✅ |
| Text to speech | ✅ | ✅ | ✅ |
| Live speech | ❌ | ✅ | ✅ |
| Speech tidy | ❌ | ✅ | ✅ |
| Voice agents | ❌ | ✅ | ✅ |
| Phone calls | ❌ | ❌ | ✅ |
| Browser calls | ❌ | ❌ | ✅ |
| Bounded queue with a retryable "busy" | ❌ | ✅ | ✅ |
| More than 16 lanes | ✅² | ❌ | ✅ |
| One model shared by all processes | ✅ | ❌ | ✅ |
| Sealed models | ❌ | ❌ | ✅ |
| Usage records and audit export | ❌ | ❌ | ✅ |
| Fully offline | ✅ | ⚠️³ | ✅ |

¹ Through `base_url`. ² In the server's own way. ³ Free chat and speech check
in about once a week and work offline in between; speech needs the internet
to start. Fully offline needs a paid licence. ⁴ 5,000 answers a month with a
free account; after that, answers keep coming, unchecked, until the 1st.

![Oragon and Ollama feature by feature: voice (speech to text, live speech, speech tidy, text to speech, voice agents, phone calls, browser calls), answers (chat and tools, JSON to a schema, embeddings, tool calls only when needed, label decisions, cited document answers, answers checked against their sources) and production (lanes, turning away work it cannot start in time, API key, metrics, answer cache, warm prompt, shared model, offline, Linux and Docker, sealed models, usage records)](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/capabilities-vs-ollama.png)

Each Ollama answer was checked against its own documentation; the sources are
in the [benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/results/capabilities-vs-ollama.json).

## Pricing

Trying and building are always free. The free tier covers production,
commercial use included, up to US$1M a year in revenue, money raised and, for
public bodies and non-profits, budget, with no limit on users or servers.

| | Free | Paid |
|---|:---:|:---:|
| Up to 16 lanes, plus the queue | ✅ | ✅ |
| Document answers checked against their sources: 5,000 a month with a free account, every answer on a paid plan | ✅ | ✅ |
| Chat: 10 million tokens per computer with no account, then unlimited with a free account | ✅ | ✅ |
| Speech: a 50-hour trial per computer, then 10 hours a month per free account | ✅ | ✅ |
| More than 16 lanes, more speech, phone and browser calls | ❌ | ✅ |
| Oragon's own sealed models | ❌ | ✅ |
| Production above US$1M a year | ❌ | ✅ |

Make a free account at [sdk-app.oragonlabs.com](https://sdk-app.oragonlabs.com/),
then `python -m oragon activate`. On servers and fleets, set
`ORAGON_LICENSE_KEY` once in the deployment.

## Your data

With Oragon's engine, prompts, answers and audio never leave the machine and
are never used to train anyone's model. No crash reports. The free tier sends
usage counts, never content, about once a week. With your own server
(`base_url=`), nothing is sent to Oragon. Everything that crosses the network
is listed in [your data](https://github.com/OragonLabs/oragon-sdk/blob/main/docs/your-data.md).

## Platforms

| | GPU | CPU |
|---|:---:|:---:|
| macOS 11+, Apple silicon (speech and voice: macOS 14+) | ✅ Apple GPU | ✅ |
| Linux x86-64: Ubuntu 20.04+, Debian 11+, Red Hat 8+ (and Rocky, Alma, Fedora) | ✅ CUDA, Vulkan | ✅ |
| Linux arm64 (same systems) | ❌ | ✅ |
| Windows | not yet | not yet |

Python 3.9 to 3.13. No GPU needed; one is used when it is there. On NVIDIA,
Oragon can run on vLLM: `pip install "oragon[gpu]"`, then
`oragon serve MODEL --gpu auto`.

## Licences

The `oragon` package is open source under the Apache License 2.0. The engine it
downloads is free under the Oragon licence and is not open source. It is built
on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and, on NVIDIA GPU
servers, [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0).

## Learn more

| | |
|---|---|
| Documentation | [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs) |
| What changed in each release | [CHANGELOG.md](https://github.com/OragonLabs/oragon-sdk/blob/main/CHANGELOG.md) |
| Source, examples and guides | [github.com/OragonLabs/oragon-sdk](https://github.com/OragonLabs/oragon-sdk) |
| Questions and bugs | [GitHub Issues](https://github.com/OragonLabs/oragon-sdk/issues) |
| Contact | [hello@oragonlabs.com](mailto:hello@oragonlabs.com) |

Built by [Oragon Labs](https://www.oragonlabs.com).
