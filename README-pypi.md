# Oragon

**Production-grade inference engine for LLMs and voice.** Chat, tools, JSON and voice agents
for many requests at once, on your own CPU or GPU. **2.3× Ollama's speed on
CPU**, 16 requests at once, same model file. Laptops, servers and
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

![Oragon and Ollama, same machine, both at 16 requests at once: text per second on an Apple M4 GPU (721 and 496), NVIDIA T4 (2,080 and 743) and CPU only (236 and 104); orders read from messages, memory used, start to first word, long prompt and the same question again on the Apple M4 GPU and CPU only](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/at-a-glance.png)

Same model file, same machine, one at a time, both at 16 requests at once.
Built on [llama.cpp and vLLM](https://github.com/OragonLabs/oragon-sdk/blob/main/docs/built-on.md).

**Oragon is ahead**
- 2.3× more text per second on CPU
- NVIDIA T4: 2.8× more text per second at 16 at once, 5.4× more JSON answers at 8 at once, half the RAM with 2,000 at once
- NVIDIA T4: the full 16-bit model, where Ollama runs a 4-bit file that usually loses some accuracy on small models
- 2,000 requests at once on CPU: all answered (Ollama: 1,540 stuck after 10 min)
- Speech to text, Oragon on the CPU against Ollama on the Apple GPU: fewer errors (7.3% vs 8.1%), 2.4× faster
- Text to speech, also CPU against Apple GPU: first word sooner (158 vs 187 ms)
- More tool calls right on 5 of 6 small models
- Voice agents, live speech and phone calls, which Ollama doesn't have

**Ollama is ahead**
- Its voice speaks 4.7× faster once started (Apple GPU only)
- Its own transcriber catches every word of its voice (Oragon's: 1.6% missed)
- NVIDIA T4: one request alone (239 vs 171 tokens a second on 128-token answers, 255 vs 152 on 256-token answers), start-up (7 vs 61 s), new long documents and repeated questions; Oragon also reserves most of the GPU's memory up front
- Apple M4 GPU: 2,000 requests done sooner (5.6 vs 6.9 min), and mixed short and long prompts at 32 at once

On NVIDIA GPUs, install `pip install "oragon[gpu]"`.
Oragon's speech and voice run on the CPU, no GPU needed. Charts:
[Apple M4 GPU](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png),
[NVIDIA T4](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-t4.png),
[CPU only](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-cpu.png). Every script:
[benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md).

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

**Speech and voice run on the CPU. No GPU needed.** Every Oragon speech
figure here was measured on the CPU:

| Voice on the CPU | Apple M4 laptop | Linux, 4 CPUs (x86-64)¹ |
|---|---|---|
| Speech to text: time to transcribe one minute of audio | 1.8 s | 8.1 s |
| Speech to text: words wrong, out of 100 | 7.3 | 7.8 |
| Text to speech: audio made each second | 9.3 s | 1.9 s |
| Text to speech: wait before you hear it | 0.16 s | 1.9 s |

¹ Measured on an older version, 0.1.10 (the M4: 0.1.11), and not rerun since.
[Details](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md#speech-and-voice-on-the-cpu).

![Voice on the CPU, Apple M4: Oragon on the CPU only, Ollama on the Apple GPU: speech to text word errors 7.3% and 8.1%, speed 33.6 and 14.0 times real time; text to speech first word heard 158 and 187 ms, speed 9.3 and 44.0 times real time; each side's speech transcribed back with no word errors by Oragon, 1.6% and 0% by Ollama](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/voice-vs-ollama.png)

Apple M4: Oragon on the CPU, Ollama on the Apple GPU (its voice runs only
there). Oragon transcribes with fewer errors, 2.4× faster, and speaks its
first word sooner. Once speaking, Ollama is faster. Method: [benchmarks/voice.py](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/voice.py).

| Voice agent, full duplex, Apple M4 (speech on the CPU, chat model on the GPU) | p50 | p95 |
|---|---|---|
| You stop talking, then the agent's first word | 746 ms | 808 ms |
| You talk over the agent, then it goes quiet | 97 ms | 100 ms |
| You stop, then it answers the new question | 656 ms | 757 ms |

Ollama has no voice agent. Method: [benchmarks/voice_agent.py](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/voice_agent.py).

## Chat: answers your code can trust

| You ask for | You get |
|---|---|
| `response_schema=` | Data that matches the schema, or `ExtractionError` |
| `response_format={"type": "choice", ...}` | Exactly one of your labels, or `matched=False` |
| `DocumentQA(...).ask()` | A cited answer, or `refused=True` |
| `client.chat.act(tools=[...])` | The tool loop run for you, with your Python functions |

Every error is a typed exception that says whether a retry is safe.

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

Both at 16 requests at once. On NVIDIA, Oragon runs a 16-bit model and Ollama
its 4-bit file:

| | Text per second (tokens), 1 / 16 / 32 at once | 2,000 requests at once | Orders read from messages, per second, 8 at once |
|---|---|---|---|
| Apple M4 GPU, Oragon | **259 / 721 / 723** | all answered in 6.9 min | **5.5 a second** |
| Apple M4 GPU, Ollama | 155 / 496 / 569 | all answered in **5.6 min** | 2.2 a second |
| NVIDIA T4, Oragon | 171 / **2,080 / 2,021** | all answered in 3.6 min | **10.4 a second** |
| NVIDIA T4, Ollama | **239** / 743 / 771 | all answered in 3.6 min | 1.9 a second |
| Apple M4, CPU only, Oragon¹ | **118 / 236 / 227** | **all answered** in 18 min | **2.7 a second** |
| Apple M4, CPU only, Ollama | 74 / 104 / 99 | 1,540 still waiting at 10 min | 1.4 a second |

¹ Oragon 0.1.18, 29 December 2026.

**Apple M4 GPU**

![Apple M4 GPU: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png)

**NVIDIA T4 GPU**

![NVIDIA T4 GPU, one at a time: Oragon (Qwen2.5-0.5B, 16-bit) and Ollama (qwen2.5:0.5b, 4-bit), both at 16: total tokens per second at 1 to 32 requests at once (171 and 239 at 1, 2,080 and 743 at 16, 2,021 and 771 at 32), time to first token, and peak memory (4.9 and 1.5 GB)](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-t4.png)

Different files: Oragon runs the full 16-bit model, Ollama its 4-bit file. A
4-bit file is smaller and quicker to read, and usually less accurate, most of
all on small models. At
16 at once, Oragon writes 2.8× more text per second; for one request alone,
and for start-up, Ollama is faster.

**Apple M4, CPU only**

This chart is chat. Speech to text and text to speech on the CPU are under
Speech and voice, above.

![Apple M4, CPU only: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once (Ollama left 1,540 unanswered after 10 minutes), the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-cpu.png)

![Answer quality on the same model files: tool calls right out of 115 for six small models, and, for four of them, document questions refused when the passage lacks the answer and answered right when it has it, out of 100](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/quality-vs-ollama.png)

Same model files. Oragon gets more tool calls right on 5 of 6 models, and
says "not in the documents" more often when the answer isn't there (4 of 4).
Ollama answers more of the questions the documents do cover (2 of 4).
[Every case](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md#answer-quality).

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
in about once a week and work offline for about 10 days between check-ins;
the first use needs the internet. Fully offline needs a paid licence. ⁴ 5,000 answers a month with a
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
| Speech: a 5-hour trial per computer, then 10 hours a month per free account | ✅ | ✅ |
| More than 16 lanes, more speech, phone and browser calls | ❌ | ✅ |
| Oragon's own sealed models | ❌ | ✅ |
| Production above US$1M a year | ❌ | ✅ |

Make a free account at [sdk-app.oragonlabs.com](https://sdk-app.oragonlabs.com/),
then `python -m oragon activate`. On servers and fleets, set
`ORAGON_LICENSE_KEY` once in the deployment.

## Your data

With Oragon's engine, prompts, answers and audio never leave the machine and
are never used to train anyone's model. No crash reports. The engine sends usage
counts, never content, and asks before it starts. Agree once with your account,
at sign-up or sign-in, and its key works on every computer without a question.
Without an account, agree at the terminal, or with `ORAGON_CHECKIN=1` on a server. With `ORAGON_CHECKIN=0` nothing is sent and the engine does
not run, on any plan. Engine
fixes install by themselves and run from your program's next start;
`ORAGON_ENGINE_UPDATES=tell` only tells you, and `=0` turns them off. With your own server
(`base_url=`), nothing is sent to Oragon. Everything that crosses the network
is listed in [your data](https://github.com/OragonLabs/oragon-sdk/blob/main/docs/your-data.md).

## Platforms

| | GPU | CPU |
|---|:---:|:---:|
| macOS 11+, Apple silicon (speech and voice: macOS 14+) | ✅ Apple GPU | ✅ |
| Linux on Intel or AMD processors (x86-64): Ubuntu 20.04+, Debian 11+, Red Hat 8+ (and Rocky, Alma, Fedora) | ✅ NVIDIA (CUDA); other GPUs through Vulkan | ✅ |
| Linux on ARM processors (arm64: AWS Graviton, Ampere, Raspberry Pi), same systems | CPU only for now | ✅ |
| Windows | not yet | not yet |

Python 3.9 to 3.13. No GPU needed; one is used when it is there. On NVIDIA
GPUs: `pip install "oragon[gpu]"`, then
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
