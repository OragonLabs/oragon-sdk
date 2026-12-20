# Oragon

**Private voice agents and AI your code can trust, inside your own
software.** Laptop, server or datacenter, CPU or GPU, for many users at once.
With Oragon's engine, your prompts, answers and audio never leave the machine.

```sh
pip install oragon
```

No compiler, no API key. The engine downloads once, on first use, checked
against its hash.

## Oragon against Ollama

Same model file, same machine, one runtime at a time, both at 16 lanes.
In the tokens-per-second rows, every request shares one long system prompt,
as chat apps do:

| | Oragon | Ollama |
|---|---|---|
| Tokens per second, 32 at once, Apple M4 | **723** | 569 |
| Tokens per second, 1 at once, NVIDIA T4 | **388** | 236 |
| Tokens per second, 16 at once, CPU only | **222** | 100 |
| 2,000 requests at once, CPU only | **every one answered** (19 min) | 1,546 not answered in 10 min |
| Memory during 2,000 requests at once, NVIDIA T4 | **1.2 GB** | 9.1 GB |
| JSON to a schema, 8 at once, NVIDIA T4 | **5.0 a second** | 1.9 a second |
| Start to the first word, NVIDIA T4 | **1.6 s** | 11.5 s |
| First word of a long document, CPU only | **4.1 s** | 14.4 s |
| The same question again, Apple M4 (answer cache) | **0.3 ms** | 96 ms |
| Speech to text, word errors, Apple M4 | **7.8%** | 8.2% |
| Speech to text, speed, Apple M4 | **33 times real time** | 13 times |
| Tool calls right, 6 small models | **more on 5 of 6** | more on 1 of 6 |
| Live speech and speech tidy | **free** | not available |
| Phone calls and browser calls | **paid plans** | not available |

Where Ollama is ahead: text to speech on a Mac (first audio in 24 ms against
Oragon's 1.4 s), speech to text speed on the T4 (it uses the GPU, Oragon the
CPU), and, on the Apple M4's GPU, mixed traffic at 32 at once and a flood of
2,000 requests (5.6 min against 6.9). Ollama's text to speech runs only on
Apple Silicon Macs.

![Oragon with 16 lanes and Ollama with 16 parallel on an Apple M4, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png)

Measured with the next release. Every number, setting and script is in the
[benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md); run them on your machine.

## What you can build

| | |
|---|---|
| **Voice agents** | Calls that listen, think and answer out loud; by phone or browser on paid plans |
| **Speech to text** | Files or live audio, with timed words and clean transcripts |
| **Text to speech** | Natural voices, streamed as they are made |
| **Chat** | Streaming, tools, MCP and an OpenAI-compatible API |
| **Answers your code can trust** | JSON that matches your schema, one of your labels, cited document answers |
| **Many users at once** | Lanes that batch, and a clear "busy" when full: nothing lost or left hanging |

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

## Answers your code can trust

| You ask for | You get |
|---|---|
| `response_schema=` | Data that matches the schema, or `ExtractionError` |
| `response_format={"type": "choice", ...}` | Exactly one of your labels, or `matched=False` |
| `DocumentQA(...).ask()` | A cited answer, or `refused=True` |
| `client.chat.act(tools=[...])` | The tool loop run for you, with your Python functions |

Every error is a typed exception that says whether a retry is safe.

![Voice, Oragon and Ollama, on an Apple M4 and an NVIDIA T4: speech to text word errors (M4 7.8% and 8.2%, T4 7.8% and 8.6%) and speed (M4 33 and 13 times real time, T4 7.4 and 23); text to speech first audio and speed (M4 1,362 ms and 2.5 times for Oragon, 24 ms and 37 times for Ollama; T4 1,889 ms and 1.9 times for Oragon, not available for Ollama) and how well each side's speech is understood](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/voice-vs-ollama.png)

Measured against Ollama on an Apple M4 and an NVIDIA T4: Oragon makes fewer
word errors on both, and transcribes 2.5 times faster on the Mac; on the T4,
Ollama's transcription uses the GPU and Oragon's the CPU, and Ollama is faster.
Ollama's text to speech starts sooner and runs faster on the Mac, and is not
available on the T4 (it runs on Apple Silicon Macs only).
Method: [benchmarks/voice.py](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/voice.py).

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
retries it for you. Nothing is lost or left hanging.

Up to 16 lanes free (next release; 4 on 0.1.10); more than 16 needs a paid plan.

The same scenarios on three machines, both at 16 lanes, next release:

| | Tokens per second, 1 / 16 / 32 at once | 2,000 requests at once | JSON to a schema, 8 at once |
|---|---|---|---|
| Apple M4 GPU, Oragon | **259 / 721 / 723** | all answered in 6.9 min | **5.5 a second** |
| Apple M4 GPU, Ollama | 155 / 496 / 569 | all answered in **5.6 min** | 2.2 a second |
| NVIDIA T4 (Kaggle), Oragon | **388 / 553** / 503 | all answered in **3.4 min** | **5.0 a second** |
| NVIDIA T4 (Kaggle), Ollama | 236 / 525 / **553** | all answered in 3.6 min | 1.9 a second |
| Apple M4, CPU only, Oragon | **118 / 222 / 206** | **all answered** in 19 min | **2.5 a second** |
| Apple M4, CPU only, Ollama | 74 / 100 / 99 | 1,546 still waiting at 10 min | 1.3 a second |

Charts: [Apple M4 GPU](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png), [NVIDIA T4](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-t4.png), [CPU only](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama-cpu.png).

![Answer quality on the same model files: tool calls right out of 115 for six small models, and, for four of them, document questions refused when the passage lacks the answer and answered right when it has it, out of 100](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/quality-vs-ollama.png)

Same model files, temperature 0, measured with the next release's engine.
Oragon gets more tool calls right on 5 of 6 small models, and with its answer
checker it refuses more questions the documents cannot answer on all 4;
Ollama answers more of the ones they can on 2 of 4. Method and every case are in the
[benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md#answer-quality).

## What you get

| | Your server¹ | Oragon free | Oragon paid |
|---|:---:|:---:|:---:|
| Chat and streaming | ✅ | ✅ | ✅ |
| Tool calling | ✅ | ✅ | ✅ |
| MCP tools | ✅ | ✅ | ✅ |
| Checked JSON | ✅ | ✅ | ✅ |
| Label decisions | ✅ | ✅ | ✅ |
| Cited document answers | ✅ | ✅ | ✅ |
| Document answers checked against their sources (next release) | ❌ | ✅⁴ | ✅ |
| Tool calls made only when the request needs one (next release) | ❌ | ✅ | ✅ |
| Speech to text | ✅ | ✅ | ✅ |
| Text to speech | ✅ | ✅ | ✅ |
| Live speech | ❌ | ✅ | ✅ |
| Speech tidy | ❌ | ✅ | ✅ |
| Voice agents | ❌ | ✅ | ✅ |
| Phone calls | ❌ | ❌ | ✅ |
| Browser calls | ❌ | ❌ | ✅ |
| Bounded queue with a retryable "busy" | ❌ | ✅ | ✅ |
| More than 16 lanes (next release; 4 before) | ✅² | ❌ | ✅ |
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
| Up to 16 lanes (next release; 4 before), plus the queue | ✅ | ✅ |
| Document answers checked against their sources: 5,000 a month with a free account, every answer on a paid plan (next release) | ✅ | ✅ |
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
| Linux x86-64 (Ubuntu 24.04+, Debian 13+, Fedora 40+) | ✅ CUDA, Vulkan | ✅ |
| Linux arm64 (same versions) | ❌ | ✅ |

Python 3.9 to 3.13. No GPU needed; one is used when it is there.

## Licences

The `oragon` package is open source under the Apache License 2.0. The engine it
downloads is free under the Oragon licence and is not open source. It is built
on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and, on NVIDIA GPU
servers, [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0).

## Learn more

| | |
|---|---|
| Documentation | [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs) |
| Source, examples and guides | [github.com/OragonLabs/oragon-sdk](https://github.com/OragonLabs/oragon-sdk) |
| Questions and bugs | [GitHub Issues](https://github.com/OragonLabs/oragon-sdk/issues) |
| Contact | [hello@oragonlabs.com](mailto:hello@oragonlabs.com) |

Built by [Oragon Labs](https://www.oragonlabs.com).
