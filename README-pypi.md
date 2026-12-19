# Oragon

**Private voice agents and AI your code can trust, inside your own
software.** Laptop, server or datacenter, CPU or GPU, for many users at once.
With Oragon's engine, your prompts, answers and audio never leave the machine.

```sh
pip install oragon
```

No compiler, no API key. The engine downloads once, on first use, checked
against its hash.

![A Python script streams a chat answer word by word from a local model](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/chat.gif)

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

Up to 4 lanes free; more than 4 needs a paid plan.

![Oragon and Ollama on an Apple M4, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/benchmark-vs-ollama.png)

Same model file, one runtime at a time, each with its best documented
settings. Each is ahead in some tests; every number, setting and script is in
the [benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md#scenarios).

![Answer quality on the same model files: tool calls right out of 115 for six small models, and, for four of them, document questions refused when the passage lacks the answer and answered right when it has it, out of 100](https://raw.githubusercontent.com/OragonLabs/oragon-sdk/main/docs/media/quality-vs-ollama.png)

Same model files, temperature 0, measured with the next release's engine.
Oragon gets more tool calls right on 5 of 6 small models, and with its answer
checker it refuses more questions the documents cannot answer on all 4;
Ollama answers more of the ones they can on 2 of 4. Method and every case are in the
[benchmarks](https://github.com/OragonLabs/oragon-sdk/blob/main/benchmarks/README.md#answer-quality).

## What you get

| | Your server¹ | Oragon free | Oragon paid |
|---|:---:|:---:|:---:|
| Chat, streaming, tool calling, MCP tools | ✅ | ✅ | ✅ |
| Checked JSON, label decisions, cited document answers | ✅ | ✅ | ✅ |
| Speech to text, text to speech | ✅ | ✅ | ✅ |
| Live speech, voice agents | ❌ | ✅ | ✅ |
| Phone and browser calls | ❌ | ❌ | ✅ |
| Bounded queue with a retryable "busy" | ❌ | ✅ | ✅ |
| More than 4 lanes | ✅² | ❌ | ✅ |
| One model shared by all processes | ✅ | ❌ | ✅ |
| Sealed models, usage records, audit export | ❌ | ❌ | ✅ |
| Fully offline | ✅ | ⚠️³ | ✅ |

¹ Through `base_url`. ² In the server's own way. ³ Free chat and speech check
in about once a week and work offline in between; speech needs the internet
to start. Fully offline needs a paid licence.

## Pricing

Trying and building are always free. The free tier covers production,
commercial use included, up to US$1M a year in revenue, money raised and, for
public bodies and non-profits, budget, with no limit on users or servers.

| | Free | Paid |
|---|:---:|:---:|
| Up to 4 lanes, plus the queue | ✅ | ✅ |
| Chat: 10 million tokens per computer with no account, then unlimited with a free account | ✅ | ✅ |
| Speech: a 50-hour trial per computer, then 10 hours a month per free account | ✅ | ✅ |
| More than 4 lanes, more speech, phone and browser calls | ❌ | ✅ |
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
