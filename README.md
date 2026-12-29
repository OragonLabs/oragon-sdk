<p align="center">
  <img src="docs/media/oragon-logo.svg" width="120" alt="Oragon">
</p>

<h1 align="center">Oragon</h1>

<p align="center">
  <b>Production-grade inference engine for LLMs and voice.</b><br>
  Chat, tools, JSON and voice agents for many users at once, on your own CPU or GPU.<br>
  <b>2.3× Ollama's speed on CPU</b>, 16 requests at once sharing a long system prompt, same model file.
</p>

<p align="center">
  <img alt="Continuous batching" src="https://img.shields.io/badge/-Continuous%20batching-1A16E8?style=flat">
  <img alt="Prefix caching" src="https://img.shields.io/badge/-Prefix%20caching-1A16E8?style=flat">
  <img alt="JSON schema" src="https://img.shields.io/badge/-JSON%20schema-1A16E8?style=flat">
  <img alt="Tool calling + MCP" src="https://img.shields.io/badge/-Tool%20calling%20%2B%20MCP-1A16E8?style=flat">
  <img alt="Voice agents" src="https://img.shields.io/badge/-Voice%20agents-1A16E8?style=flat">
  <img alt="OpenAI API" src="https://img.shields.io/badge/-OpenAI%20API-1A16E8?style=flat">
<br>
  <img alt="NVIDIA CUDA" src="https://img.shields.io/badge/-NVIDIA%20CUDA-76B900?style=flat">
  <img alt="vLLM" src="https://img.shields.io/badge/-vLLM-30A2FF?style=flat">
  <img alt="Apple Metal" src="https://img.shields.io/badge/-Apple%20Metal-555555?style=flat">
  <img alt="Vulkan" src="https://img.shields.io/badge/-Vulkan-A41E22?style=flat">
  <img alt="CPU" src="https://img.shields.io/badge/-CPU-6E6E6E?style=flat">
  <img alt="Docker + Kubernetes" src="https://img.shields.io/badge/-Docker%20%2B%20Kubernetes-2496ED?style=flat">
</p>

<p align="center">
  <a href="LICENSE"><img alt="SDK license: Apache 2.0" src="https://img.shields.io/badge/SDK%20license-Apache%202.0-blue"></a>
  <a href="https://pypi.org/project/oragon/"><img alt="PyPI" src="https://img.shields.io/pypi/v/oragon?label=pypi"></a>
  <img alt="python: 3.9 to 3.13" src="https://img.shields.io/badge/python-3.9--3.13-green">
  <a href="#platforms"><img alt="platforms: macOS 11+ (speech and voice: macOS 14+), Ubuntu 20.04+, Debian 11+, Red Hat 8+; not Windows yet" src="https://img.shields.io/badge/platform-macOS%20%7C%20Ubuntu%2020.04%2B%20%7C%20Debian%2011%2B%20%7C%20RHEL%208%2B-black"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/OragonLabs/oragon-sdk"><img alt="OpenSSF Scorecard" src="https://api.scorecard.dev/projects/github.com/OragonLabs/oragon-sdk/badge"></a>
</p>

<p align="center">
  <a href="mailto:hello@oragonlabs.com">hello@oragonlabs.com</a> · <a href="https://www.oragonlabs.com">oragonlabs.com</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh-CN.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a>
</p>

<p align="center">
  <a href="#try-it">Install</a> ·
  <a href="#try-it">Quickstart</a> ·
  <a href="#chat-answers-your-code-can-trust">Chat</a> ·
  <a href="#speech-and-voice">Voice</a> ·
  <a href="#what-you-get">Features</a> ·
  <a href="#oragon-against-ollama">Benchmarks</a> ·
  <a href="https://sdk-app.oragonlabs.com/docs">Docs</a>
</p>

<p align="center">
  <a href="#oragon-against-ollama"><img src="docs/media/at-a-glance.svg" width="860" alt="Oragon and Ollama, same machine, both at 16 requests at once: text per second on an Apple M4 GPU (721 and 496), NVIDIA T4 (2,080 and 743) and CPU only (236 and 104); orders read from messages, memory used, start to first word, long prompt and the same question again on the Apple M4 GPU and CPU only"></a>
</p>

---

Laptops, servers and datacenters, one engine. Your prompts, answers and audio never leave your machines.

```sh
pip install oragon
```

Before it first starts, Oragon's engine asks you to agree to send usage counts,
on every plan; without a yes it does not run. A paid plan's machines send more,
such as load figures and the hostname. Your prompts, answers and audio are never
part of it. On a server, use the key of an account that agreed or set
`ORAGON_CHECKIN=1`. The full list: [docs/your-data.md](docs/your-data.md).

With your own server (`base_url`), there is nothing to agree to, and your code
sends nothing to Oragon.

SDK: Apache 2.0, open source. Engine: closed source, free up to US$1M a year in revenue. Details in [LICENSING.md](LICENSING.md).

## Oragon against Ollama

Same machine, one at a time, both at 16 requests at once. Chat on the Apple M4
uses the same model file on both. On the NVIDIA T4, Oragon runs a 16-bit model
and Ollama a 4-bit one. In the text per second figures, requests on the M4 (GPU
and CPU) share one 1,577-token system prompt; on the T4 they share none.
Built on [llama.cpp and vLLM](docs/built-on.md).

**Oragon is ahead**
- 2.3× more text per second on CPU, when requests share a long system prompt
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
- Apple M4 GPU, one request alone with no shared prompt: first word 4 ms sooner, about the same speed after that
- NVIDIA T4: one request alone (239 vs 171 tokens a second on 128-token answers, 255 vs 152 on 256-token answers), start-up (7 vs 61 s), new long documents and repeated questions; Oragon also reserves most of the GPU's memory up front
- Apple M4 GPU: 2,000 requests done sooner (5.6 vs 6.9 min), and mixed short and long prompts at 32 at once

On NVIDIA GPUs, install `pip install "oragon[gpu]"`.
Oragon's speech and voice [run on the CPU](#speech-and-voice), no GPU needed. Charts:
[Apple M4 GPU](docs/media/benchmark-vs-ollama.svg),
[NVIDIA T4](docs/media/benchmark-vs-ollama-t4.svg),
[CPU only](docs/media/benchmark-vs-ollama-cpu.svg). Every script:
[benchmarks/](benchmarks/README.md).

## What you can build

| | |
|---|---|
| **Chat** | Streaming, MCP and an OpenAI-compatible API |
| **Agents that call your functions** | Pass plain Python functions; chat and voice agents call them when a request needs one |
| **Voice agents** | Calls that listen, call your functions and answer out loud; by phone or browser on paid plans |
| **Speech to text** | Files or live audio, with timed words and clean transcripts |
| **Text to speech** | Natural voices, streamed as they are made |
| **Answers your code can trust** | JSON that matches your schema, one of your labels, cited document answers |
| **Many users at once** | Lanes that batch; when full, a `429` at once and the SDK retries |

**Docs:** [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs)

## Try it

The first time, the engine asks you to agree to usage counts (never your
prompts, answers, documents or audio). On a server, set `ORAGON_CHECKIN=1` or
use the key of an account that agreed. [What is sent](docs/your-data.md).

```sh
oragon try        # a smallest model, a chat
oragon serve      # an OpenAI-compatible API and a browser playground
oragon doctor     # what this machine can run
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

![A Python script streams a chat answer word by word from a local model](docs/media/chat.gif)

## Agents that call your functions, in chat and voice calls

Give the agent plain Python functions. It calls one when the request needs it,
in a chat or in the middle of a voice call, and answers with the result.

```python
def order_status(order_id: str) -> dict:
    """Where an order is, by its number."""
    return {"order_id": order_id, "status": "shipped", "arrives": "Thursday"}

client.chat.act(messages="Hi, where is my order 1042?", tools=[order_status])   # chat
client.voice.open(instructions="You answer our phone line.", tools=[order_status])  # voice call
```

What happened when we ran it (`qwen2.5-1.5b`; replies vary):

| | Someone says | The agent |
|---|---|---|
| Chat | "Hi, where is my order 1042?" | Called `order_status("1042")`: "Your order 1042 has been shipped and is expected to arrive on Thursday." |
| Chat | "What are your opening hours?" | Called no tool, and answered directly |
| Voice call | "Can I book a table for four people at 8 p.m. tonight?" | Called `find_table(4, "8 p.m.")`, then said out loud: "I found a table for four people at 8 p.m. by the window." |

The voice call is the restaurant line below. MCP tool servers work too:
[docs/mcp.md](docs/mcp.md).

### Make your agent answer sooner

An agent sends the same long instructions with every request, and reading them
is the slow part. Give them to Oragon once, and the first request does not wait:

```python
INSTRUCTIONS = "You are a support agent for Acme. ..."   # your long instructions

client = Oragon(model="qwen2.5-1.5b", context_size=16384, warm_prompt=INSTRUCTIONS)
client.chat.act(
    messages=[
        {"role": "system", "content": INSTRUCTIONS},     # the same text, unchanged
        {"role": "user", "content": "Where is my order 1042?"},
    ],
    tools=[order_status],
)
```

| You are | Use |
|---|---|
| Building an agent with the SDK | `warm_prompt=` |
| Connecting an agent or a coding tool through `oragon serve` | `--remember-prompt` (0.1.16 and later): it saves the instructions the app sends and loads them at the next start |

Put what changes, such as the date or a name, last: reuse stops at the first
difference. Using a coding agent? [Set up opencode](docs/integrations.md#use-it-in-opencode).

## Speech and voice

Private voice agents on your own hardware: speech to text, text to speech
and voice calls in one install. On your own machine, the audio never leaves it.
Speech is English only for now.

```python
transcript = client.audio.transcribe("meeting.wav")   # WAV, MP3, M4A, FLAC, Ogg or Opus
print(transcript.text)
```

![A WAV file becomes text with timed segments](docs/media/transcribe.gif)

Text to speech and voice calls:

```python
client.audio.speak("Your order ships on March 3rd.").save("order.wav")

from oragon.voice import LocalAudio   # pip install "oragon[voice]"

def find_table(people: int, time: str) -> str:
    """Find a free table."""
    return f"a table for {people} at {time}, by the window"

with client.voice.open(instructions="You book tables at Mama's Kitchen.", tools=[find_table]) as call:
    with LocalAudio(call):            # this computer's microphone and speaker
        for event in call.events():
            if event.type == "reply_text":
                print(event.text)
```

A restaurant's phone line that books tables:

| The caller | The agent |
|---|---|
| "A table for four at 8pm?" | Usually runs `find_table`, then answers out loud |
| Talks over it | Goes quiet, typically in about 0.1 s, and listens |
| Says "mm-hm" | Usually keeps talking |
| Pauses to think | Usually waits until they have finished |

What happened when we ran it (`qwen2.5-1.5b`): the caller said "Hi, can I book a
table for four people at 8 p.m. tonight?"; the agent called
`find_table(4, "8 p.m.")` and said "I found a table for four people at 8 p.m. by
the window. Would you like to proceed with this booking?"

![client.audio.speak turns a sentence into a WAV file](docs/media/speak.gif)
![A voice call as its event stream: the caller's words, then the spoken reply's text](docs/media/voice-call.gif)

**Speech and voice run on the CPU. No GPU needed.** Every Oragon speech
figure here was measured on the CPU:

| Voice on the CPU | Apple M4 laptop | Linux, 4 CPUs (x86-64)¹ |
|---|---|---|
| Speech to text: time to transcribe one minute of audio | 1.8 s | 8.1 s |
| Speech to text: words wrong, out of 100 | 7.3 | 7.8 |
| Text to speech: audio made each second | 9.3 s | 1.9 s |
| Text to speech: wait before you hear it | 0.16 s | 1.9 s |

¹ Measured on an older version, 0.1.10 (the M4: 0.1.11), and not rerun since.
[Details](benchmarks/README.md#speech-and-voice-on-the-cpu).

![Voice on the CPU, Apple M4: Oragon on the CPU only, Ollama on the Apple GPU: speech to text word errors 7.3% and 8.1%, speed 33.6 and 14.0 times real time; text to speech first word heard 158 and 187 ms, speed 9.3 and 44.0 times real time; each side's speech transcribed back with no word errors by Oragon, 1.6% and 0% by Ollama](docs/media/voice-vs-ollama.svg)

Apple M4: Oragon on the CPU, Ollama on the Apple GPU (its voice runs only
there). Oragon transcribes with fewer errors, 2.4× faster, and speaks its
first word sooner. Once speaking, Ollama is faster. Method: [benchmarks/voice.py](benchmarks/voice.py).

| Voice agent, full duplex, Apple M4 (speech on the CPU, chat model on the GPU) | p50 | p95 |
|---|---|---|
| You stop talking, then the agent's first word | 746 ms | 808 ms |
| You talk over the agent, then it goes quiet | 97 ms | 100 ms |
| You stop, then it answers the new question | 656 ms | 757 ms |

Ollama has no voice agent. Method: [benchmarks/voice_agent.py](benchmarks/voice_agent.py).

Guides: [speech](docs/speech.md), [voice](docs/voice.md),
[phone calls](docs/phone-calls.md), [browser calls](docs/browser-calls.md).

## Chat: answers your code can trust

| You ask for | You get |
|---|---|
| `response_schema=` | Data that matches the schema, or `ExtractionError` |
| `response_format={"type": "choice", ...}` | Exactly one of your labels, or `matched=False` |
| `DocumentQA(...).ask()` | An answer from your documents, often with the passage it came from, or `refused=True` when they don't cover it |

![An invoice sentence comes back as JSON that matches the schema](docs/media/structured.gif)
![Four support messages each get one team label, and an off-topic one goes to a person](docs/media/decide.gif)
![A handbook question gets a cited answer, and a question it does not cover is refused](docs/media/documents.gif)

**A handbook bot that won't make things up:**

```python
from oragon.rag import DocumentQA, EngineRetriever, ingest

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B, embed_model="embed-small")
docs = EngineRetriever(index="handbook")
ingest(["handbook.md"], docs)
qa = DocumentQA(client, model=LocalModel.QWEN2_5_1_5B, retriever=docs)

qa.ask("How many vacation days do new hires get?").text   # for example "New hires receive 25 vacation days per year."
qa.ask("What is the CEO's salary?").refused               # usually True: the handbook doesn't say
```

**Orders from customer messages:**

```python
from oragon import system, user

ORDER = {"type": "object", "required": ["customer", "product", "quantity", "is_order"],
         "properties": {"customer": {"type": "string"}, "product": {"type": "string"},
                        "quantity": {"type": "integer"}, "is_order": {"type": "boolean"}}}

order = client.chat.generate(
    messages=[system("is_order is true only if they ask to buy something."),
              user("Hi, it's Ada. Can I get 2 blue shirts, size M?")],
    response_schema=ORDER)
# for example {'customer': 'Ada', 'product': 'blue shirts', 'quantity': 2, 'is_order': True}
```

Every reply has exactly these fields and types. The values are the model's
reading of the message: a small model can misread one (in our test, a thank-you
note came back with `is_order` true), so check before you act on it.

Guides: [structured output](docs/structured-output.md),
[documents](docs/documents.md).

## What you get

| | Your own model server¹ | Oragon free | Oragon paid |
|---|:---:|:---:|:---:|
| Chat and streaming | ✅ | ✅ | ✅ |
| Tool calling | ✅ | ✅ | ✅ |
| Open models and your fine-tunes | ✅ | ✅ | ✅ |
| Checked JSON | ✅ | ✅ | ✅ |
| Label decisions | ✅ | ✅ | ✅ |
| JSON enforced while writing | ✅² | ✅ | ✅ |
| Document answers with citations | ✅ | ✅ | ✅ |
| Document answers checked against their sources | ❌ | ✅⁵ | ✅ |
| Tool calls made only when the request needs one | ❌ | ✅ | ✅ |
| Embeddings | ✅ | ✅ | ✅ |
| Rerank | ✅ | ✅ | ✅ |
| MCP tools | ✅ | ✅ | ✅ |
| Speech to text | ✅ | ✅ | ✅ |
| Live speech | ❌ | ✅ | ✅ |
| Speech tidy | ❌ | ✅ | ✅ |
| Text to speech | ✅ | ✅ | ✅ |
| Voice agents | ❌ | ✅ | ✅ |
| Phone calls | ❌ | ❌ | ✅ |
| Browser calls | ❌ | ❌ | ✅ |
| Many requests at once | ✅³ | ✅ | ✅ |
| Turns away work it cannot start in time, with a retryable "busy" | ❌ | ✅ | ✅ |
| Input too long for the model raises `ContextOverflowError` instead of being cut | ✅⁶ | ✅ | ✅ |
| More than 16 lanes | ✅³ | ❌ | ✅ |
| One model for all processes | ✅ | ❌ | ✅ |
| Sealed models | ❌ | ❌ | ✅ |
| Usage records and audit export | ❌ | ❌ | ✅ |
| OpenAI-compatible API | ✅ | ✅ | ✅ |
| Fully offline | ✅ | ⚠️⁴ | ✅ |
| `doctor`, `bench`, `eval`, OpenTelemetry | ✅ | ✅ | ✅ |

¹ Ollama, vLLM, LM Studio, the llama.cpp server or a cloud API, through `base_url`.
² When the server takes JSON schemas, as Ollama, the llama.cpp server, vLLM,
LM Studio and OpenAI do. The SDK checks the output either way.
³ In the server's own way: vLLM batches; the llama.cpp server and Ollama run
parallel slots.
⁴ Free chat and speech check in about once a week. Between check-ins, chat
works offline for up to 10 days (37 once the computer is connected to a free
account) and speech for up to 10; the first use needs the internet. Fully
offline needs a paid licence.
⁵ 5,000 a month with a free account; after that, answers keep coming,
unchecked, until the 1st.
⁶ Before sending, when the server reports its context size. If a server cuts
the input anyway, the SDK warns you when it can tell.

Up to 16 lanes free; more than 16 needs a paid plan.

![Oragon and Ollama feature by feature: voice (speech to text, live speech, speech tidy, text to speech, voice agents, phone calls, browser calls), answers (chat and tools, JSON to a schema, embeddings, tool calls only when needed, label decisions, cited document answers, answers checked against their sources) and production (lanes, turning away work it cannot start in time, API key, metrics, answer cache, warm prompt, shared model, offline, Linux and Docker, sealed models, usage records)](docs/media/capabilities-vs-ollama.svg)

Each Ollama answer was checked against its own documentation; the sources
are in [benchmarks/results/capabilities-vs-ollama.json](benchmarks/results/capabilities-vs-ollama.json).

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

The SDK and this repository are Apache 2.0. On macOS (Apple silicon) and Linux
the free engine comes inside the package: no compiler, no API key, nothing to
download on first run. It is free under the [Oragon licence](LICENSING.md).

## Many requests at once

```mermaid
flowchart LR
    requests(["Requests"]) --> lanes["Lanes<br/>run side by side, batched"]
    lanes -->|"all lanes busy"| queue["Bounded queue<br/>waits its turn"]
    queue -->|"queue full"| busy["429 at once<br/>the SDK retries"]
```

A request that cannot start in time gets a `429` at once, and the SDK
retries it. Up to 16 lanes free; more than 16 needs a paid plan. See [docs/many-requests.md](docs/many-requests.md).

Each server set to 16 requests at once. On NVIDIA, Oragon runs a 16-bit model
and Ollama its 4-bit file. In text per second, every request on the M4
shares one 1,577-token system prompt; on the T4 no prompt is shared:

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

![Apple M4 GPU: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once, the first request with a long prompt, a repeated question and JSON to a schema](docs/media/benchmark-vs-ollama.svg)

**NVIDIA T4 GPU**

![NVIDIA T4 GPU, one at a time: Oragon (Qwen2.5-0.5B, 16-bit) and Ollama (qwen2.5:0.5b, 4-bit), both at 16: total tokens per second at 1 to 32 requests at once (171 and 239 at 1, 2,080 and 743 at 16, 2,021 and 771 at 32), time to first token, and peak memory (4.9 and 1.5 GB)](docs/media/benchmark-vs-ollama-t4.svg)

Different files: Oragon runs the full 16-bit model, Ollama its 4-bit file. A
4-bit file is smaller and quicker to read, and usually less accurate, most of
all on small models. At
16 at once, Oragon writes 2.8× more text per second; for one request alone,
and for start-up, Ollama is faster.

**Apple M4, CPU only**

This chart is chat. Speech to text and text to speech on the CPU:
[Speech and voice](#speech-and-voice).

![Apple M4, CPU only: Oragon with 16 lanes and Ollama with 16 parallel, same model file, one at a time: tokens per second and first-token time at 1 to 32 requests at once, 2,000 requests at once (Ollama left 1,540 unanswered after 10 minutes), the first request with a long prompt, a repeated question and JSON to a schema](docs/media/benchmark-vs-ollama-cpu.svg)

![Answer quality on the same model files: tool calls right out of 115 for six small models, and, for four of them, document questions refused when the passage lacks the answer and answered right when it has it, out of 100](docs/media/quality-vs-ollama.svg)

Same model files. Oragon gets more tool calls right on 5 of 6 models, and
says "not in the documents" more often when the answer isn't there (4 of 4).
Ollama answers more of the questions the documents do cover (2 of 4).
[Every case](benchmarks/README.md#answer-quality).

![python -m oragon bench measures a running server at 1, 2, 4 and 8 requests at once](docs/media/bench.gif)

Every number we publish comes from a script in [benchmarks/](benchmarks/),
with the machine it ran on. Run them on yours.

## One server, many apps

A clinic runs one Oragon server for two apps: a chatbot on its website, open
to the public, and a staff tool. Each app gets its own key and its own limits,
so a busy website never slows the staff down.

`keys.json`:

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

```python
from openai import OpenAI

bot = OpenAI(base_url="http://clinic-server:8080/v1", api_key="web-chat-key")
staff = OpenAI(base_url="http://clinic-server:8080/v1", api_key="staff-key")
```

| What happens | Why |
|---|---|
| 500 visitors at once: the chatbot runs 2 answers at a time, the rest wait their turn | `max_inflight: 2`, so the staff tool always finds room |
| A bot sends 1,000 requests a minute: past 60, each is refused with how long to wait | `requests_per_minute: 60` |
| No key, or a wrong one | refused (401) |
| The website key leaks | delete its line and restart; the staff tool keeps working |
| On a paid plan | usage shows per app on the Deployment page |

See [docs/http-api.md](docs/http-api.md#one-key-per-app).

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
| Linux on Intel or AMD processors (x86-64): Ubuntu 20.04+, Debian 11+, Red Hat 8+ (and Rocky, Alma, Fedora) | ✅ NVIDIA (CUDA); other GPUs through Vulkan | ✅ |
| Linux on ARM processors (arm64: AWS Graviton, Ampere, Raspberry Pi), same systems | CPU only for now | ✅ |
| Windows | not yet | not yet |

Python 3.9 to 3.13. No GPU needed; one is used when it is there. On NVIDIA
GPUs: `pip install "oragon[gpu]"`, then
`oragon serve MODEL --gpu auto`. Servers,
Docker, Kubernetes and offline sites: [docs/deploy.md](docs/deploy.md) and
[deploy/](deploy/).

## Learn more

| | |
|---|---|
| Documentation | [sdk-app.oragonlabs.com/docs](https://sdk-app.oragonlabs.com/docs) |
| What changed in each release | [CHANGELOG.md](CHANGELOG.md) |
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
