# Oragon

**Run AI models inside your own software**: on a laptop, your own server or
your own datacenter, CPU or GPU. With Oragon's engine, your prompts, answers
and audio never leave the machine.

```sh
pip install oragon
```

That is the whole install: no compiler, no separate installer, no API key. The
first run fetches the engine once, checked and kept on disk. No account for
chat either, until a computer
has used 10 million chat tokens; speech starts with a 50-hour free trial (see
[Pricing](#pricing)).

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_0_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

`model=` takes any model, not just the catalog: Llama, Mistral, Qwen, Phi,
SmolLM and more, and your own fine-tunes.

```python
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")  # a GGUF on Hugging Face
Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")                # a file on disk
Oragon(engine=Engine.EMBEDDED, model="my-finetune")                           # your own, imported once
```

A model in its original Hugging Face format (`.safetensors`), such as the
folder your fine-tuning run wrote, is converted for you:
`oragon import ./my-finetune/`, or `oragon import <org/repo>` straight from
Hugging Face. See [Use any model, or your own](#use-any-model-or-your-own).

It does speech too. The same client turns a recording into text, and the
audio never leaves the machine:

```python
transcript = client.audio.transcribe("voice-note.opus")
print(transcript.text)
```

The model loads once and stays ready, so the second request does not pay for
the first one's startup. Requests run side by side: up to four at once for free,
and more than four on a paid plan. When more arrive than can run, they wait
in a queue instead of failing.
[How that works](#many-requests-at-once).

## Already running Ollama, vLLM or LM Studio?

Point Oragon at it. Nothing is downloaded and nothing is sent to Oragon.

```python
client = Oragon(base_url="auto")   # finds the server running on this machine
client = Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")
```

You get the same calls on any server that speaks the OpenAI API: checked
JSON, label decisions, tools and MCP servers, document answers with
citations, one set of typed errors, and a warning instead of a silently cut
prompt. `oragon doctor` lists every server on the machine and what each one
can do, and `oragon bench` and `oragon eval` test any of them.
`client.capabilities` says what that server cannot guarantee that Oragon's
engine does: output enforced while the model writes, many requests at once,
and live speech.

## Why Oragon

- **It tells you when it doesn't know.** You get valid data or a clear error,
  the exact label you asked for or "no match", a cited answer or an honest
  refusal. Never a guess dressed up as an answer.
- **It fails like production software.** Every error is a typed exception that
  says whether it is safe to retry. Memory is checked before a model loads,
  and context length before a word is generated.
- **It handles many requests at once.** Requests are batched together, shared
  prompts are cached, extra requests wait in a bounded queue, and a request
  turned away is retried for you.
- **Any model, including your own.** Llama, Mistral, Qwen, Phi, SmolLM and
  more, from Hugging Face or a file. Your fine-tunes, in their original
  format, are converted for you. [Use any model](#use-any-model-or-your-own).
- **It listens, too.** Speech to text from recordings or a live microphone,
  in English, on the same engine. The audio never leaves the machine.
  [Transcribe speech](#transcribe-speech).
- **It runs anywhere.** The same code works on a laptop, a server or a GPU.
  Moving between them is a setting, not a rewrite.
- **Your data stays yours.** With Oragon's engine, your prompts, answers and
  audio never leave the machine; with your own server, they go only to it.
  The free tier sends usage counts once a week; the full list of what touches
  the network is [below](#your-data).

## Quick start

```sh
oragon try                # download a small model and chat with it
oragon try --tunnel       # the same chat at a public HTTPS link; open it on your phone
oragon try extract        # turn text into validated JSON
oragon try rag            # ask questions about your documents
oragon serve              # run an OpenAI-compatible API, with a browser playground
oragon doctor             # check what this machine can run
```

The chat runs against a live OpenAI-compatible API the whole time, so any
OpenAI client in any language can join in while it is up.

The first run downloads the engine and the model. Disk space is checked first,
progress is shown, and every file is verified. Every later run finds them on
disk. To fetch ahead of time (CI images, air-gapped machines), run
`oragon download engine`, `oragon download qwen2.5-0.5b`, and
`oragon download oragon-speech-english-v2` for speech to text; `oragon models`
lists every model you can fetch, Oragon's own first. Set
`ORAGON_AUTO_DOWNLOAD=0` to keep the SDK off the network on its own; a
missing engine or model then becomes a clear error that names the download
command. What it still sends (the check-ins) is listed under
[Your data](#your-data). For a
machine with no internet at all, an offline bundle carries the engine, or
point `ORAGON_SERVE_BIN` at one.

If anything goes wrong, `oragon doctor` reports the platform, memory, engine,
models and settings in one paste. `ORAGON_DEBUG=1` turns on detailed logging.

## The browser playground

`oragon serve` also serves a playground page from the engine itself. Open
`http://127.0.0.1:8080/` in a browser and you get:

- **a chat pane** to talk to the model, with starter prompts to click and
  the speed of each reply,
- **a structured-output demo** that turns text into validated JSON, with
  ready-made examples,
- **a "Build with it" tab** with code that points at your engine, ready to copy,
- **a live console** showing what the engine is doing right now: tokens per
  second, lanes in use, requests waiting, requests answered, time to first
  word, how much of each prompt came from cache, and how full the cache and
  GPU memory are.

The page uses nothing from the internet, so it works the same on an
air-gapped machine. When the server needs a token, the link `oragon serve`
prints already carries it. With `--tunnel`, it also prints a public playground
link you can send to someone.

## Many requests at once

Oragon is built to serve traffic, not one chat window. This is what happens
when requests pile up, in order:

1. **Several run at the same time.** The engine has *lanes*, and each lane
   generates one request at a time. **Up to 4 lanes are free**, in every
   install. **More than 4 needs a paid plan.** Requests in different lanes are
   batched into the same passes over the model, so four requests cost far
   less than four times one. A long prompt is read in chunks, so it cannot
   freeze the others.
2. **Shared prompts are computed once.** Requests that start with the same
   text, such as a shared system prompt, share its cache across lanes. In one
   test, eight agents sharing an instruction went from 11 s to 2.2 s.
3. **The rest wait in a queue.** When every lane is busy, a new request waits
   and starts as soon as a lane frees up. Nothing is dropped, and nothing is
   cut off partway through an answer.
4. **The queue has limits, so it cannot sink the machine.** By default it
   holds 256 requests per lane, capped by a memory budget sized from free RAM.
   It also has a time limit: a request that would wait more than 60 seconds is
   turned away when it arrives, instead of being answered a minute late.
5. **A request that is turned away is never half-done.** It gets an immediate
   `overloaded` answer and nothing was generated, so sending it again is safe.
6. **The SDK retries it for you.** A turned-away request is retried
   automatically, up to three times, with short randomized pauses (about two
   seconds in total) so a thousand callers do not all retry at once. Streams
   are retried too: a refusal always comes before the first word, so a retry
   never repeats output. You only see `EngineBusyError` when the overload
   lasts. Before that, an `EngineBusyWarning` on requests that *succeeded*
   tells you pressure is building while you can still act on it.
7. **Over HTTP, it is a `429`.** The API returns the status OpenAI clients
   already understand, so the official OpenAI libraries retry it on their
   own. A server that is shutting down returns `503`, finishes what is
   running, and then exits.

On a GPU, the same rules cover memory. New work is turned away before the card
fills, while running requests finish, so there is no out-of-memory crash to
recover from. A request whose prompt and answer would not fit the cache waits
for room instead of being started and pushed out halfway.

You can change all of it. On the free tier, `lanes` goes up to 4: asking
for more runs with 4 and says so. It is not an error, and nothing else
changes. A paid plan raises the limit.

```python
client = Oragon(
    engine=Engine.EMBEDDED,
    model=LocalModel.QWEN2_5_1_5B,
    lanes=4,             # up to 4 lanes free; more than 4 needs a paid plan
    max_queue=512,       # how many may wait for a lane
    max_queue_wait=10,   # seconds a caller will wait; 0 = always wait, never turn away
)

client.stats()   # lanes busy, requests waiting, queue limits, cache reuse
client.ping()    # health check; answers between words, even when busy
```

`AsyncOragon` has the same behaviour: `asyncio.gather` over many calls
really does overlap, and the engine batches them. Over HTTP, the same
figures are at `/metrics` (Prometheus) and `/v1/status` (JSON).

Measured on a 16 GB laptop with no GPU, at 16 lanes: 16 requests at once,
each streaming at about 15 tokens/s, with the first word in 1.2 s (2.1 s for
the slowest). Up to 4 lanes are free; more than 4 needs a paid plan. In a
flood of 6,000 requests arriving at the same instant, every one was either
answered or told `overloaded` right away. None were left hanging.

## What you can do

Everything in this section is free, except `Engine.SHARED`.

### Three engines, one API

```python
Oragon(engine=Engine.EMBEDDED, model=...)   # loads the model once, for this client
Oragon(engine=Engine.SHARED,   model=...)   # loads the model once, for the whole machine (paid)
Oragon(engine=Engine.HOSTED,   model=...)   # the Oragon API (not available yet)
```

All three have the same `generate()`, the same response type and the same
errors, so where the model runs is a deployment choice, not a rewrite.

### Get structured data

Pass a schema. You get data that matches it, or an `ExtractionError`,
nothing in between.

```python
rows = client.chat.generate(
    model=LocalModel.QWEN2_5_1_5B,
    messages=[user(invoice_text)],
    response_schema={"type": "array", "items": {
        "type": "object",
        "required": ["date", "amount"],
        "properties": {"date": {"type": "string"}, "amount": {"type": "number"}},
    }},
)
```

The schema is enforced while the model writes, so output that would break it
cannot be produced.

### Make a decision

You get back one of the labels you offered, or `matched=False`. It is never
stretched to fit the closest-looking label.

```python
decision = client.chat.generate(
    model=LocalModel.QWEN2_5_1_5B,
    messages=[user("Is 'J. Smith' the same person as 'John Smith'?")],
    response_format={"type": "choice", "choices": ["SAME", "DIFFERENT"]},
)
print(decision.choice, decision.matched)
```

For harder calls, `Settings(thinking=True)` shows the model its own answer and
asks it to check. Its first answer is the floor, so this cannot do worse than
leaving it off:

```python
decision = client.chat.generate(
    model=LocalModel.QWEN2_5_1_5B,
    messages=[user("Meeting started 9:45, ran 100 min. Over before noon?")],
    response_format={"type": "choice", "choices": ["YES", "NO"]},
    settings=Settings(temperature=0.0, thinking=True),
)
print(decision.reason)   # the reasoning, for your audit log
print(decision.choice)   # the verdict, for your code
```

### Use tools

Give it plain Python functions and `act()` runs the whole loop for you. The
tool's description is read from its signature, type hints and docstring.

```python
def get_weather(city: str) -> dict:
    """Current weather for a city."""
    return {"city": city, "temp_c": 22}

reply = client.chat.act(
    model=LocalModel.QWEN2_5_1_5B,
    messages="What's the weather in Lagos?",
    tools=[get_weather],
)
print(reply.choices[0].message.content)
```

- If a tool fails, the model sees the error and tries again.
- Pass `messages` as a list and the conversation is kept, so you can answer a
  follow-up question and carry on.
- Several tool calls in one round run in parallel.
- `on_tool` and `on_round` let you watch what it does.

Prefer to run the loop yourself? `generate(tools=...)` uses the same format as
the OpenAI client.

### Ask questions about your documents

```python
from oragon.rag import DocumentQA, EngineRetriever, ingest

retriever = EngineRetriever()
ingest(["handbook.md", "policy.pdf"], retriever)

qa = DocumentQA(client, model=LocalModel.QWEN2_5_1_5B, retriever=retriever)
result = qa.ask("How many vacation days do new hires get?")

if result.refused:
    print("The documents don't say.")
else:
    print(result.text)               # with citations like [1]
    for hit in result.sources:       # the exact place in each file
        print(hit.chunk.source, hit.chunk.start, hit.chunk.end)
```

It searches by words and by meaning, entirely on your machine. A small
embedding model runs inside the same engine, so there is no second service to
run. If nothing relevant is found, it refuses instead of guessing, and a
citation the model made up is flagged rather than quietly fixed.

### Transcribe speech

```python
from oragon import SpeechModel

transcript = client.audio.transcribe("voice-note.opus", model=SpeechModel.ENGLISH_V2)
print(transcript.text)

with client.audio.live() as session:      # audio as it is captured
    for chunk in microphone():
        session.send(chunk)
        for event in session.poll():
            if event.type == "final":
                print(event.text)
```

English, written down as spoken. Recordings in WAV, MP3, M4A, FLAC, Ogg or
Opus (a WhatsApp voice note), or raw audio; live sessions give partial captions, an early transcript
the moment the speaker pauses, and each final in the order spoken. The audio
never leaves the machine.

- **No chat model needed.** `Oragon(engine="embedded")` with no `model` loads
  only the speech model, which is downloaded the first time you use it.
- **Voice agents.** `session.pause()` and `session.resume()` stop listening
  while your agent speaks. `AsyncOragon` has the same calls, with `await`.
- **Timed segments.** Every transcript has `segments` with start and end
  times, for captions and for finding a moment in a recording.
- **Its own lanes.** Speech runs beside chat, not in its queue: up to 4 lanes
  free; more than 4 needs a paid plan. Each computer gets a 50-hour free
  trial with no account; after that, a free account gives your connected
  computers 10 hours a month. It needs internet to start;
  once started, it keeps working offline.
  Only speech is counted, never silence, and every result says how much
  (`speech_seconds`). See [Pricing](#pricing).
- **Over HTTP too.** Once the speech model is on disk
  (`oragon download oragon-speech-english-v2`), `oragon serve` answers OpenAI's
  `/v1/audio/transcriptions`, with SRT and VTT captions, so code written for
  OpenAI's speech API works by changing the address. Live sessions run over a
  WebSocket at `/v1/audio/live`.

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=oragon-speech-english-v2 -F response_format=srt
```

### Speak

```python
speech = client.audio.speak("Your order ships on March 3rd.", voice="af_heart")
speech.save("order.wav")
```

English text in a natural voice, made on your machine: 16-bit PCM at 24 kHz,
or WAV. `speak_stream()` plays the first words while the rest is made, and
`client.audio.voices()` lists the voices. Numbers, dates and amounts are read
as people say them. Over HTTP it is OpenAI's `/v1/audio/speech`. Up to 4
lanes free; more than 4 needs a paid plan.

### Voice calls

```python
from oragon.voice import LocalAudio   # pip install "oragon[voice]"

with client.voice.open(instructions="You book tables at Mama's Kitchen.") as call:
    with LocalAudio(call):            # this computer's microphone and speaker
        for event in call.events():
            if event.type == "reply_text":
                print(event.text)
```

An agent that listens and answers out loud. Talk over it and it stops to
listen; it waits while you pause to think; it remembers only what you heard.
It can call your tools while it talks. With a paid plan the engine also
answers phone numbers (Twilio, Telnyx, Vonage or a SIP trunk), holds calls
with a web page, and places calls (`client.voice.dial()`).

### Stream and run async

```python
for chunk in client.chat.generate(model=..., messages=[...], stream=True):
    if isinstance(chunk, str):
        print(chunk, end="", flush=True)
```

```python
from oragon import AsyncOragon

client = AsyncOragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = await client.chat.generate(model=..., messages=[...])
```

### Long conversations

A conversation too long for the model raises `ContextOverflowError` before
anything is generated. It is never silently cut. Pass `overflow="slide"` to
drop the oldest turns instead (the system prompt is kept):

```python
client.chat.generate(model=..., messages=history, overflow="slide")
```

### Fast without tuning

- **Tuned to your machine.** On first run the engine measures this machine
  and sizes its own work to match. The measurement is saved, so it happens
  once.
- **Prompt reuse.** A shared system prompt or a growing conversation is read
  from cache rather than recomputed. Watch `reply.usage.cached_tokens` climb.
- **Warm start.** `Oragon(warm_prompt=SYSTEM_PROMPT)` reads a long standing
  instruction at startup, so even the first request is fast: 10 s down to
  0.5 s in our test.
- **Conversations that survive a restart.** Pass `session="..."` and a
  conversation's computed state is kept on disk. The next request only
  processes what is new. The answer is the same with or without it.
- **Repeated questions answered instantly.** `oragon serve --cache auto` (or
  `Oragon(answer_cache="auto")`) answers a request it has already answered,
  word for word, without generating it again: under a millisecond instead of
  seconds. Only exact matches are served. `--cache measure` reports how much
  it would save on your traffic before you turn it on. Off by default.
- **Speculative decoding.** On by default where answers repeat their input
  (extraction, quotes, code edits): up to 2.4× on a 1.5B model, with nothing
  proposed for prose. `draft_model=` adds a small model for a large one, up
  to 1.56× on a 3B. Both check whether they help on your machine and switch
  themselves off when they would not. `draft_tokens=0` turns drafting off;
  a seeded request above temperature 0 is never drafted from its own text.

`oragon doctor` tells you what this machine will do before you choose a model:
its measured memory speed, the generation speed to expect from each model, and
how much context each one has room for.

### Use any model, or your own

Oragon is not tied to one model family. Llama, Mistral, Qwen, Phi, SmolLM and
more run on it. The catalog (`LocalModel`) is a shortcut of tested names, not
a limit. `model=` also takes:

```python
from oragon import Oragon, Engine, user

# Any GGUF model on Hugging Face. Downloaded the first time, checked, then reused.
client = Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")

# Pick a size after a colon: compact (the default), balanced or accurate.
client = Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF:accurate")

# A model file you already have.
client = Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")

reply = client.chat.generate(messages=[user("Hello!")])
```

For a private or gated repository, set `ORAGON_HF_TOKEN` (or `HF_TOKEN`) to a
read token.

**Models in their original format, and your own fine-tune.** You do not need
a GGUF file. Import a model in its original Hugging Face format (`config.json`,
`.safetensors` weights, sharded or not, and the tokenizer), once:

```sh
oragon import ./my-finetune/                        # the folder your training run wrote
oragon import HuggingFaceTB/SmolLM2-135M-Instruct   # or a repository, straight from Hugging Face
oragon import my-finetune.gguf                      # a GGUF file works too
# imported. Use it as model="my-finetune"
```

Then use it by name, like any catalog model:

```python
client = Oragon(engine=Engine.EMBEDDED, model="my-finetune")
```

```sh
oragon serve my-finetune           # the same model behind the OpenAI-compatible API
```

It is converted and optimized for you, and your original file is never
changed. Full-precision weights are made smaller for serving; pass
`--quant compact`, `balanced` or `accurate` to choose, or `--quant none` to keep the
file as it is. If a model cannot be converted correctly, it is refused with
the reason. Converting the original keeps the model's own tokenizer and chat
format, so a fine-tune is prompted the way it was trained;
`oragon template my-finetune` shows exactly what it sends.

### Serve it over HTTP

```sh
oragon serve                               # this machine only: 127.0.0.1:8080
oragon serve --expose                      # other machines on your network
oragon serve --tunnel                      # anyone: a public HTTPS link
```

`--expose` and `--tunnel` create an access token for the run unless you pass
`--auth-token`. Any OpenAI client, in any language, can now use your model:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=TOKEN)
client.chat.completions.create(model="qwen2.5-1.5b", messages=[...])
```

| Route | What it is |
|---|---|
| `/` | the [browser playground](#the-browser-playground) |
| `/v1/chat/completions` | chat, with streaming, tools and `response_format` |
| `/v1/embeddings` | vectors, for a vector database you already run |
| `/v1/audio/transcriptions` | speech to text from a recording, as OpenAI's audio API takes it; `srt` and `vtt` captions too |
| `/v1/audio/live` | a live speech session over a WebSocket: audio in, transcripts out as the speaker talks |
| `/v1/models` | what is loaded |
| `/health` | liveness |
| `/v1/status`, `/metrics` | load, queue and cache figures (behind the token, when one is set) |

When the engine cannot do something, it says so instead of improvising.
Asking for a model it has not loaded is a `404`, not a quiet swap. Binding to
a network address without a token is refused at startup.

### Handle errors

All errors share a base class, `ApiError`, and say whether a retry is safe.

```python
from oragon import (
    ApiError, ContextOverflowError, EngineBusyError, EngineDiedError,
    EngineTimeoutError, ExtractionError, InsufficientMemoryError,
    MalformedRequestError, EmptyPromptError, InferenceError,
    AudioError, SpeechUnavailableError, SpeechAllowanceError,
    CheckinRequiredError, LiveSessionEndedError,
)
```

| Error | What it means |
|---|---|
| `MalformedRequestError` | A setting or message the engine cannot use, such as a negative `max_tokens`. Nothing was generated |
| `EmptyPromptError` | No message has any text in it; send at least one |
| `InferenceError` | Generation itself failed; the engine resets for the next request |
| `EngineBusyError` | Still overloaded after the automatic retries. Nothing was started; retry later |
| `InsufficientMemoryError` | The model will not fit. Caught before loading, not a crash |
| `ContextOverflowError` | The conversation is too long; see `overflow="slide"` |
| `ExtractionError` | The output still did not match your schema after one corrected retry |
| `EngineDiedError` | The engine stopped mid-request; the next call starts a new one |
| `EngineTimeoutError` | The request took longer than your timeout |
| `SignupRequiredError` | This computer has used its free chat tokens; connect it to a free account |
| `AudioError` | The audio could not be read, or the recording is too long |
| `SpeechUnavailableError` | No speech model on this computer and downloads are off; run `oragon download oragon-speech-english-v2` |
| `SpeechAllowanceError` | This month's free speech is used; says when it starts again |
| `CheckinRequiredError` | Free chat or speech needs its check-in and the computer is offline; connect and retry |
| `LiveSessionEndedError` | A live session closed after going quiet or running too long; open a new one |

### See what your app did, locally

Every request is summarized into a store on this machine: timings, token
counts, models, error codes, tool names. Prompts and answers are never
stored, and nothing is ever uploaded.

```sh
oragon stats             # last 7 days: latency, error rates, tool calls
oragon stats --json
oragon obs clear         # delete the store; always safe
```

`ORAGON_OBSERVABILITY=0` turns recording off entirely.

### More

- **Reproducible answers:** `Oragon(reproducible=True)`: an answer never
  depends on what was asked before it.
- **Audit export:** `oragon audit export --format jsonl` (or `cef`) for your
  audit system.
- **See a model's chat template:** `oragon template qwen2.5-1.5b`.
- **Free tier status:** `oragon status`: chat tokens counted and free speech
  left on this computer, read offline.
- **LangChain:** `pip install 'oragon[langchain]'`, then
  `from oragon.llm import OragonChat`.

## Servers and GPUs

The same engine runs on a server or in a datacenter.

```sh
pip install "oragon[gpu]"          # Linux, Python 3.10+, an NVIDIA driver
oragon serve Qwen/Qwen2.5-1.5B-Instruct --gpu auto --expose
```

The engine starts a GPU model server ([vLLM](https://github.com/vllm-project/vllm),
Apache 2.0, used as it ships), waits for it to load, and serves the API in
front of it. Typed errors, the queue, licensing and document search all
stay the same.

- **Tuned to the card.** `--gpu-profile auto` (the default) reads the card's
  memory and sets itself up. `small`, `balanced` and `throughput` choose
  explicitly.
- **It does not thrash.** If the GPU starts running out of room, the engine
  admits fewer requests until it recovers, instead of slowing everyone down.
- **It reserves before it starts.** A request is only started when its prompt
  and answer fit. Otherwise it waits for a running one to finish.
- **It restarts itself.** If the model server crashes, it is replaced, and
  queued requests wait for it.

**On CPU servers**, `--shared-cache auto` sizes one shared cache from the free
memory. Requests that share a prompt store it once, so more lanes fit in the
same memory, and requests that do not fit wait instead of failing. None of
this changes an answer.

**Running several machines?** Each response carries an `X-Oragon-Affinity`
header. Route on it, and requests with the same system prompt land on the
machine that already has it cached. Several machines then behave like one
deployment instead of several cold starts.

No GPU is required. CPU is a first-class path, not a fallback. If a GPU is
there it is used automatically; pass `cpu=True` to force CPU and compare.

## Benchmarks

Measured, not estimated. CPU figures come from a 16 GB MacBook (Apple M4)
running `qwen2.5-1.5b`, the smallest machine Oragon is built for. Servers do
better.

### Oragon on its own

| Test | Result |
|---|---|
| 16 requests at once, CPU only, 16 lanes (paid) | each gets 15 tokens/s, first word in 1.2 s (slowest 2.1 s) |
| 16 requests at once, one Tesla T4 GPU | 224 tokens/s total, slowest request still 59.9 tokens/s |
| 6,000 requests at the same instant | every one answered or told "busy", none left hanging |
| 600,000 requests in three floods, never restarted | 0 lost, 0 unexplained errors, memory flat, health check in 0.02 ms |
| First request with a long system prompt | 10 s → 0.5 s when warmed at startup |
| 8 agents sharing one prompt | 11 s → 2.2 s with caching |
| The same question asked again, answer cache on (0.5B model) | 0.5 ms instead of 1.3 s |
| Document search over 10,000 passages | 7 ms per search; 150 of 150 citations pointed at the exact text |
| Same model, with Oragon's checks around it | 7/18 → 11/18 correct on graded tasks |
| Invoice extraction on documents that aren't invoices | 5/7 handled correctly, against 2/7 for the model alone |
| Startup, small model | first answer 0.8 s after launch |

### Oragon and Ollama, side by side

Same model file, same Apple M4, one running at a time (Ollama 0.40.19,
December 2026). Rows marked † are from September (Ollama 0.33.3).

| Test | Oragon | Ollama | Difference |
|---|---|---|---|
| 1,000 different requests, CPU, both at 16 parallel | **done in 859 s** | 1,280 s | **Oragon 1.5× faster** |
| 6,000 requests at the same instant, one CPU † | **none left hanging**, 17 answers/s | 4,757 got no answer, 8 answers/s | **Oragon 2× the answers**, none lost |
| 32 requests at once, Apple M4 GPU, default settings (Oragon 4 lanes, Ollama 1) | **11 s** | 29 s | **Oragon 2.4 to 2.8× faster** |
| 16 requests at once, Apple M4 GPU, default settings (Oragon 4 lanes, Ollama 1) | **6 s** | 14 s | **Oragon 2.2 to 2.3× faster** |
| 16 requests at once, CPU, default settings (Oragon 4 lanes, Ollama 1) | **13 to 16 s** | 26 s | **Oragon 1.6 to 1.9× faster** |
| 32 requests at once, Apple M4 GPU, both at 16 parallel | **6.5 s** | 8.2 s | **Oragon 1.3× faster** |
| 16 requests at once, one Tesla T4 GPU † | **224 tokens/s**, slowest 60 tokens/s | 140 tokens/s, slowest 25 tokens/s | **Oragon 1.6× faster** |
| Copying long input (an invoice, a policy), Apple M4 GPU | **about 300 tokens/s** | 101 tokens/s | **Oragon about 3× faster** |
| One request, generation speed, CPU | **59 to 68 tokens/s** | 51 to 54 tokens/s | **Oragon 1.2 to 1.3× faster** |
| First read of a long instruction, CPU | **19 to 21 s** | 34 s | **Oragon 1.7 to 1.8× faster** |
| Repeated long prompt (caching), CPU | **0.50 s** | 0.65 to 0.70 s | **Oragon 1.3 to 1.4× faster** |
| Startup to first word | **0.76 s** | 1.08 s | **Oragon 1.4× faster** |
| Invoice extraction, correct outcome † | **5/7** | 2/7 | **Oragon 2.5× as many correct** |
| Accuracy on the same model † | 14/36 | 14/36 | **A tie** |
| One request on the T4, time to first word, short prompt † | 228 ms | **24 ms** | **Ollama 9.5× faster** |
| One request, generation speed, Apple M4 GPU | 83 tokens/s | **101 tokens/s** | **Ollama 1.2× faster** |
| Repeated long prompt (caching), Apple M4 GPU | 0.25 s | **0.16 s** | **Ollama 1.5× faster** |
| 8 requests at once, Apple M4 GPU, both at 16 parallel | 2.8 s | **2.2 s** | **Ollama 1.3× faster** |

Ollama answers one request at a time by default. Raised to 16 parallel on
the Apple M4, it is behind us from 16 requests up and ahead at 8. Up to 4
lanes free; more than 4 needs a paid plan.

When it is full, Oragon answers `429` at once and the SDK retries for you, so
nothing is lost. In the 6,000-request burst Ollama took everything and left
4,757 with no answer.

Speed per request is set by your hardware, and answer quality by the model.
What Oragon adds is everything around it.

## How it compares

| | Oragon | Ollama |
|---|---|---|
| Install | `pip install oragon` | a separate installer, then a client library |
| Runs on | laptop or server, CPU or GPU | laptop or server, CPU or GPU |
| Many requests at once | up to 4 lanes free (more on a paid plan), a bounded queue, automatic retry | one at a time by default |
| When it is full | answers `429` at once; the SDK retries for you | requests can wait with no answer |
| Asking for JSON | valid data, or a clear error | text you check yourself |
| Asking for a category | the exact label, or an honest "no match" | text you have to interpret |
| Questions over your documents | included, with citations, and it says when it doesn't know | build it yourself |
| When something breaks | typed errors that say whether to retry | a status code and a message |
| Model too big for the machine | you are told before it loads | it fails partway through loading |
| Your data | stays on the machine | stays on the machine |

Ollama is a good way to try models. Oragon is built for the next step:
software you hand to someone else, running on a machine you do not control,
where an odd answer from the model has to be something your code can catch.

## Platforms

Python 3.9 to 3.13.

| Platform | Supported | Speeds up with |
|---|---|---|
| macOS 11+, Apple silicon | ✅ | Apple GPU |
| Linux x86-64 (Ubuntu 24.04+, Debian 13+, Fedora 40+) | ✅ | CUDA, Vulkan (NVIDIA, AMD, Intel), or CPU |
| Linux arm64 (same versions) | ✅ | CPU |

Every feature, chat and speech, works the same on every platform; only the
speed-up differs. The speed-up is for chat: speech to text runs on the CPU
everywhere, so it needs no GPU.
No GPU needed. If one is there, it is used automatically. One install covers
every machine: there is no separate GPU package to choose. The package
installs anywhere; on a platform with no engine yet, the first run says so.

## Pricing

Trying and building with Oragon are always free. Serving real users or
customers, including in a pilot or beta, is production: the free tier covers
it, commercial use included, for anyone with up to US$1M a year in revenue,
in money raised and, for public bodies and non-profits, in budget, with no
limit on users or servers. Past any of these, move to Starter (see the
engine's LICENSE file, beside the engine once it is downloaded).

Chat needs no account for a computer's first 10 million tokens; after that, a
free account connected to that computer keeps chat going, unlimited. Make
one at [sdk-app.oragonlabs.com](https://sdk-app.oragonlabs.com/) (or run
`python -m oragon signup`, which opens it), then run the
`python -m oragon activate` and paste the key when it asks. On servers,
containers and fleets, set `ORAGON_LICENSE_KEY` to your key once in the
deployment: every machine that runs with it is connected, with nothing to run
per machine and no limit on how many.

Or give the client your key in code, as you would an API key, read from
wherever your application keeps its settings:

```python
client = Oragon(model=LocalModel.QWEN2_5_1_5B, license_key=key)
```

Nothing is installed or activated on the machine; every machine your
application runs on uses the key and its plan. The key is sent only to
Oragon's licence server over HTTPS, never written to disk, never given to the
engine process and never shown in a log or an error. Its licence is kept in a
folder of its own, apart from the machine's and any other key's. It comes
before `ORAGON_LICENSE_KEY` and `activate`, for that client only. A key
shipped inside an application can be read by its users, as any API key can;
rotate it from your Oragon account if you need to.

An application you ship to users should not carry your key: keep it on your
own backend, which asks Oragon for a short-lived device token per machine
(`POST /v1/device-tokens`), and give the client the token instead:

```python
client = Oragon(model=LocalModel.QWEN2_5_1_5B, device_token=oragon_token)  # a function, or one token
```

A token runs only this SDK, expires on its own (the SDK asks your function
again before it does), can be bound to one machine
(`oragon.device_fingerprint()`), and is revoked by token or by user. Usage
counts to your account as with the key.

| | Free | Paid |
|---|---|---|
| Up to 4 lanes (requests generating at once), plus the queue | ✅ | ✅ |
| Chat: 10 million tokens per computer with no account, then unlimited with a free account | ✅ | ✅ |
| Every feature on this page, including the HTTP API and GPU serving | ✅ | ✅ |
| Many processes sharing one model (`Engine.SHARED`) | No | ✅ |
| More than 4 lanes | No | ✅ |
| Speech to text: up to 4 lanes; a 50-hour trial per computer with no account, then 10 hours a month per free account | ✅ | ✅ |
| More speech than that | No | ✅ |
| Text to speech: two voices, up to 4 lanes, a monthly allowance of minutes | ✅ | ✅ |
| Voice calls: a monthly trial, one call at a time, on this computer | ✅ | ✅ |
| Phone and browser calls, more calls at once, more minutes | No | ✅ |
| Oragon's own licensed models, encrypted on disk | No | ✅ |
| Production use above US$1M a year in revenue, funding or budget | No | ✅ |

If four at a time in one process is enough and you are within the free
limits, you never need to pay. That is
intended, not a loophole. Every computer that uses more than 10 million chat
tokens needs a free account connected to it, including the computers of
people you ship an app to; `SignupRequiredError` says so, and the SDK warns
when 20,000 are left. Free chat and speech check in about once a week and work
offline between check-ins: about 10 days, or 37 once connected to a free
account. A container with no machine ID needs `ORAGON_LICENSE_KEY` from the
start. A paid licence never checks in for chat.

## Your data

**With your own server** (`base_url=`), requests go only to the server you
named, and nothing is sent to Oragon. If that server is a cloud API, your
prompts go to that cloud. The `oragon` command itself still reads Oragon's
messages once a day (see the table); your code calling the SDK does not.

**With Oragon's engine**, your prompts, answers and audio never leave the
machine, and they are never used to train anyone's model. The exceptions are
ones you choose: `--tunnel` publishes your API through a relay, and a phone
call travels over the phone network (see the table). No crash reports, and no
record of what you ask.

This is everything else the SDK and the engine send or fetch, so you can check
it rather than trust it:

| What | When | What it carries |
|---|---|---|
| **Free tier check-in** | About once a week, in the background; never at startup or in the way of a request | A device ID (a one-way hash, not the machine's own identifier) and usage counts: chat requests and tokens, minutes of speech and the number of words transcribed, never the words. What kind of machine this is: in a container, on a named cloud or a virtual machine, has a battery, processor cores, hours of the last week with chat, the most requests at once, whether it served other machines. Never a hostname, an address or a serial number |
| **Speech start** | Each time speech starts | A short check with Oragon's server, which is why speech needs the internet to start. Nothing about the audio |
| **Engine download** | Once, the first time an engine is needed | Asks for the engine of the SDK's own version for this platform, then downloads it, checked against its hash |
| **NVIDIA support** | Once, only on a machine with an NVIDIA card | Downloads the engine's NVIDIA module, checked against its hash |
| **Model downloads** | The first time you use a model | Incoming only. An open model comes from its publisher (for example Hugging Face), at the exact file, size and checksum Oragon signed; an entry without Oragon's signature is refused |
| **Oragon's model list** | When a name from it is needed: `oragon models`, the speech model, an Oragon model not yet on disk | A request for the list; nothing about you |
| **Update check** | At most once a day, at the first speech call, in the background | Asks whether a newer release of the installed speech model exists, and says so in the log. It never replaces a model on its own |
| **Oragon's messages** | At most once a day, in the background | Reads Oragon's current wording for errors and warnings, and any announcements. Sends nothing but the SDK version, and uses only what Oragon signed. `ORAGON_ANNOUNCEMENTS=0` turns announcements off |
| **Licence check-in** | Only with a licence: when a machine first starts with a key or device token, then at most once a day | The licence key, usage counts (token totals, model names, timings; never content) in batches of up to 5,000 lines, a device ID, and deployment figures per five-minute period (requests answered and declined, cache and GPU fullness, latency percentiles, and the machine's hostname). `ORAGON_DEVICE_ID` sets the device ID yourself |
| **Model trials** | Only while you try one of Oragon's own chat models on a free account | A short check with Oragon's server for each request, carrying token counts, never the prompt or the answer |
| **Tunnel** | Only with `--tunnel` | Downloads Cloudflare's `cloudflared` once (pinned, hash-checked), which connects out to Cloudflare's relay. Your API traffic, prompts and answers included, then travels through it to whoever has the link |
| **Phone calls** | Only on a paid plan, when the engine answers or places calls through Twilio, Telnyx, Vonage or a SIP trunk | The call's audio, both ways, travels over that provider's network, as any phone call's does. Placing a call asks the provider's API with your account's credentials, and tool calls during a call go to the webhook you name. Browser calls connect the browser and the engine directly, through a STUN or TURN server only if you name one |

Every request goes over HTTPS, so the server sees the address it comes from.

**`ORAGON_AUTO_DOWNLOAD=0`** keeps the SDK off the network on its own: no
downloads, no model-list read, no update check, no messages read. A command
you run still goes online, because you asked: `oragon download`, `oragon
import`, `oragon models`, `--tunnel`. The check-ins that free use and a
licence run on are not downloads, and continue.

**Offline and air-gapped.** A paid licence works offline for its whole
validity period, so an air-gapped machine is fully supported with one. The
free tier is not air-gapped: free chat and speech work offline for about 10
days between check-ins (37 once connected to a free account), and speech
needs the internet each time it starts.

## Licences

The `oragon` Python package is open source, under the Apache License 2.0:
read it, change it and ship it in your own software. The engine it downloads
is free to use under the Oragon licence and is not open source. Its LICENSE
and third-party notices are in the engine's folder, which
`python -m oragon download engine` prints.

The engine is built on [llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT) and, on NVIDIA GPU servers, vLLM (Apache 2.0). The scheduler, queue,
shared-prompt cache, enforced output, licensing and sealed models are ours.

## Who builds this

Oragon Labs is an AI research lab building AI that runs where people and their
data already are: on their own machines, in their own country, at a price
local economies can sustain. No GPU required, no data leaving your control,
no single company or server as a point of failure.

## Learn more

- Documentation: <https://www.oragonlabs.com>
- Contact: [hello@oragonlabs.com](mailto:hello@oragonlabs.com)

Already have an Oragon account? The same package is on your private index, so
you can install it from your dashboard.
