# Quickstart

## Install

```sh
pip install oragon
```

On macOS (Apple silicon) and Linux (x86-64, arm64) the free engine comes inside the
package, so the first run downloads nothing but the model. Python 3.9 to 3.13. See [Platforms](../README.md#platforms).

## Agree once

Oragon's engine is free to use in exchange for usage counts, and it asks before
it starts. Your prompts, answers, documents and audio are never sent.

- **With an account:** sign in at
  [sdk-app.oragonlabs.com/login](https://sdk-app.oragonlabs.com/login) and agree
  there. Its key then works on every computer without a question. An account
  made from now on agrees at sign-up.
- **At a terminal:** it asks once and remembers a yes. Press `l` to read the
  full list.
- **On a server or container, in CI or a notebook:** use the key of an account
  that agreed, or set `ORAGON_CHECKIN=1`.

What is sent is in [your-data.md](your-data.md). Your own server
(`base_url=`) needs none of this. This starts with version 0.1.16.

## Try it

```sh
oragon try                # download a small model and chat with it
oragon try extract        # turn text into validated JSON
oragon try rag            # ask questions about your documents
oragon serve              # an OpenAI-compatible API and a browser playground
oragon doctor             # what this machine can run, and how fast
```

## From Python

```python
from oragon import Oragon, Engine, LocalModel, user

with Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B) as client:
    reply = client.chat.generate(messages=[user("Name one primary color.")])
    print(reply.choices[0].message.content)
```

The model loads once and stays ready for every request after the first.

## Any model, including your own

Oragon is not tied to one model family. Llama, Mistral, Qwen, Phi, SmolLM
and more run on it, and so do your own fine-tunes:

```python
Oragon(engine=Engine.EMBEDDED, model="phi-4-mini")                            # from the built-in list
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")  # a GGUF repository on Hugging Face
Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")                # a GGUF file on disk
```

A model in its original Hugging Face format, such as your fine-tune, is
converted for you, once:

```sh
oragon import ./my-finetune/ --name my-finetune     # then model="my-finetune"
```

For a private or gated repository, set `ORAGON_HF_TOKEN` (or `HF_TOKEN`).
Everything about models is in [models.md](models.md).

## Downloads and offline use

The first use of a model downloads it, after checking there is disk space,
and verifies it. To fetch ahead of time:

```sh
oragon download qwen2.5-1.5b
oragon download oragon-speech-english-v2
```

Set `ORAGON_AUTO_DOWNLOAD=0` and the SDK never downloads on its own; a missing
model becomes a clear error naming the command above. Set `ORAGON_MODEL_DIR`
to keep models on another disk.

## When something goes wrong

`oragon doctor` reports the platform, memory, engine, models and settings in
one paste. `ORAGON_DEBUG=1` turns on detailed logging. Every error is a typed
exception that says whether a retry is safe.
