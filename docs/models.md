# Models: any model, including your own

Oragon is not tied to one model or one family. Bring a model in its original
Hugging Face format (`.safetensors` weights and tokenizer) and Oragon converts
it for you, or bring one that is already converted to GGUF. Your own
fine-tunes work the same way.

| You have | What to do |
|---|---|
| A model from the built-in list | use its name: `"qwen3-instruct-4b"`, `"phi-4-mini"` |
| A model on Hugging Face, original format | `oragon import <org/repo>` once, then use its name |
| A model folder on disk, such as your fine-tune | `oragon import ./my-finetune/` once, then use its name |
| A GGUF model on Hugging Face | use the repository: `"bartowski/Llama-3.2-1B-Instruct-GGUF"` |
| A `.gguf` file on disk | use its path: `"./models/my-model.gguf"` |

A name works everywhere: in Python, on the command line
(`oragon serve <model>`) and in the `model` field of an API request.

Models in their original format convert for the **Llama, Mistral, Qwen, Phi
and SmolLM** families, among others. Models already converted to GGUF run for many
more.

## Oragon's models

Models Oragon builds, such as speech to text, come from Oragon and show
first in the list. Each can carry a label, such as `beta` or `deprecated`.
New ones appear without updating the SDK. See them all:

```sh
oragon models
```

## The built-in list

Open models that Oragon pins to a verified download, with a quantization
chosen by testing for accuracy. A short name also stays stable if the
publisher reorganises their repository. `oragon models` shows the current
list.

Oragon signs each entry in this list. The SDK downloads an open model from its
publisher only at the exact file, size and checksum the signed entry names,
and refuses any entry without Oragon's signature.

| Name | What it is good at |
|---|---|
| `qwen2.5-0.5b`, `qwen2.5-1.5b` | Small and quick. `qwen2.5-1.5b` is the default |
| `qwen3-0.6b` | Tiny and fast; tool calls and structured output |
| `qwen3-1.7b` | The smallest that picks tools and fills their arguments reliably |
| `qwen3-instruct-4b` | 8 GB machines and up; accurate answers and reliable tool calls, a window up to 262K tokens. The pick for agents |
| `qwen3-4b` | Reasons at length before it answers. `qwen3-instruct-4b` answers sooner and more accurately |
| `qwen3-30b-a3b` | Servers; 30B parameters, about 3B active per token |
| `phi-4-mini` | Microsoft's Phi-4 mini |
| `phi-4-14b` | 16 to 32 GB machines; strong reasoning, no tool calling |

The list is a convenience, not a limit. `oragon doctor` tells you which
models this machine can run and how fast.

## Your own fine-tune, or any original-format model

Point `oragon import` at the folder your training run wrote (`config.json`,
the `.safetensors` weights, sharded or not, and the tokenizer files), or name
a Hugging Face repository:

```sh
oragon import ./my-finetune/ --name my-finetune
oragon import HuggingFaceTB/SmolLM2-135M-Instruct --name smollm2
```

Oragon converts the model and makes it smaller for serving. The default is the
`compact` size, or the next one up for a model that does not answer correctly at
that size. Choose yourself with `--quant compact`,
`balanced`, `accurate` or `none`. Your folder is never changed. Then use it like
any other model:

```python
from oragon import Engine, Oragon, user

with Oragon(engine=Engine.EMBEDDED, model="my-finetune") as client:
    reply = client.chat.generate(messages=[user("Hello!")])
    print(reply.choices[0].message.content)
```

```sh
oragon serve my-finetune
```

Converting the original keeps the model's own tokenizer and chat format, so a
fine-tune is prompted the way it was trained. `oragon template my-finetune`
shows the format a model uses and exactly what it sends.

## A GGUF model

A model already converted to GGUF needs no import. Name its Hugging Face
repository, or give the path to the file:

```python
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF")
Oragon(engine=Engine.EMBEDDED, model="bartowski/Llama-3.2-1B-Instruct-GGUF:accurate")  # choose the size
Oragon(engine=Engine.EMBEDDED, model="./models/my-model.gguf")
```

Without a tag you get `compact`, the same size the built-in list uses. Size presets
are `compact`, `balanced` and `accurate` ([settings-names.md](settings-names.md)). The
first use downloads the model; later runs find it on disk.

## Private and gated models

Set `ORAGON_HF_TOKEN` (or `HF_TOKEN`) to a Hugging Face read token, and
private and gated repositories work for both import and download.

## Embeddings and speech

Document search uses embedding models: `embed-small` (the default, fast,
English) and `embed-base` (better recall on long passages). Any other GGUF
embedding model works too, by name or path.

Speech to text uses `oragon-speech-english-v2`, downloaded on first use. See
[speech.md](speech.md).

## On an NVIDIA GPU server

`pip install "oragon[gpu]"` adds a GPU model server for NVIDIA cards
([vLLM](https://github.com/vllm-project/vllm), Apache 2.0, used as it ships),
which serves Hugging Face models in their original format:

```sh
oragon serve Qwen/Qwen2.5-1.5B-Instruct --gpu auto --expose
```

See [deploy.md](deploy.md) for GPU sizing and profiles, and
[built-on.md](built-on.md) for what runs underneath.

A runnable version of this page is in
[examples/10-any-model](../examples/10-any-model/).
