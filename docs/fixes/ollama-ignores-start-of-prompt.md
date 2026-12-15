# Fix: Ollama answers ignore the start of my prompt

**Symptom.** You send a long document or a long chat to Ollama, and the
answer acts as if the beginning was never there: the instructions at the top
are ignored, the first pages are not summarised, the system prompt is
forgotten. There is no error.

**Cause.** Ollama serves each model with a fixed context size, and when the
input is longer it drops the start and keeps going. The size depends on the
GPU memory of the machine (small machines get 4,096 tokens), and its
OpenAI-compatible API (`/v1`) cannot change it per request. Nothing in the
reply says the input was cut.

## See it

```sh
pip install oragon
oragon doctor
```

```
servers    1 found
  Ollama 0.40.22   http://127.0.0.1:11434/v1
           models: qwen2.5:1.5b
           can: tools, JSON schemas; context 4,096 tokens
```

`context 4,096 tokens` is what Ollama reads for that model. When the model is
not loaded yet, Ollama does not say, and doctor shows the smallest default
with `(assumed)`.

## Catch it in code

Send the request through the `oragon` package instead of a plain OpenAI
client. It reads the context size before sending:

```python
from oragon import ContextOverflowError, Oragon, user

client = Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")
try:
    reply = client.chat.generate(messages=[user(long_document)])
except ContextOverflowError as error:
    print(error)   # about 9,800 tokens of input plus 512 for the answer do not fit ...
```

| What the SDK knows | What happens |
|---|---|
| Ollama reported the size (model loaded) | Input that cannot fit raises `ContextOverflowError` before anything is sent |
| Only the assumed size | The request goes, with a warning in the `oragon` log that it may be cut |
| Ollama read far fewer tokens than were sent | A warning names the cut after the reply |

For a chat, `overflow="slide"` drops the oldest turns (never the system
prompt or the last message) until it fits:

```python
reply = client.chat.generate(messages=history, overflow="slide")
```

## Fix it

Raise the context size Ollama serves the model with. Larger sizes use more
memory.

```sh
OLLAMA_CONTEXT_LENGTH=16384 ollama serve          # every model, for this server
```

Or make a copy of the model with its own size:

```sh
printf 'FROM qwen2.5:1.5b\nPARAMETER num_ctx 16384\n' > Modelfile
ollama create qwen2.5-16k -f Modelfile
```

Then run `oragon doctor` again to see the new size, or shorten the input:
split the document, or use [questions over your documents](../documents.md)
so only the relevant parts are sent.

Other servers report their size up front (the llama.cpp server, vLLM, LM
Studio), so the SDK refuses input that cannot fit there without guessing.
See [any-server.md](../any-server.md).
