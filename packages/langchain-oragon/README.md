# langchain-oragon

LangChain chat models for the model server you already run: Ollama, LM
Studio, vLLM, the llama.cpp server, SGLang, or any server that speaks the
OpenAI API. Requests go through the [Oragon SDK](https://github.com/OragonLabs/oragon-sdk),
so every server gives the same tool-call shape, checked JSON and typed errors.

```sh
pip install langchain-oragon
```

```python
from langchain_oragon import ChatOragon

chat = ChatOragon(base_url="auto")                                   # the server running on this machine
chat = ChatOragon(base_url="http://localhost:8000/v1", model="qwen2.5-1.5b")   # a named server

print(chat.invoke("Name one primary color.").content)
```

| Class | What it is |
|---|---|
| `ChatOragon` (also `OragonChatModel`) | Chat model: messages, tools (`bind_tools`), streaming |
| `OragonChat` | Text in, text out |

`base_url="auto"` checks the usual local ports. Nothing is downloaded and
nothing is sent to Oragon. Reasoning text arrives in one place whatever the
server calls it, tool calls written as text are recovered, and input too
long for the model raises an error instead of being cut quietly.

The same classes ship inside `oragon` as `oragon.integrations.langchain`;
this package exists so LangChain users can find and install them by name.

Licence: Apache 2.0.
