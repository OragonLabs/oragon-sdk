# LlamaIndex LLM integration: Oragon

Use the model server you already run (Ollama, LM Studio, vLLM, the llama.cpp
server, SGLang, or any server that speaks the OpenAI API) from LlamaIndex,
through the [Oragon SDK](https://github.com/OragonLabs/oragon-sdk): one
reply shape, checked JSON and typed errors on every server.

```sh
pip install llama-index-llms-oragon
```

```python
from llama_index.llms.oragon import OragonLLM

llm = OragonLLM(base_url="auto")                                       # the server running on this machine
llm = OragonLLM(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")  # a named server

print(llm.complete("Name one primary color."))
```

`base_url="auto"` checks the usual local ports. Nothing is downloaded and
nothing is sent to Oragon. The same class ships inside `oragon` as
`oragon.integrations.llama_index`.

Licence: Apache 2.0.
