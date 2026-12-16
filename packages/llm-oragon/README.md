# llm-oragon

A plugin for Simon Willison's [`llm`](https://llm.datasette.io/) tool: every
model on the servers running on this machine (Ollama, LM Studio, vLLM, the
llama.cpp server, SGLang, LocalAI, Jan, Docker Model Runner), as
`runtime/model`, through the [Oragon SDK](https://github.com/OragonLabs/oragon-sdk).

```sh
llm install llm-oragon
llm models                                    # lists e.g. ollama/qwen2.5:1.5b, vllm/...
llm -m ollama/qwen2.5:1.5b "Name three rivers in Nigeria."
```

Servers are found each time `llm` starts, with a few small local requests;
nothing is sent anywhere else. `ORAGON_LLM_DISCOVER=0` turns that off.

The same plugin ships inside `oragon` (`pip install "oragon[llm]"`); this
package exists so `llm install` and the plugin directory can find it.

Licence: Apache 2.0.
