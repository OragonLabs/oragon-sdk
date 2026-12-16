# Run N-ATLaS locally and use it from Python

[N-ATLaS](https://huggingface.co/NCAIR1/N-ATLaS) is an open language model
for Yoruba, Hausa, Igbo and English as spoken in Nigeria, released by Awarri
Technologies with Nigeria's Federal Ministry of Communications, Innovation
and Digital Economy. It is an 8B model. This recipe runs it on your own
machine with the llama.cpp server or Ollama, then calls it through the
`oragon` package.

N-ATLaS is a third-party model; Oragon Labs did not make it and does not
license it. We have not measured its speed or answer quality for this page.

## 1. Read its terms first

The model is gated on Hugging Face: sign in and accept its terms to
download it. Its licence ("Terms of Use for N-ATLaS", version 1.0,
September 2025) in short. The model card is the authority; read it in full.

| Topic | What the terms say |
|---|---|
| Use | Download, use and run it, worldwide, royalty-free, for permitted purposes |
| Changes | Modify it and make derivative works |
| Sharing | Redistribute it and derivatives under the same terms |
| Attribution | Credit Awarri Technologies and the Federal Ministry of Communications, Innovation and Digital Economy; public use carries the line "N-ATLaS is an initiative of the Federal Ministry of Communications, Innovation and Digital Economy, and powered by Awarri Technologies." |
| Renamed copies | Must carry the suffix "Powered by Awarri" |
| Size limit | Projects with no more than 1,000 active end-users in a rolling 30 days; above that, a commercial licence from Awarri and the Ministry |
| Intended for | Research, education, accessibility, civic technology, language and cultural preservation, community projects |
| Not allowed | Surveillance, discriminatory profiling, disinformation or impersonation, military use, scraping or profiling personal data |
| Commercial | Described as not an enterprise-grade or commercial system; commercial or large-scale use needs a separate agreement |
| Law | The law of Nigeria; disputes go to mediation first |

The model card describes N-ATLaS as a fine-tune of Meta's Llama 3 8B, so
check whether Meta's licence for that model applies to your use as well.

## 2. Get a GGUF file

Both servers below read the GGUF format. Pick one way:

**Convert it yourself** from the official weights, with
[llama.cpp](https://github.com/ggml-org/llama.cpp):

```sh
hf download NCAIR1/N-ATLaS --local-dir N-ATLaS            # after accepting the terms
python llama.cpp/convert_hf_to_gguf.py N-ATLaS --outfile n-atlas-f16.gguf
llama-quantize n-atlas-f16.gguf n-atlas-Q4_K_M.gguf Q4_K_M
```

**Or use a community conversion.** Several people have published GGUF files
of N-ATLaS on Hugging Face (search "N-ATLaS GGUF"). They are not published
by Awarri; check who made the file and that it carries the model's own chat
template before you rely on it.

`Q4_K_M` is about 5 GB. Plan for a machine with at least 8 GB of memory.

## 3a. Serve it with the llama.cpp server

```sh
llama-server -m n-atlas-Q4_K_M.gguf --jinja -c 8192 --repeat-penalty 1.12 --port 8080
```

`--jinja` uses the chat template stored in the file, the one the model was
trained with. `--repeat-penalty 1.12` follows the model card's example.

## 3b. Or serve it with Ollama

```sh
cat > Modelfile <<'EOF'
FROM ./n-atlas-Q4_K_M.gguf
PARAMETER repeat_penalty 1.12
PARAMETER num_ctx 8192
EOF
ollama create n-atlas -f Modelfile
ollama show n-atlas --template      # check it is the model's own template
```

Answers that repeat the question back, or ignore the system prompt, are the
usual sign of a wrong chat template; compare it with the template in the
model's `tokenizer_config.json`.

## 4. Use it from Python

```sh
pip install oragon
```

```python
from oragon import Oragon, system, user

client = Oragon(base_url="http://localhost:8080/v1")                     # llama.cpp server
# client = Oragon(base_url="http://localhost:11434/v1", model="n-atlas")  # Ollama

SYSTEM = "You are a friendly assistant. Answer in the language of the question."
reply = client.chat.generate(
    messages=[system(SYSTEM), user("Menene ake nufi da gwagwarmaya?")],
    settings={"temperature": 0.1, "max_tokens": 400},
)
print(reply.choices[0].message.content)
```

`temperature` 0.1 follows the model card's example. Everything the SDK
offers on any server works here too: checked JSON with `response_schema=`,
label decisions, tools with `client.chat.act(...)`, and an error instead of
silently cut input. `oragon doctor` shows the server, the model and its
context size.

## 5. Judge it yourself

Before you build on it, have native speakers check answers in each language
you need, with prompts from your own use. The terms ask for transparent
reporting of accuracy, bias and limits, and the model card lists known
weaknesses (dialects, code-switching). `oragon eval` runs a set of your own
checks against the server; see [bench-and-eval.md](../bench-and-eval.md).
