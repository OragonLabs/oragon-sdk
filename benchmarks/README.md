# Benchmarks

Every number we publish comes from a script here, and you can run it on your
own hardware. Each result records the machine it ran on, because a number
without its machine is not a measurement.

## Many requests at once

[concurrency.py](concurrency.py) fires requests at the same instant against
any OpenAI-compatible server and reports the time for the whole batch, the
slowest request, and tokens per second. Each request asks something different,
so nothing is answered from a cache. Standard library only.

```sh
pip install oragon
oragon serve qwen2.5-1.5b            # in another terminal
python benchmarks/concurrency.py     # 1, 8, 16 and 32 at once
```

Against Ollama, with the same model file:

```sh
python benchmarks/concurrency.py --only oragon --json > oragon.json
# stop oragon serve, start Ollama with the same model, then:
python benchmarks/concurrency.py --only ollama --json > ollama.json
```

`--concurrency 16 --requests 1000` sends 1,000 requests, 16 at a time.

## Against llama.cpp's own server

Oragon is built on llama.cpp ([docs/built-on.md](../docs/built-on.md)).
[vs_llama_cpp.py](vs_llama_cpp.py) shows what the layers on top change: it
starts Oragon, then llama.cpp's `llama-server`, one at a time, with the same
GGUF file, the same number of lanes and the same context per request, sends
each the same requests as `concurrency.py`, and prints both side by side.

```sh
pip install oragon                   # and install or build llama-server
python benchmarks/vs_llama_cpp.py --model ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf
python benchmarks/vs_llama_cpp.py --model ./my.gguf --lanes 4 --json > benchmarks/results/my-machine.local.json
```

It records both versions and the exact commands it ran. Extra flags go
through `--oragon-args` and `--llama-args`; say which you used when you share
a result.

## Rules we follow when quoting numbers

- **Same model file, same machine, one runtime loaded at a time.**
- **Say the settings.** Ollama answers one request at a time by default
  (`OLLAMA_NUM_PARALLEL` raises it). We report both its default and a raised
  setting, and say which is which.
- **Show where we lose.** For a single request on a Mac GPU, Ollama is faster
  today, and our tables say so.
- **Say "requests at once", not "users".** A request is not a person.
- **Keep speed and quality apart.** Accuracy comes from the model, not the
  runtime: the same model file answers equally well on any of them.

## Share your results

Open a pull request adding your `--json` output to [results/](results/),
named after your machine (for example `m4-macbook-16gb.json`). Results you
keep for yourself can end in `.local.json`; git ignores them.

## SDK overhead

`sdk_overhead.py` measures how much time the SDK adds to a request compared
with a raw HTTP call, against a stand-in server that answers at once, so no
model runs. On an Apple M4 (December 2026): 0.09 ms at the median.
