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

## Against Ollama, as a chart

[vs_ollama.py](vs_ollama.py) is one command: it starts Oragon, then Ollama,
one at a time, each on its own port, sends both the same streamed requests at
1, 2, 4 and 8 at once, and records total tokens per second, the time to the
first token and the peak memory of each server's processes. It writes the
results as JSON and draws them with [chart.py](chart.py).

```sh
pip install oragon                   # and install Ollama
python benchmarks/vs_ollama.py       # qwen2.5-0.5b on both
python benchmarks/vs_ollama.py --chart docs/media/benchmark-vs-ollama.svg   # the README's chart
```

| Option | What it does |
|---|---|
| `--gguf FILE` | The very same model file on both, instead of each one's own download |
| `--ollama-parallel N` | Sets `OLLAMA_NUM_PARALLEL`; without it, Ollama runs with its default |
| `--oragon-args "..."` | Extra flags for `oragon serve`; without them, its defaults |
| `--concurrency 1,2,4,8` | The levels to measure; each sends 3 waves of requests (`--waves`) |
| `--out FILE` | The JSON result (default `results/vs-ollama.local.json`) |

Run it on a quiet machine with nothing else loaded: it warns when an Oragon
server or Ollama is already running. The settings, versions and machine go
into the result and under the chart. `python benchmarks/chart.py result.json`
redraws a chart from a saved result.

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

## Results we have published

Same model file, same Apple M4 MacBook, one runtime at a time, Ollama 0.40.19,
December 2026.

| Test | Oragon | Ollama |
|---|---|---|
| 16 requests at once, Apple M4 GPU, default settings | **6 s** | 14 s |
| 32 requests at once, Apple M4 GPU, default settings | **11 s** | 29 s |
| 16 requests at once, CPU, default settings | **13 to 16 s** | 26 s |
| 1,000 different requests, CPU, both at 16 parallel | **859 s** | 1,280 s |
| 32 requests at once, Apple M4 GPU, both at 16 parallel | **6.5 s** | 8.2 s |
| 8 requests at once, Apple M4 GPU, both at 16 parallel | 2.8 s | **2.2 s** |
| One request, generation speed, Apple M4 GPU | 83 tokens/s | **101 tokens/s** |

Ollama answers one request at a time by default; tuned to 16 parallel it is
ahead of us at 8 requests and behind from 16 up. For a single request on a
Mac GPU it is faster today.

## Share your results

Open a pull request adding your `--json` output to [results/](results/),
named after your machine (for example `m4-macbook-16gb.json`). Results you
keep for yourself can end in `.local.json`; git ignores them.

## SDK overhead

`sdk_overhead.py` measures how much time the SDK adds to a request compared
with a raw HTTP call, against a stand-in server that answers at once, so no
model runs. On an Apple M4 (December 2026): 0.09 ms at the median.
