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

Both answer the same number of requests at once: Oragon runs with its
defaults (4 lanes on the free plan), and Ollama gets `OLLAMA_NUM_PARALLEL=4`
to match, not its own default.

```sh
pip install oragon                   # and install Ollama
python benchmarks/vs_ollama.py       # qwen2.5-0.5b on both
python benchmarks/vs_ollama.py --gguf ./qwen2.5-0.5b-instruct-q4_k_m.gguf --chart docs/media/benchmark-vs-ollama.svg   # the README's chart
```

| Option | What it does |
|---|---|
| `--gguf FILE` | The very same model file on both, instead of each one's own download |
| `--ollama-parallel N` | Sets `OLLAMA_NUM_PARALLEL` (default 4, matching Oragon's free lanes; 0 for Ollama's own default) |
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
- **Match the parallelism, and say it.** Oragon answers 4 requests at once on
  the free plan, so Ollama gets `OLLAMA_NUM_PARALLEL=4`. Every result names
  the settings of both.
- **Show where Ollama is ahead.** For a single request on a Mac GPU, it is faster
  today, and our tables say so.
- **Say "requests at once", not "users".** A request is not a person.
- **Keep speed and quality apart.** Accuracy comes from the model, not the
  runtime: the same model file answers equally well on any of them.

## Results we have published

Apple M4 MacBook, 16 GB, December 2026. Oragon 0.1.10 with its defaults (4
lanes, the free plan) and Ollama 0.40.19 with `OLLAMA_NUM_PARALLEL=4`, the
same qwen2.5-0.5b Q4_K_M file on both, one runtime loaded at a time, 128
tokens per answer, 3 waves of requests per level
([result](results/m4-macbook-16gb-vs-ollama.json)).

| At once | Oragon, 4 lanes | Ollama, 4 parallel | First token, Oragon (median / p95) | First token, Ollama (median / p95) |
|---|---|---|---|---|
| 1 | 169 tok/s | 168 tok/s | 16 / 17 ms | 18 / 24 ms |
| 2 | 284 tok/s | 273 tok/s | 17 / 38 ms | 29 / 32 ms |
| 4 | 483 tok/s | 462 tok/s | 17 / 69 ms | 51 / 72 ms |
| 8 | 496 tok/s | 471 tok/s | 1,040 / 1,135 ms | 1,131 / 1,141 ms |

Peak memory, the server and its child processes: Oragon 1,345 MB, Ollama
952 MB. With 8 at once, both run 4 and queue the rest, so the first token
waits for a free lane on both. Every request was answered on both.

Earlier measurements on the same machine, Ollama 0.40.19, the same
qwen2.5-1.5b Q4_K_M file on both:

| Test | Oragon | Ollama |
|---|---|---|
| 1,000 different requests, CPU, both at 16 parallel | 859 s | 1,280 s |
| 32 requests at once, Apple M4 GPU, both at 16 parallel | 6.5 s | 8.2 s |
| 8 requests at once, Apple M4 GPU, both at 16 parallel | 2.8 s | 2.2 s |
| One request, generation speed, Apple M4 GPU | 83 tokens/s | 101 tokens/s |
| One request, time to first token, Apple M4 GPU | 289 to 312 ms | 278 to 280 ms |

More than 4 lanes needs a paid plan. For a single request on a Mac GPU,
Ollama is faster today. Accuracy is the model's, not the runtime's: the same
file answers equally well on both. What Oragon adds is around the model: many
requests at once with a bounded queue so nothing hangs, checked JSON, cited
answers and refusals.

## Share your results

Open a pull request adding your `--json` output to [results/](results/),
named after your machine (for example `m4-macbook-16gb.json`). Results you
keep for yourself can end in `.local.json`; git ignores them.

## SDK overhead

`sdk_overhead.py` measures how much time the SDK adds to a request compared
with a raw HTTP call, against a stand-in server that answers at once, so no
model runs. On an Apple M4 (December 2026): 0.09 ms at the median.
