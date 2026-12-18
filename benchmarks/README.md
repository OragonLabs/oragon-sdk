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

## Against Ollama, matched lanes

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
python benchmarks/vs_ollama.py --gguf ./qwen2.5-0.5b-instruct-q4_k_m.gguf   # the very same file on both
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

## Scenarios

[scenarios.py](scenarios.py) runs Oragon and Ollama through the situations a
deployment meets. Many requests at once comes first: one shared system prompt
at 1 to 32 at once, a mix of short questions and long documents, and floods
far past what either can hold. Then the first request after start, the same
question again, a long document, JSON that must match a schema, growing
conversations and one request alone. Only one runtime runs at a time: the
other is stopped, and its processes are checked gone, before the next starts.
Each gets its own best documented settings, chosen by measuring (`--tune`).

```sh
pip install oragon                   # and install Ollama
python benchmarks/scenarios.py --gguf ./qwen2.5-0.5b-instruct-q4_k_m.gguf --gguf-large ./qwen2.5-1.5b-instruct-q4_k_m.gguf --tune
python benchmarks/chart.py benchmarks/results/scenarios.local.json -o scenarios.svg
```

Oragon is driven through its Python SDK, where all of its options are, and
Ollama through its own HTTP API. Up to 4 lanes free; more than 4 needs a paid
plan. These runs use 4. A full run with `--tune` takes about an hour and a
half; `--rounds 1` and `--part overload` shorten it.

### Settings each runtime used

| | Oragon 0.1.10, free engine | Ollama 0.40.19 |
|---|---|---|
| Requests at once | `lanes=4` | `OLLAMA_NUM_PARALLEL=8`: 4, 8, 16 and 32 were measured, and 8 gave the most tokens per second at 32 at once |
| Context per request | `context_size=8192` | `num_ctx=8192` |
| Cache | `shared_cache="auto"`, `cache_precision="full"`: the best of full or half precision, with or without `shared_cache` | `OLLAMA_KV_CACHE_TYPE=q8_0`, the better of f16 and q8_0; `OLLAMA_FLASH_ATTENTION=1` |
| Model kept loaded | the engine keeps it | `OLLAMA_KEEP_ALIVE=-1`, `keep_alive: -1`, `OLLAMA_MAX_LOADED_MODELS=1`, loaded before timing |
| Prompt batch | the engine's own, tuned to the machine | `num_batch=512`, the better of 512 and 2048 |
| Long system prompt | `warm_prompt=`, in its own test | reused after the first request that carries it |
| Same request again | `answer_cache="auto"`, in its own test | no equivalent |
| Conversations | with and without `session=` | prompt reuse, automatic |
| JSON | `response_schema=` | `format` with the schema |
| Overload | `max_queue_wait=10`, default `max_queue` | default `OLLAMA_MAX_QUEUE` (512) |
| Larger model, one request | with and without `draft_model=` (the 0.5B file) | no equivalent |

Both: the same GGUF files (qwen2.5-0.5b and qwen2.5-1.5b, Q4_K_M),
temperature 0, answers streamed, 128 tokens per answer (64 in the overload
tests).

Not used, and why: more than 4 Oragon lanes (a paid plan); `reproducible=True`
(repeatable answers, not speed, and temperature 0 already is); `ubatch` and
`--profile memory` (the engine sizes its own batch, and the memory profile is
the half-precision cache the tuning tried); Ollama's `num_thread` (the model
runs on the GPU), `num_gpu` (every layer is on the GPU by default) and
`OLLAMA_SCHED_SPREAD` (one GPU).

### Results

Apple M4 MacBook, 16 GB, 18 December 2026. Each figure is the median of two
rounds; a range is the lowest and highest round
([result](results/m4-macbook-16gb-scenarios.json), with every setting, the
tuning runs and the raw figures).

**Many requests at once, all sharing one 1,577-token system prompt**, three
waves per level:

| At once | Oragon, 4 lanes | Ollama, 8 parallel | Ollama, 4 parallel | First token p50 / p95, Oragon | First token p50 / p95, Ollama 8 | Whole answer p99, Oragon / Ollama 8 |
|---|---|---|---|---|---|---|
| 1 | 214 tok/s (200 to 228) | 153 tok/s (153 to 154) | 156 tok/s | 23 / 27 ms | 26 / 26 ms | 0.4 / 0.8 s |
| 2 | 276 tok/s (249 to 303) | 174 tok/s (170 to 178) | 169 tok/s | 24 / 53 ms | 36 / 526 ms | 0.8 / 1.3 s |
| 4 | 407 tok/s (393 to 422) | 259 tok/s (251 to 266) | 291 tok/s | 26 / 90 ms | 52 / 559 ms | 1.3 / 1.8 s |
| 8 | 461 tok/s (442 to 479) | 354 tok/s (307 to 400) | 355 tok/s | 406 / 984 ms | 92 / 457 ms | 2.3 / 2.7 s |
| 16 | 455 tok/s (439 to 470) | 458 tok/s (448 to 468) | 372 tok/s | 1,693 / 2,118 ms | 1,230 / 1,719 ms | 3.3 / 3.8 s |
| 32 | 471 tok/s (466 to 476) | 478 tok/s (460 to 497) | 370 tok/s | 3,662 / 4,287 ms | 3,348 / 3,770 ms | 5.7 / 6.1 s |

Past 4 at once, Oragon's free plan runs 4 and queues the rest; Ollama runs 8.

**Mixed traffic**: 55% carry the shared system prompt, 25% are short
questions, 15% carry a document of about 500 tokens and 5% one of about 3,000.

| At once | | Tokens per second | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered |
|---|---|---|---|---|---|
| 8 | Oragon | 254 (252 to 256) | 774 / 2,878 / 2,878 ms | 3.6 / 3.6 s | 16 of 16 |
| 8 | Ollama | 270 (233 to 308) | 138 / 1,584 / 1,584 ms | 3.7 / 3.7 s | 16 of 16 |
| 32 | Oragon | 233 (230 to 236) | 7,332 / 10,309 / 10,600 ms | 11.7 / 12.4 s | 64 of 64 |
| 32 | Ollama | 346 (343 to 349) | 5,086 / 6,705 / 7,000 ms | 8.9 / 9.0 s | 64 of 64 |

**Production overload.** The same mix, 64 tokens per answer. Each runtime's
capacity was measured first: 4.3 requests a second for Oragon and 4.2 for
Ollama, at 32 at once. A declined request is never dropped. The client keeps
it and sends it again (`ClientQueue` in the script: a short pause of its own,
or the server's Retry-After, then a window that grows with each answer and
halves when a resent request is declined again), the same code for both. On
Oragon the SDK first retries a decline itself, up to three times, as
documented.

| Test | | Every one answered in | First try / resent / never | Declines | Timed out | Latency p50 / p95 / p99 | Tokens per second | Peak memory |
|---|---|---|---|---|---|---|---|---|
| 500 at once | Oragon | 121 s (119 to 122) | 93 / 407 / 0 | 460 | 0 | 64 / 115 / 120 s | 171 | 3.1 GB |
| 500 at once | Ollama | 94 s (94 to 95) | 500 / 0 / 0 | 0 | 0 | 48 / 90 / 94 s | 259 | 2.5 GB |
| 2,000 at once | Oragon | 472 s (468 to 476) | 92 / 1,908 / 0 | 2,178 | 0 | 233 / 448 / 468 s | 183 | 2.5 GB |
| 2,000 at once | Ollama | 378 s (375 to 381) | 2,000 / 0 / 0 | 0 | 0 | 188 / 358 / 373 s | 257 | 3.0 GB |
| 1.5 times capacity for 60 s | Oragon | 92 s (92 to 92) | 306 / 78 / 0 | 86 | 0 | 11 / 54 / 63 s | 181 | 2.1 GB |
| 1.5 times capacity for 60 s | Ollama | 75 s (72 to 77) | 380 / 0 / 0 | 0 | 0 | 9 / 15 / 16 s | 247 | 1.5 GB |
| 3 times capacity for 60 s | Oragon | 183 s (177 to 189) | 311 / 456 / 0 | 520 | 0 | 80 / 134 / 156 s | 191 | 2.0 GB |
| 3 times capacity for 60 s | Ollama | 148 s (145 to 151) | 761 / 0 / 0 | 0 | 0 | 45 / 84 / 88 s | 248 | 1.5 GB |

On both, every request was answered, none timed out or hung, and no server
crashed or restarted. Oragon turned work away at once whenever a request
would have waited more than 10 seconds, and its memory did not grow during
any test (2,498, 2,498 and 2,483 MB across the thirds of one 2,000 run).
Ollama queued everything itself without declining, finished sooner and with
lower latency, and its memory rose while its queue was long and fell as it
drained (2,178, then 1,486, then 1,378 MB). Tokens per second is the mean of
10-second buckets; the result file has the whole series.

**First request, repeats and long documents**

| | Oragon | Ollama |
|---|---|---|
| Process start to the first token of a short answer | 3.5 s (3.0 to 4.0) | 1.0 s (0.96 to 1.1) |
| First request carrying the 1,577-token prompt, model loaded | 484 ms (461 to 507) | 479 ms (475 to 483) |
| The same, Oragon with `warm_prompt=` | 48 ms (41 to 54) | |
| Second request carrying that prompt | 24 ms | 25 ms |
| The same question again, whole answer, median of 10 | 0.2 ms with `answer_cache="auto"` (9 of 10 from the cache); 95 ms without | 99 ms |
| A different 3,000-token document each time, first token | 1,464 ms (1,409 to 1,519) | 1,169 ms (1,165 to 1,173) |

**JSON that must match a schema**, 16 order extractions:

| | Oragon, `response_schema=` | Ollama, `format` |
|---|---|---|
| Matched the schema | 16 of 16, both rounds | 16 of 16, both rounds |
| One at a time | 0.74 a second, 1.33 s each | 1.44 a second, 0.69 s each |
| 8 at once | 1.0 a second | 4.4 a second |

**Conversations**: 4 at once, 5 turns each, the history growing, all sharing
the system prompt. First token on turns 2 to 5, p50 / p95: Oragon 30 / 38 ms,
Oragon with `session=` 32 / 66 ms, Ollama 52 / 78 ms. `session=` keeps a
conversation through idle time and restarts; this test has neither.

**One request alone**, 256-token answers:

| | Oragon | Ollama |
|---|---|---|
| 0.5B, generation | 165 tok/s (158 to 171) | 166 tok/s (165 to 166) |
| 0.5B, first token | 24 ms | 20 ms |
| 1.5B, generation | 85 tok/s | 81 tok/s |
| 1.5B with `draft_model=` | 82 tok/s | |

With `draft_model=`, the SDK reported that the draft confirmed about half of
what it proposed, which usually slows generation; here it did, slightly.

**Memory**, the server and its child processes at 32 at once with the shared
prompt: Oragon 1.2 to 3.1 GB across rounds, Ollama 1.5 to 1.6 GB. Oragon's
engine also loads its speech and voice models.

### What each runtime adds

What Oragon adds, as measured here:

- `warm_prompt=`: the first request carrying a long system prompt in 48 ms
  instead of 484 ms.
- `answer_cache="auto"`: a repeated question answered in 0.2 ms.
- A bounded queue with a wait limit: past it a request is declined at once
  (`EngineBusyError` in the SDK, `429` over HTTP), safe to send again; its
  memory did not grow during any overload test.
- With a shared system prompt, more tokens per second than Ollama at 1 to 8
  at once, and lower median first-token times up to 4 at once.

What Ollama adds, as measured here:

- More than 4 requests in parallel without a paid plan. At 8 it gave more
  tokens per second on mixed traffic (346 against 233 at 32 at once) and
  finished every overload test sooner.
- It held 2,000 requests in its own queue without declining any.
- A faster start (1.0 s to the first token against 3.5 s), a faster first
  token on a new long document, faster JSON with a schema (4.4 answers a
  second at 8 at once against 1.0) and less memory in most tests.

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
- **Match the parallelism, and show each runtime's best.** Oragon answers 4
  requests at once on the free plan, so Ollama is measured at
  `OLLAMA_NUM_PARALLEL=4` too, and at its own best setting, which can be
  more. Every result names the settings of both.
- **Show where Ollama is ahead, in words as well as numbers.**
- **Say "requests at once", not "users".** A request is not a person.
- **Keep speed and quality apart.** Accuracy comes from the model, not the
  runtime: the same model file answers equally well on any of them.

## Results we have published

The scenario results are under [Scenarios](#scenarios). Matched lanes, from
`vs_ollama.py`: Apple M4 MacBook, 16 GB, December 2026. Oragon 0.1.10 with
its defaults (4 lanes, the free plan) and Ollama 0.40.19 with
`OLLAMA_NUM_PARALLEL=4`, the same qwen2.5-0.5b Q4_K_M file on both, one
runtime loaded at a time, 128 tokens per answer, 3 waves of requests per
level ([result](results/m4-macbook-16gb-vs-ollama.json)).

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
