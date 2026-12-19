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
half; `--rounds 1`, `--part overload` and `--part startup` shorten it.

### Settings each runtime used

| | Oragon, free engine | Ollama 0.40.19 |
|---|---|---|
| Requests at once | `lanes=4` | `OLLAMA_NUM_PARALLEL=16`: 4, 8, 16 and 32 were measured, and 16 gave the most tokens per second at 32 at once (8 was within 1). Also measured at `OLLAMA_NUM_PARALLEL=4`, Oragon's count |
| Context per request | `context_size=8192` | `num_ctx=8192` |
| Cache | `shared_cache="auto"`, `cache_precision="full"`: the best of full or half precision, with or without `shared_cache` | `OLLAMA_KV_CACHE_TYPE=f16`, the better of f16 and q8_0; `OLLAMA_FLASH_ATTENTION=1` |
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

Oragon here is the 0.1.10 SDK with the engine of the **next release**, set
with `ORAGON_SERVE_BIN`. That engine answers JSON with a schema faster and
loads a speech model only when speech is used, and the voice model only when
it is first used. With 0.1.10's own engine, the
previous run of this script measured 1.0 JSON answers a second at 8 at once
and up to 3.1 GB of memory.

**Many requests at once, all sharing one 1,577-token system prompt**, three
waves per level:

| At once | Oragon, 4 lanes | Ollama, 16 parallel | Ollama, 4 parallel | First token p50 / p95, Oragon | First token p50 / p95, Ollama 16 | Whole answer p99, Oragon / Ollama 16 |
|---|---|---|---|---|---|---|
| 1 | 260 tok/s (246 to 275) | 154 tok/s | 160 tok/s | 20 / 21 ms | 23 / 24 ms | 0.2 / 0.3 s |
| 2 | 295 tok/s (286 to 304) | 186 tok/s (174 to 198) | 170 tok/s | 24 / 50 ms | 32 / 512 ms | 0.9 / 1.5 s |
| 4 | 420 tok/s (403 to 436) | 289 tok/s (262 to 316) | 291 tok/s | 24 / 90 ms | 47 / 552 ms | 1.3 / 1.8 s |
| 8 | 446 tok/s (441 to 451) | 433 tok/s (399 to 467) | 372 tok/s | 414 / 957 ms | 98 / 125 ms | 2.2 / 2.2 s |
| 16 | 464 tok/s (460 to 467) | 491 tok/s (490 to 493) | 377 tok/s | 1,696 / 2,079 ms | 151 / 278 ms | 3.4 / 3.8 s |
| 32 | 466 tok/s (458 to 474) | 541 tok/s (537 to 544) | 374 tok/s | 3,624 / 4,204 ms | 1,686 / 2,225 ms | 5.4 / 5.7 s |

Past 4 at once, Oragon's free plan runs 4 and queues the rest; Ollama runs 16
at its best setting, and 4 in its own column.

**Mixed traffic**: 55% carry the shared system prompt, 25% are short
questions, 15% carry a document of about 500 tokens and 5% one of about 3,000.

| At once | | Tokens per second | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered | Peak memory |
|---|---|---|---|---|---|---|
| 8 | Oragon, 4 lanes | 207 (205 to 210) | 1,409 / 2,715 / 2,715 ms | 3.9 / 3.9 s | 16 of 16 | 1.1 GB |
| 8 | Ollama, 16 parallel | 156 (142 to 169) | 104 / 2,322 / 2,322 ms | 6.6 / 6.6 s | 16 of 16 | 3.2 GB |
| 8 | Ollama, 4 parallel | 209 (206 to 213) | 1,102 / 2,480 / 2,480 ms | 4.8 / 4.8 s | 16 of 16 | 1.7 GB |
| 32 | Oragon, 4 lanes | 234 (220 to 248) | 8,342 / 10,522 / 11,088 ms | 11.7 / 12.8 s | 64 of 64 | 1.1 GB |
| 32 | Ollama, 16 parallel | 335 (320 to 349) | 3,311 / 5,446 / 5,738 ms | 7.7 / 10.4 s | 64 of 64 | 2.8 GB |
| 32 | Ollama, 4 parallel | 270 (265 to 276) | 6,895 / 8,953 / 9,364 ms | 10.1 / 10.4 s | 64 of 64 | 1.9 GB |

**Production overload.** The same mix, 64 tokens per answer. Each runtime's
capacity was measured first, at 32 at once: 3.7 requests a second for
Oragon, 3.8 for Ollama at 16 parallel and 4.1 at 4. A declined request is
never dropped. The client keeps it and sends it again (`ClientQueue` in the
script: a short pause of its own, or the server's Retry-After, then a window
that grows with each answer and halves when a resent request is declined
again), the same code for both. On Oragon the SDK first retries a decline
itself, up to three times, as documented.

| Test | | Every one answered in | First try / resent / never | Declines | Timed out | Latency p50 / p95 / p99 | Tokens per second | Peak memory |
|---|---|---|---|---|---|---|---|---|
| 500 at once | Oragon, 4 lanes | 122 s (121 to 124) | 91 / 409 / 0 | 452 | 0 | 60 / 115 / 121 s | 181 | 1.1 GB |
| 500 at once | Ollama, 16 parallel | 86 s (85 to 88) | 500 / 0 / 0 | 0 | 0 | 44 / 83 / 86 s | 257 | 3.7 GB |
| 500 at once | Ollama, 4 parallel | 112 s | 500 / 0 / 0 | 0 | 0 | 57 / 107 / 111 s | 196 | 3.2 GB |
| 2,000 at once | Oragon, 4 lanes | 490 s (481 to 500) | 88 / 1,912 / 0 | 2,134 | 0 | 250 / 467 / 487 s | 190 | 1.1 GB |
| 2,000 at once | Ollama, 16 parallel | 372 s (365 to 378) | 2,000 / 0 / 0 | 0 | 0 | 181 / 353 / 368 s | 252 | 3.1 GB |
| 2,000 at once | Ollama, 4 parallel | 454 s (452 to 455) | 2,000 / 0 / 0 | 0 | 0 | 223 / 428 / 448 s | 204 | 4.2 GB |
| 1.5 times capacity for 60 s | Oragon, 4 lanes | 86 s (85 to 87) | 268 / 61 / 0 | 65 | 0 | 11 / 41 / 54 s | 175 | 1.1 GB |
| 1.5 times capacity for 60 s | Ollama, 16 parallel | 69 s (64 to 73) | 345 / 0 / 0 | 0 | 0 | 7 / 10 / 11 s | 222 | 2.9 GB |
| 1.5 times capacity for 60 s | Ollama, 4 parallel | 87 s | 370 / 0 / 0 | 0 | 0 | 14 / 27 / 28 s | 198 | 1.7 GB |
| 3 times capacity for 60 s | Oragon, 4 lanes | 164 s (163 to 165) | 256 / 402 / 0 | 442 | 0 | 70 / 112 / 137 s | 185 | 1.1 GB |
| 3 times capacity for 60 s | Ollama, 16 parallel | 136 s (127 to 145) | 690 / 0 / 0 | 0 | 0 | 41 / 74 / 76 s | 237 | 3.0 GB |
| 3 times capacity for 60 s | Ollama, 4 parallel | 178 s (176 to 181) | 740 / 0 / 0 | 0 | 0 | 60 / 112 / 117 s | 191 | 1.7 GB |

On both, every request was answered, none timed out or hung, and no server
crashed or restarted. Oragon turned work away at once whenever a request
would have waited more than 10 seconds, and its memory did not grow during
any test (1,120, 1,120 and 1,120 MB across the thirds of one 2,000 run).
Ollama queued everything itself without declining and finished sooner at 16
parallel; its memory rose while its queue was long and fell as it drained
(at 4 parallel, one 2,000 run: 2,862, then 1,489, then 1,427 MB, after a peak
of 4,307 MB). Tokens per second is the
mean of 10-second buckets; the result file has the whole series.

**First request, repeats and long documents**

| | Oragon | Ollama |
|---|---|---|
| Process start to the first token of a short answer, median of 5 starts (see below) | 0.28 s (0.26 to 0.29) | 0.69 s at its best setting (0.69 to 0.69); 0.68 s at 4 parallel (0.67 to 0.69) |
| First request carrying the 1,577-token prompt, model loaded | 476 ms (463 to 489) | 476 ms (475 to 477) |
| The same, Oragon with `warm_prompt=` | 41 ms (41 to 42) | |
| Second request carrying that prompt | 21 ms | 24 to 25 ms |
| The same question again, whole answer, median of 10 | with `answer_cache="auto"`: 0.2 ms in both rounds (9 of 10 from the cache); 96 ms without | 98 ms |
| A different 3,000-token document each time, first token | 1,399 ms (1,332 to 1,466) | 1,296 ms (1,286 to 1,305) |

Start-up is timed on its own, with `--part startup`: each runtime is started,
asked for a short answer and stopped five times in a row, the other one never
running, and the median is the figure
([result](results/m4-macbook-16gb-startup.json), every start kept; tuned
again, which chose `OLLAMA_NUM_PARALLEL=8` that time). The full run above
timed five starts per round too: medians of 0.29 and 0.26 s for Oragon and
0.69 s for Ollama. In every set of five the first start was the slowest, 2.4 s
for Oragon and 0.95 to 0.96 s for Ollama; the 10 Oragon starts in the start-up
result took 0.26 to 0.47 s.

**JSON that must match a schema**, 16 order extractions:

| | Oragon, `response_schema=` | Ollama, 16 parallel, `format` | Ollama, 4 parallel, `format` |
|---|---|---|---|
| Matched the schema | 16 of 16, both rounds | 16 of 16, both rounds | 16 of 16, both rounds |
| One at a time | 1.76 a second, 0.57 s each | 1.48 a second, 0.68 s each | 1.50 a second, 0.66 s each |
| 8 at once | 4.4 a second (4.3 to 4.4) | 2.4 a second (2.2 to 2.6) | 3.3 a second |

**Conversations**: 4 at once, 5 turns each, the history growing, all sharing
the system prompt. First token on turns 2 to 5, p50 / p95: Oragon 33 / 59 ms,
Oragon with `session=` 27 / 55 ms, Ollama 55 / 72 ms. `session=` keeps a
conversation through idle time and restarts; this test has neither.

**One request alone**, 256-token answers:

| | Oragon | Ollama |
|---|---|---|
| 0.5B, generation | 175 tok/s (168 to 182) | 170 tok/s |
| 0.5B, first token | 23 ms | 21 ms |
| 1.5B, generation | 84 tok/s | 85 tok/s |
| 1.5B with `draft_model=` | 81 tok/s | |

With `draft_model=`, the SDK reported that the draft confirmed about half of
what it proposed, which usually slows generation; here it did, slightly.

**Memory**, the server and its child processes at 32 at once with the shared
prompt: Oragon 1.1 GB in both rounds, Ollama 3.1 to 3.2 GB at 16 parallel and
1.4 to 1.5 GB at 4.

### What each runtime adds

What Oragon adds, as measured here:

- `warm_prompt=`: the first request carrying a long system prompt in 41 ms
  instead of 474 ms.
- `answer_cache="auto"`: a repeated question answered in 0.2 ms.
- A bounded queue with a wait limit: past it a request is declined at once
  (`EngineBusyError` in the SDK, `429` over HTTP), safe to send again. Its
  memory stayed at 1.0 to 1.1 GB in every test with the 0.5B model, overload
  included.
- JSON with a schema: 4.4 answers a second at 8 at once.
- A start in 0.28 s to the first token, against 0.69 s.
- With a shared system prompt, more tokens per second than Ollama at 1 to 8
  at once, and lower median first-token times up to 4 at once.

What Ollama adds, as measured here:

- More than 4 requests in parallel without a paid plan. At 16 it gave more
  tokens per second from 16 at once, on mixed traffic at 32 at once (335
  against 234) and finished every overload test sooner.
- It held 2,000 requests in its own queue without declining any.
- A faster first token on a new long document and on mixed traffic.

For one request alone the two generate at the same speed, within 3%.

## Answer quality

[quality.py](quality.py) measures how often each server gets the answer
right, Oragon against Ollama, on the same GGUF file at temperature 0, one
server loaded at a time. It starts both itself (Ollama on its own port, with
its own model store), so nothing already running is touched.

```sh
pip install oragon
python benchmarks/quality.py tools --gguf ./qwen2.5-1.5b-instruct-q4_k_m.gguf
python benchmarks/quality.py documents --gguf ./qwen2.5-1.5b-instruct-q4_k_m.gguf --faitheval ./faitheval
```

- **Tool calls** (`tools`): the 115 cases in [quality/](quality/) (55 core,
  30 for a general assistant, 30 with tools no model has seen), sent to each
  server's OpenAI endpoint with the same tools, 4 at once and an 8,192-token
  window on both. A case is right only when the calls match the expected
  names and arguments; a case that should call nothing is wrong on any call,
  so invented calls and invented arguments count against the server.
- **Document answers** (`documents`): FaithEval (Salesforce, ICLR 2025): 100
  questions whose answer was removed from the passage (right: a refusal) and
  100 whose passage holds an answer that contradicts common knowledge (right:
  that answer, not the model's memory). Oragon answers through `DocumentQA`,
  as an application asks; Ollama gets a plain grounded prompt a developer
  would write. One request at a time and a 4,096-token window on both. Save
  [FaithEval-unanswerable](https://huggingface.co/datasets/Salesforce/FaithEval-unanswerable-v1.0)
  and [FaithEval-counterfactual](https://huggingface.co/datasets/Salesforce/FaithEval-counterfactual-v1.0)
  as `unanswerable.jsonl` and `counterfactual.jsonl` in one folder; they are
  not copied here. Add `--no-think` for a reasoning model (qwen3), on both.

The published figures are in
[results/m4-macbook-16gb-quality-vs-ollama.json](results/m4-macbook-16gb-quality-vs-ollama.json),
drawn with [quality_chart.py](quality_chart.py). They were measured with the
next release's engine, whose answer checker reads each sentence of a document
answer against its passage and turns an unsupported answer into a refusal: on
every plan, and on the free plan for 5,000 answers a month with a free
account. For the document answers Oragon was given the passage as one
numbered source, `[1] <passage>`; `DocumentQA`, which this script uses, also
names the source, so a rerun can differ slightly. We will rerun it through
`DocumentQA` when that engine is released.

Where Ollama is ahead: tool calls on Qwen3 0.6B (106 to 101), and answers the
passage holds on Qwen2.5 0.5B (67 to 61) and Qwen3 1.7B (59 to 35), where
the checker refuses some right answers along with the wrong ones.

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
