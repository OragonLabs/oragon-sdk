# Benchmarks

Every number we publish comes from a script here, and you can run it on your
own hardware. Each result records the machine it ran on, because a number
without its machine is not a measurement.

## Model files

Every published result used these exact files, the same file on both servers.
To rerun on the very same model, fetch the file and check its SHA-256:

| Name | Quantization | File (pinned download) | Size | SHA-256 | Used for |
|---|---|---|---|---|---|
| `qwen2.5-0.5b` | Q4_K_M | [Qwen/Qwen2.5-0.5B-Instruct-GGUF / qwen2.5-0.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) | 491,400,032 bytes | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` | speed, answer quality |
| `qwen2.5-1.5b` | Q4_K_M | [Qwen/Qwen2.5-1.5B-Instruct-GGUF / qwen2.5-1.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) | 1,117,320,736 bytes | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | speed, answer quality |
| `qwen3-0.6b` | Q8_0 | [Qwen/Qwen3-0.6B-GGUF / Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) | 639,446,688 bytes | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` | answer quality |
| `qwen3-1.7b` | Q8_0 | [Qwen/Qwen3-1.7B-GGUF / Qwen3-1.7B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf) | 1,834,426,016 bytes | `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` | answer quality |
| `qwen3-4b` | Q4_K_M | [Qwen/Qwen3-4B-GGUF / Qwen3-4B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf) | 2,497,280,256 bytes | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` | answer quality |
| `phi-4-mini` | Q4_K_M | [unsloth/Phi-4-mini-instruct-GGUF / Phi-4-mini-instruct-Q4_K_M.gguf](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct-Q4_K_M.gguf) | 2,491,874,272 bytes | `88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a` | answer quality |

```sh
oragon download qwen2.5-0.5b                 # the same file, checked against its SHA-256
shasum -a 256 qwen2.5-0.5b-instruct-q4_k_m.gguf   # or check a file you downloaded yourself
```

Pass the file to a script with `--gguf` so Oragon and Ollama load the very same
file, rather than each runtime's own download. From now on each result file
records the model file's name, size and SHA-256 (`model_file`). The NVIDIA vLLM result
ran Qwen/Qwen2.5-0.5B-Instruct's original 16-bit weights against Ollama's
4-bit `qwen2.5:0.5b`, as its chart says.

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

Both answer the same number of requests at once: Oragon runs 16 lanes, and
Ollama gets `OLLAMA_NUM_PARALLEL=16` to match, not its own default.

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
Ollama through its own HTTP API. Up to 16 lanes free; more
than 16 needs a paid plan. These runs use 16 on both. A full
run with `--tune` takes about an hour and a half; `--rounds 1`,
`--part overload` and `--part startup` shorten it.

### Settings each runtime used

| | Oragon, free engine | Ollama 0.40.19 |
|---|---|---|
| Requests at once | `lanes=16` | `OLLAMA_NUM_PARALLEL=16`: 4, 8, 16 and 32 were measured when tuning, and 16 gave the most tokens per second at 32 at once; it is also Oragon's count |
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

Not used, and why: more than 16 Oragon lanes (a paid plan); `reproducible=True`
(repeatable answers, not speed, and temperature 0 already is); `ubatch` and
`--profile memory` (the engine sizes its own batch, and the memory profile is
the half-precision cache the tuning tried); Ollama's `num_thread` (the model
runs on the GPU), `num_gpu` (every layer is on the GPU by default) and
`OLLAMA_SCHED_SPREAD` (one GPU).

### Results

Apple M4 MacBook, 16 GB, 20 December 2026. Each figure is the median of two
rounds; a range is the lowest and highest round
([result](results/m4-macbook-16gb-scenarios.json), with every setting and the
raw figures; the settings are the ones the 18 December tuning chose, reused
with `--settings-from`, and Oragon at 16 lanes). The tables are printed from
the result by [scenario_tables.py](scenario_tables.py).

Oragon here is 0.1.11, SDK and engine, measured just before its release:
up to 16 lanes free.

**Many requests at once, all sharing one 1,577-token system prompt**, three waves per level:

| At once | Oragon, 16 lanes | Ollama, 16 parallel | First token p50 / p95, Oragon | First token p50 / p95, Ollama | Whole answer p99, Oragon / Ollama | Peak memory, Oragon / Ollama |
|---|---|---|---|---|---|---|
| 1 | 259 tok/s (243 to 274) | 155 tok/s (154 to 155) | 20 / 22 ms | 22 / 24 ms | 0.2 / 0.3 s | 2.2 / 2.2 GB |
| 2 | 292 tok/s (282 to 302) | 187 tok/s (175 to 198) | 23 / 49 ms | 32 / 514 ms | 0.9 / 1.5 s | 2.2 / 2.2 GB |
| 4 | 421 tok/s (389 to 452) | 306 tok/s (302 to 310) | 29 / 90 ms | 48 / 554 ms | 1.3 / 1.8 s | 2.2 / 2.2 GB |
| 8 | 576 tok/s (541 to 612) | 449 tok/s (442 to 456) | 24 / 150 ms | 101 / 118 ms | 2.0 / 2.1 s | 2.2 / 2.3 GB |
| 16 | 721 tok/s (704 to 738) | 496 tok/s | 24 / 332 ms | 162 / 267 ms | 3.1 / 3.9 s | 2.2 / 2.6 GB |
| 32 | 723 tok/s (713 to 734) | 569 tok/s (560 to 578) | 1,232 / 1,742 ms | 1,600 / 2,092 ms | 4.7 / 5.2 s | 2.2 / 3.4 GB |

**Mixed traffic**:

| At once | | Text per second (tokens) | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered | Peak memory |
|---|---|---|---|---|---|---|
| 8 | Oragon, 16 lanes | 284 (278 to 289) | 150 / 2,582 / 2,582 ms | 3.7 / 3.7 s | 16 of 16 | 2.3 GB |
| 8 | Ollama, 16 parallel | 176 (174 to 179) | 100 / 2,019 / 2,019 ms | 5.7 / 5.7 s | 16 of 16 | 3.8 GB |
| 32 | Oragon, 16 lanes | 342 (329 to 354) | 3,466 / 5,688 / 6,650 ms | 10.6 / 10.9 s | 64 of 64 | 2.3 GB |
| 32 | Ollama, 16 parallel | 370 (364 to 377) | 3,054 / 4,850 / 5,120 ms | 7.6 / 9.2 s | 64 of 64 | 4.1 GB |

**Production overload.** Capacity measured first, at 32 at once: 5.3 (5.2 to 5.4) requests a second for Oragon and 3.8 (3.6 to 3.9) for Ollama.

| Test | | Every one answered in | First try / resent / never | Declines | Timed out | Latency p50 / p95 / p99 | Peak memory |
|---|---|---|---|---|---|---|---|
| 500 at once | Oragon, 16 lanes | 102 s (98 to 106) | 138 / 362 / 0 | 400 | 0 | 51 / 97 / 102 s | 2.3 GB |
| 500 at once | Ollama, 16 parallel | 82 s | 500 / 0 / 0 | 0 | 0 | 42 / 79 / 82 s | 5.2 GB |
| 2,000 at once | Oragon, 16 lanes | 413 s (410 to 416) | 106 / 1,894 / 0 | 2,073 | 0 | 211 / 391 / 408 s | 2.3 GB |
| 2,000 at once | Ollama, 16 parallel | 337 s | 2,000 / 0 / 0 | 0 | 0 | 166 / 320 / 334 s | 6.0 GB |
| 1.5 times capacity for 60 s | Oragon, 16 lanes | 95 s (93 to 97) | 382 / 98 / 0 | 110 | 0 | 13 / 54 / 63 s | 2.3 GB |
| 1.5 times capacity for 60 s | Ollama, 16 parallel | 62 s (62 to 63) | 337 / 0 / 0 | 0 | 0 | 4 / 5 / 5 s | 3.6 GB |
| 3 times capacity for 60 s | Oragon, 16 lanes | 186 s (184 to 189) | 396 / 562 / 0 | 619 | 0 | 82 / 131 / 150 s | 2.3 GB |
| 3 times capacity for 60 s | Ollama, 16 parallel | 121 s (117 to 126) | 674 / 0 / 0 | 0 | 0 | 33 / 60 / 62 s | 3.5 GB |

**First request, repeats and long documents**

| | Oragon | Ollama |
|---|---|---|
| Process start to the first token of a short answer, median of 5 starts | 0.32 s (0.31 to 0.33) | 0.68 s (0.68 to 0.69) |
| First request carrying the 1,577-token prompt, model loaded | 460 ms (460 to 461) | 470 ms (470 to 471) |
| The same, Oragon with `warm_prompt=` | 40 ms | |
| Second request carrying that prompt | 21 ms (20 to 22) | 80 ms (25 to 134) |
| The same question again, whole answer, median of 10 | with `answer_cache="auto"`: 0.3 ms (0.2 to 0.4) (18 of 20 from the cache); 95 ms (95 to 96) without | 96 ms |
| A different 3,000-token document each time, first token | 1,376 ms (1,312 to 1,441) | 1,160 ms (1,159 to 1,162) |

**Orders read from messages** (JSON that must match a schema), 16 orders:

| | Oragon | Ollama, 16 parallel |
|---|---|---|
| 1 at once | 1.7 a second (1.7 to 1.8), 16 of 16 right | 1.5 a second, 16 of 16 right |
| 8 at once | 5.5 a second (5.4 to 5.5), 16 of 16 right | 2.2 a second (2.1 to 2.3), 16 of 16 right |

**Conversations**: 4 at once, 5 turns each. First token on turns 2 to 5, p50 / p95: Oragon 36 / 74 ms, Oragon with `session=` 32 / 94 ms, Ollama 57 / 78 ms.

**One request alone**, 256-token answers:

| | Oragon | Ollama |
|---|---|---|
| 0.5B, generation | 191 tok/s (184 to 197) | 175 tok/s (174 to 175) |
| 0.5B, first token | 25 ms | 21 ms |
| 1.5B, generation | 86 tok/s | 86 tok/s (86 to 87) |
| 1.5B with `draft_model=` | 82 tok/s | |

On both, every request was answered, none timed out or hung, and no server
crashed or restarted. Oragon turned work away at once whenever a request
would have waited more than 10 seconds, and the client sent it again; its
peak memory was 2.3 GB in every overload test. Ollama queued everything
itself without declining and finished every overload test sooner; its peak
memory reached 6.0 GB during the 2,000-request flood.

### What each runtime adds

What Oragon adds, as measured here:

- With a shared system prompt, more tokens per second at every level from 1
  to 32 at once: 721 against 496 at 16, 723 against 569 at 32.
- A lower 95th-percentile first token at 2, 4 and 32 at once.
- JSON with a schema: 5.5 answers a second at 8 at once, against 2.2.
- `warm_prompt=`: the first request carrying a long system prompt in 40 ms
  instead of 460 ms.
- `answer_cache="auto"`: a repeated question answered in 0.3 ms.
- A start in 0.32 s to the first token, against 0.68 s.
- More capacity under mixed load (5.3 requests a second against 3.8), and
  less memory: 2.2 to 2.3 GB in every test, against 2.2 to 6.0 GB.
- A bounded queue with a wait limit: past it a request is declined at once
  (`EngineBusyError` in the SDK, `429` over HTTP), safe to send again.

What Ollama adds, as measured here:

- It finished every overload test sooner, holding all 2,000 requests in its
  own queue without declining any (337 s against 413 s).
- More tokens per second on mixed traffic at 32 at once (370 against 342).
- A faster first token on a new long document (1,160 ms against 1,376 ms) and
  for one request alone (21 ms against 25 ms).

For one request alone the two generate at about the same speed: 191 against
175 tokens a second with the 0.5B model, 86 each with the 1.5B.

### On an NVIDIA T4, Oragon on vLLM

On NVIDIA GPUs Oragon uses its vLLM engine (`pip install "oragon[gpu]"`,
`oragon serve MODEL --gpu auto`). Kaggle T4, 20 December 2026, Oragon 0.1.11
with `--gpu auto --lanes 16` (Qwen2.5-0.5B, 16-bit) against Ollama 0.40.25 with
`OLLAMA_NUM_PARALLEL=16` (qwen2.5:0.5b, 4-bit), one at a time, 128 tokens per
answer, 3 waves per level ([result](results/kaggle-t4-vllm-vs-ollama.json),
[chart](../docs/media/benchmark-vllm-vs-ollama-t4.svg)). Not the same file.

| At once | Text per second, Oragon | Text per second, Ollama | First word, Oragon / Ollama (median) |
|---|---|---|---|
| 1 | 173 | **238** | 24 / **16** ms |
| 2 | **356** | 62 | 35 / **24** ms |
| 4 | **644** | 503 | 52 / **39** ms |
| 8 | **1,181** | 580 | 70 / **68** ms |
| 16 | **2,059** | 748 | **83** / 135 ms |
| 32 | **2,019** | 730 | **1,051** / 2,630 ms |

Memory: Oragon 5.1 GB (vLLM reserves memory up front), Ollama 1.5 GB.

### On an NVIDIA T4, llama.cpp engine

For the record: the same T4 with Oragon's llama.cpp engine, the same model
file on both. On NVIDIA GPUs, use the vLLM engine above.


The same script on a Kaggle machine with an NVIDIA Tesla T4 and 4 CPUs, 20
December 2026, Oragon 0.1.11 against Ollama 0.40.25, 16 lanes on
both, the same model files ([result](results/kaggle-t4-scenarios.json),
[chart](../docs/media/benchmark-vs-ollama-t4.svg)). One round: a full run
sends more than 10 million chat tokens, where a computer with no Oragon
account is asked for a free one, and in the second round the overload tests
reached it, so only the first is shown.

**Many requests at once, all sharing one 1,577-token system prompt**, three waves per level:

| At once | Oragon, 16 lanes | Ollama, 16 parallel | First token p50 / p95, Oragon | First token p50 / p95, Ollama | Whole answer p99, Oragon / Ollama | Peak memory, Oragon / Ollama |
|---|---|---|---|---|---|---|
| 1 | 388 tok/s | 236 tok/s | 17 / 17 ms | 21 / 23 ms | 0.1 / 0.5 s | 1.2 / 0.7 GB |
| 2 | 317 tok/s | 34 tok/s | 19 / 51 ms | 28 / 9,968 ms | 0.9 / 10.6 s | 1.2 / 0.9 GB |
| 4 | 372 tok/s | 342 tok/s | 22 / 87 ms | 33 / 215 ms | 1.2 / 1.2 s | 1.2 / 0.8 GB |
| 8 | 521 tok/s | 456 tok/s | 24 / 134 ms | 75 / 158 ms | 2.4 / 2.1 s | 1.2 / 0.9 GB |
| 16 | 553 tok/s | 525 tok/s | 41 / 320 ms | 153 / 287 ms | 4.3 / 3.3 s | 1.2 / 1.2 GB |
| 32 | 503 tok/s | 553 tok/s | 1,158 / 2,642 ms | 1,488 / 1,942 ms | 6.3 / 5.1 s | 1.2 / 1.9 GB |

**Mixed traffic**:

| At once | | Text per second (tokens) | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered | Peak memory |
|---|---|---|---|---|---|---|
| 8 | Oragon, 16 lanes | 404 | 118 / 1,495 / 1,495 ms | 2.4 / 2.4 s | 16 of 16 | 1.2 GB |
| 8 | Ollama, 16 parallel | 272 | 86 / 987 / 987 ms | 3.6 / 3.6 s | 16 of 16 | 2.3 GB |
| 32 | Oragon, 16 lanes | 522 | 2,108 / 2,782 / 3,866 ms | 6.0 / 6.5 s | 64 of 64 | 1.2 GB |
| 32 | Ollama, 16 parallel | 474 | 2,174 / 2,864 / 3,097 ms | 6.1 / 6.4 s | 64 of 64 | 2.5 GB |

**Production overload.** Capacity measured first, at 32 at once: 7.5 requests a second for Oragon and 7.2 for Ollama.

| Test | | Every one answered in | First try / resent / never | Declines | Timed out | Latency p50 / p95 / p99 | Peak memory |
|---|---|---|---|---|---|---|---|
| 500 at once | Oragon, 16 lanes | 53 s | 227 / 273 / 0 | 283 | 0 | 26 / 51 / 53 s | 1.2 GB |
| 500 at once | Ollama, 16 parallel | 54 s | 500 / 0 / 0 | 0 | 0 | 27 / 51 / 53 s | 3.4 GB |
| 2,000 at once | Oragon, 16 lanes | 206 s | 204 / 1,796 / 0 | 1,956 | 0 | 104 / 194 / 204 s | 1.2 GB |
| 2,000 at once | Ollama, 16 parallel | 217 s | 2,000 / 0 / 0 | 0 | 0 | 108 / 206 / 213 s | 9.1 GB |
| 1.5 times capacity for 60 s | Oragon, 16 lanes | 66 s | 672 / 0 / 0 | 0 | 0 | 5 / 7 / 8 s | 1.2 GB |
| 1.5 times capacity for 60 s | Ollama, 16 parallel | 72 s | 646 / 0 / 0 | 0 | 0 | 7 / 12 / 13 s | 9.2 GB |
| 3 times capacity for 60 s | Oragon, 16 lanes | 137 s | 750 / 594 / 0 | 636 | 0 | 18 / 88 / 100 s | 1.2 GB |
| 3 times capacity for 60 s | Ollama, 16 parallel | 144 s | 1,292 / 0 / 0 | 0 | 0 | 44 / 81 / 84 s | 9.2 GB |

**First request, repeats and long documents**

| | Oragon | Ollama |
|---|---|---|
| Process start to the first token of a short answer, median of 5 starts | 1.55 s | 11.47 s |
| First request carrying the 1,577-token prompt, model loaded | 172 ms | 180 ms |
| The same, Oragon with `warm_prompt=` | 42 ms | |
| Second request carrying that prompt | 21 ms | 21 ms |
| The same question again, whole answer, median of 10 | with `answer_cache="auto"`: 0.7 ms (10 of 10 from the cache); 86 ms without | 72 ms |
| A different 3,000-token document each time, first token | 349 ms | 371 ms |

**Orders read from messages** (JSON that must match a schema), 16 orders:

| | Oragon | Ollama, 16 parallel |
|---|---|---|
| 1 at once | 2.2 a second, 16 of 16 right | 1.6 a second, 16 of 16 right |
| 8 at once | 5.0 a second, 16 of 16 right | 1.9 a second, 16 of 16 right |

**Conversations**: 4 at once, 5 turns each. First token on turns 2 to 5, p50 / p95: Oragon 23 / 41 ms, Oragon with `session=` 22 / 54 ms, Ollama 40 / 83 ms.

**One request alone**, 256-token answers:

| | Oragon | Ollama |
|---|---|---|
| 0.5B, generation | 221 tok/s | 256 tok/s |
| 0.5B, first token | 12 ms | 22 ms |
| 1.5B, generation | 148 tok/s | 134 tok/s |
| 1.5B with `draft_model=` | 147 tok/s | |

### CPU only

The same script with `--cpu` on the Apple M4: Oragon with `cpu=True`, Ollama
with `num_gpu` 0, 16 lanes on both, two rounds
([result](results/m4-macbook-16gb-cpu-scenarios.json),
[chart](../docs/media/benchmark-vs-ollama-cpu.svg)). In the floods, Ollama's
unanswered requests were still waiting when the script's 10-minute limit per
request ran out; Oragon turned work away as busy and the client resent it,
so every request was answered.

**Many requests at once, all sharing one 1,577-token system prompt**, three waves per level:

| At once | Oragon, 16 lanes | Ollama, 16 parallel | First token p50 / p95, Oragon | First token p50 / p95, Ollama | Whole answer p99, Oragon / Ollama | Peak memory, Oragon / Ollama |
|---|---|---|---|---|---|---|
| 1 | 118 tok/s (117 to 119) | 74 tok/s (70 to 78) | 71 / 76 ms | 154 / 162 ms | 1.1 / 1.1 s | 2.3 / 2.1 GB |
| 2 | 148 tok/s (143 to 153) | 48 tok/s (44 to 52) | 70 / 152 ms | 152 / 4,232 ms | 1.8 / 7.1 s | 2.3 / 2.1 GB |
| 4 | 164 tok/s (146 to 182) | 66 tok/s (64 to 68) | 86 / 261 ms | 218 / 4,533 ms | 2.9 / 9.3 s | 2.3 / 2.2 GB |
| 8 | 193 tok/s (170 to 215) | 100 tok/s (96 to 103) | 106 / 501 ms | 584 / 829 ms | 5.7 / 9.7 s | 2.3 / 2.3 GB |
| 16 | 222 tok/s (216 to 228) | 100 tok/s (98 to 102) | 122 / 1,015 ms | 620 / 1,796 ms | 9.4 / 20.0 s | 2.3 / 2.4 GB |
| 32 | 206 tok/s (187 to 225) | 99 tok/s (96 to 103) | 4,460 / 6,718 ms | 10,179 / 13,352 ms | 15.6 / 32.1 s | 2.0 / 2.7 GB |

**Mixed traffic**:

| At once | | Text per second (tokens) | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered | Peak memory |
|---|---|---|---|---|---|---|
| 8 | Oragon, 16 lanes | 85 (63 to 107) | 264 / 10,442 / 10,442 ms | 13.8 / 13.8 s | 16 of 16 | 1.6 GB |
| 8 | Ollama, 16 parallel | 40 (37 to 42) | 358 / 19,444 / 19,444 ms | 28.9 / 28.9 s | 16 of 16 | 2.8 GB |
| 32 | Oragon, 16 lanes | 116 (104 to 127) | 10,927 / 19,548 / 21,482 ms | 31.9 / 35.9 s | 64 of 64 | 1.5 GB |
| 32 | Ollama, 16 parallel | 51 (50 to 52) | 26,268 / 45,702 / 48,751 ms | 60.8 / 79.7 s | 64 of 64 | 2.7 GB |

**Production overload.** Capacity measured first, at 32 at once: 1.5 (1.1 to 1.8) requests a second for Oragon and 0.5 for Ollama.

| Test | | Every one answered in | First try / resent / never | Declines | Timed out | Latency p50 / p95 / p99 | Peak memory |
|---|---|---|---|---|---|---|---|
| 500 at once | Oragon, 16 lanes | 288 s (283 to 292) | 50 / 450 / 0 | 500 | 0 | 143 / 281 / 288 s | 2.3 GB |
| 500 at once | Ollama, 16 parallel | 604 s | 456 / 0 / 44 | 0 | 44 | 312 / 575 / 603 s | 3.7 GB |
| 2,000 at once | Oragon, 16 lanes | 1,141 s (1,108 to 1,174) | 54 / 1,946 / 0 | 2,140 | 0 | 588 / 1,093 / 1,134 s | 1.9 GB |
| 2,000 at once | Ollama, 16 parallel | 605 s (604 to 606) | 454 / 0 / 1,546 | 0 | 1,546 | 313 / 581 / 605 s | 2.2 GB |
| 1.5 times capacity for 60 s | Oragon, 16 lanes | 77 s (63 to 91) | 116 / 16 / 0 | 19 | 0 | 12 / 28 / 33 s | 1.6 GB |
| 1.5 times capacity for 60 s | Ollama, 16 parallel | 70 s | 42 / 0 / 0 | 0 | 0 | 4 / 20 / 20 s | 1.6 GB |
| 3 times capacity for 60 s | Oragon, 16 lanes | 148 s (120 to 176) | 128 / 136 / 0 | 160 | 0 | 46 / 105 / 121 s | 1.6 GB |
| 3 times capacity for 60 s | Ollama, 16 parallel | 111 s (111 to 112) | 84 / 0 / 0 | 0 | 0 | 43 / 64 / 66 s | 1.5 GB |

**First request, repeats and long documents**

| | Oragon | Ollama |
|---|---|---|
| Process start to the first token of a short answer, median of 5 starts | 0.53 s (0.51 to 0.55) | 0.88 s (0.73 to 1.02) |
| First request carrying the 1,577-token prompt, model loaded | 1,652 ms (1,635 to 1,669) | 3,640 ms (3,500 to 3,780) |
| The same, Oragon with `warm_prompt=` | 111 ms (94 to 128) | |
| Second request carrying that prompt | 56 ms (47 to 64) | 116 ms (116 to 117) |
| The same question again, whole answer, median of 10 | with `answer_cache="auto"`: 0.4 ms (0.3 to 0.6) (20 of 20 from the cache); 110 ms without | 110 ms |
| A different 3,000-token document each time, first token | 4,138 ms (4,112 to 4,164) | 14,421 ms (14,416 to 14,426) |

**Orders read from messages** (JSON that must match a schema), 16 orders:

| | Oragon | Ollama, 16 parallel |
|---|---|---|
| 1 at once | 1.3 a second, 16 of 16 right | 1.2 a second, 16 of 16 right |
| 8 at once | 2.5 a second (2.5 to 2.6), 16 of 16 right | 1.3 a second (1.2 to 1.3), 16 of 16 right |

**Conversations**: 4 at once, 5 turns each. First token on turns 2 to 5, p50 / p95: Oragon 110 / 244 ms, Oragon with `session=` 101 / 170 ms, Ollama 293 / 512 ms.

**One request alone**, 256-token answers:

| | Oragon | Ollama |
|---|---|---|
| 0.5B, generation | 139 tok/s (138 to 141) | 141 tok/s |
| 0.5B, first token | 64 ms (55 to 74) | 80 ms (80 to 81) |
| 1.5B, generation | 66 tok/s (66 to 67) | 61 tok/s |
| 1.5B with `draft_model=` | 66 tok/s (66 to 67) | |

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
0.1.11 engine, whose answer checker reads each sentence of a document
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
- **Match the parallelism, and show each runtime's best.** Oragon answers up
  to 16 requests at once on the free plan, so Ollama is measured at the same
  number (`OLLAMA_NUM_PARALLEL`), and at its own best setting, which can be
  more. Every result names the settings of both.
- **Show where Ollama is ahead, in words as well as numbers.**
- **Say "requests at once", not "users".** A request is not a person.
- **Keep speed and quality apart.** Accuracy comes from the model, not the
  runtime: the same model file answers equally well on any of them.

## Results we have published

The scenario results are under [Scenarios](#scenarios), at 16 lanes on both.
Matched lanes at 4, an earlier record of the published 0.1.10, from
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

More than 16 lanes needs a paid plan. For a single request on a Mac GPU, the 20 December scenario run had
both at about the same speed (86 tokens a second each with the 1.5B model)
and Ollama's first token 4 ms sooner; the earlier runs above had Ollama
ahead. Accuracy is the model's, not the runtime's: the same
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
