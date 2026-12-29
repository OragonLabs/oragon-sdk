# Benchmarks

Every number we publish comes from a script here, and you can run it on your
own hardware. Each result records the machine it ran on, because a number
without its machine is not a measurement.

## Model files

Published chat results used these exact files, the same file on both servers.
The exception is the NVIDIA T4, where Oragon runs a 16-bit model and Ollama a
4-bit one.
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
records the model file's name, size and SHA-256 (`model_file`). The NVIDIA T4 result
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

### On an NVIDIA T4

On NVIDIA GPUs: `pip install "oragon[gpu]"`, then `oragon serve MODEL --gpu auto`.
NVIDIA Tesla T4 (4 CPUs, 31 GB), 26 December 2026, Oragon 0.1.15 with
`--gpu auto --lanes 16` (Qwen2.5-0.5B, 16-bit) against Ollama 0.40.26 with
`OLLAMA_NUM_PARALLEL=16` (qwen2.5:0.5b, 4-bit), one at a time. Not the same
file: Oragon runs the 16-bit model, Ollama the 4-bit one. A 4-bit file is
smaller and quicker to read, and usually less accurate, most of all on small
models; the speeds below are Oragon at full precision.

**Text per second**, 128 tokens per answer, 3 waves per level
([result](results/nvidia-t4-vs-ollama.json),
[chart](../docs/media/benchmark-vs-ollama-t4.svg)):

| At once | Text per second, Oragon | Text per second, Ollama | First word, Oragon / Ollama (median) |
|---|---|---|---|
| 1 | 171 | **239** | 24 / **16** ms |
| 2 | **350** | 64¹ | 35 / **23** ms |
| 4 | **639** | 526 | 48 / **31** ms |
| 8 | **1,197** | 650 | 55 / **49** ms |
| 16 | **2,080** | 743 | **62** / 79 ms |
| 32 | **2,021** | 771 | **1,035** / 2,532 ms |

¹ One of Ollama's requests waited 9.4 s for its first word in this row, which
pulls its average down.

**Scenarios**, two rounds, median of the two
([result](results/nvidia-t4-scenarios.json)):

| Test | Oragon | Ollama |
|---|---|---|
| Text per second, 32 at once, one 1,577-token shared system prompt | **861** | 523 |
| Orders read from messages (JSON), 8 at once | **10.4 a second** | 1.9 a second |
| Memory on the computer (RAM), 2,000 requests at once | **4.7 GB** | 9.4 GB |
| 2,000 requests at once, all answered in | 217 s | 215 s |
| One request alone, 256-token answers² | 152 tok/s | **255 tok/s** |
| Start to the first word | 61 s | **7.3 s** |
| New long document, time to first word | 1,123 ms | **396 ms** |
| The same question asked again, whole answer | 172 ms | **72 ms** |

² A different test from the first row of the table above, which uses 128-token
answers and counts the whole request. This one measures the speed once the
answer has started.

Memory here is the computer's RAM. Oragon also reserves most of the GPU's
memory up front, so its card memory is higher than Ollama's. The answer cache
and draft model are not available on the GPU engine yet, so they were not
measured. In the 2,000 flood Oragon turned work away as busy with a
10-second queue limit and the client resent it; Ollama queued every request.
The rate tests (1.5 and 3 times capacity) are left out: each runtime was run
at its own capacity figure, and Oragon's was measured too low, so the two did
not run at the same rates.

### CPU only

The same script with `--cpu` on the Apple M4: Oragon with `cpu=True`, Ollama
with `num_gpu` 0, 16 lanes on both, two rounds
([result](results/m4-macbook-16gb-cpu-scenarios.json),
[chart](../docs/media/benchmark-vs-ollama-cpu.svg)). In the floods, Ollama's
unanswered requests were still waiting when the script's 10-minute limit per
request ran out; Oragon turned work away as busy and the client resent it,
so every request was answered.

Measured on 29 December 2026 with a build of Oragon that is not released yet.
Oragon 0.1.11 gave 222 tok/s in the same test at 16 at once, on 20 December,
against 100 for Ollama. In the rate tests each runtime is sent a multiple of
its own capacity, so Oragon was sent more requests than Ollama.

**Many requests at once, all sharing one 1,577-token system prompt**, three waves per level:

| At once | Oragon, 16 lanes | Ollama, 16 parallel | First token p50 / p95, Oragon | First token p50 / p95, Ollama | Whole answer p99, Oragon / Ollama | Peak memory, Oragon / Ollama |
|---|---|---|---|---|---|---|
| 1 | 118 tok/s (114 to 123) | 74 tok/s (69 to 78) | 64 / 70 ms | 152 / 159 ms | 1.1 / 1.0 s | 2.2 / 2.2 GB |
| 2 | 150 tok/s (146 to 154) | 48 tok/s (44 to 52) | 65 / 128 ms | 151 / 4,167 ms | 1.8 / 6.9 s | 2.2 / 2.2 GB |
| 4 | 174 tok/s (168 to 181) | 66 tok/s (64 to 68) | 85 / 224 ms | 212 / 4,481 ms | 3.0 / 9.3 s | 2.2 / 2.2 GB |
| 8 | 218 tok/s (217 to 219) | 93 tok/s (85 to 100) | 94 / 400 ms | 362 / 1,077 ms | 4.7 / 11.7 s | 2.2 / 2.3 GB |
| 16 | 236 tok/s (235 to 236) | 104 tok/s (102 to 105) | 119 / 871 ms | 723 / 1,716 ms | 9.0 / 19.1 s | 2.2 / 2.6 GB |
| 32 | 227 tok/s (221 to 232) | 99 tok/s (96 to 102) | 4,254 / 5,876 ms | 10,151 / 14,099 ms | 14.7 / 33.8 s | 2.2 / 3.4 GB |

**Mixed traffic**:

| At once | | Text per second (tokens) | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered | Peak memory |
|---|---|---|---|---|---|---|
| 8 | Oragon, 16 lanes | 113 (110 to 115) | 489 / 7,388 / 7,388 ms | 9.8 / 9.8 s | 16 of 16 | 2.2 GB |
| 8 | Ollama, 16 parallel | 42 (41 to 42) | 332 / 19,824 / 19,824 ms | 27.9 / 27.9 s | 16 of 16 | 3.8 GB |
| 32 | Oragon, 16 lanes | 130 (126 to 136) | 8,466 / 15,132 / 21,714 ms | 27.6 / 28.7 s | 64 of 64 | 2.2 GB |
| 32 | Ollama, 16 parallel | 51 | 24,560 / 45,592 / 47,757 ms | 59.1 / 80.0 s | 64 of 64 | 4.1 GB |

**Production overload.** Capacity measured first, at 32 at once: 2.0 (2.0 to 2.1) requests a second for Oragon and 0.5 for Ollama.

| Test | | Every one answered in | First try / resent / never | Declines | Timed out | Latency p50 / p95 / p99 | Peak memory |
|---|---|---|---|---|---|---|---|
| 500 at once | Oragon, 16 lanes | 267 s (264 to 271) | 136 / 364 / 0 | 386 | 0 | 94 / 194 / 266 s | 2.3 GB |
| 500 at once | Ollama, 16 parallel | 606 s (605 to 607) | 450 / 0 / 50 | 0 | 50 | 317 / 584 / 606 s | 4.4 GB |
| 2,000 at once | Oragon, 16 lanes | 1,091 s (1,089 to 1,094) | 128 / 1,872 / 0 | 2,032 | 0 | 415 / 752 / 1,034 s | 2.3 GB |
| 2,000 at once | Ollama, 16 parallel | 606 s | 460 / 0 / 1,540 | 0 | 1,540 | 320 / 592 / 605 s | 4.2 GB |
| 1.5 times capacity for 60 s | Oragon, 16 lanes | 108 s (105 to 110) | 178 / 2 / 0 | 2 | 0 | 17 / 56 / 87 s | 2.3 GB |
| 1.5 times capacity for 60 s | Ollama, 16 parallel | 71 s | 42 / 0 / 0 | 0 | 0 | 4 / 20 / 21 s | 2.1 GB |
| 3 times capacity for 60 s | Oragon, 16 lanes | 194 s (188 to 200) | 282 / 80 / 0 | 84 | 0 | 22 / 121 / 165 s | 2.3 GB |
| 3 times capacity for 60 s | Ollama, 16 parallel | 112 s | 83 / 0 / 0 | 0 | 0 | 43 / 64 / 66 s | 1.8 GB |

**First request, repeats and long documents**

| | Oragon | Ollama |
|---|---|---|
| Process start to the first token of a short answer, median of 5 starts | 0.49 s | 0.73 s |
| First request carrying the 1,577-token prompt, model loaded | 1,654 ms (1,650 to 1,658) | 3,475 ms (3,449 to 3,501) |
| The same, Oragon with `warm_prompt=` | 93 ms (75 to 111) | |
| Second request carrying that prompt | 48 ms (47 to 48) | 118 ms (117 to 118) |
| The same question again, whole answer, median of 10 | with `answer_cache="auto"`: 0.2 ms (0.1 to 0.2) (20 of 20 from the cache); 105 ms without | 110 ms |
| A different 3,000-token document each time, first token | 4,048 ms (3,961 to 4,136) | 14,618 ms (14,584 to 14,652) |

**Orders read from messages** (JSON that must match a schema), 16 orders:

| | Oragon | Ollama, 16 parallel |
|---|---|---|
| 1 at once | 1.3 a second, 16 of 16 right | 1.2 a second, 16 of 16 right |
| 8 at once | 2.7 a second (2.6 to 2.7), 16 of 16 right | 1.4 a second (1.2 to 1.5), 16 of 16 right |

**Conversations**: 4 at once, 5 turns each. First token on turns 2 to 5, p50 / p95: Oragon 116 / 240 ms, Oragon with `session=` 117 / 200 ms, Ollama 444 / 518 ms.

**One request alone**, 256-token answers:

| | Oragon | Ollama |
|---|---|---|
| 0.5B, generation | 147 tok/s (145 to 150) | 140 tok/s (139 to 140) |
| 0.5B, first token | 61 ms (48 to 74) | 82 ms (80 to 84) |
| 1.5B, generation | 66 tok/s | 61 tok/s (61 to 62) |
| 1.5B with `draft_model=` | 66 tok/s | |

## Speech and voice, on the CPU

Oragon's speech to text and text to speech run on the CPU, on every machine;
a GPU is not needed and, when there is one, speech does not use it.
[voice.py](voice.py) transcribes 73 recorded clips (481 seconds of read
English, LibriSpeech) and speaks 12 sentences.

```sh
pip install oragon                   # and install Ollama
python benchmarks/voice.py
```

| Oragon, CPU only | Apple M4, 10 cores, 16 GB, Oragon 0.1.11 | Linux x86-64, 4 CPUs, 31 GB, Oragon 0.1.10 |
|---|---|---|
| All 481 seconds of audio transcribed in | 14.3 s (33.6 times real time) | 65.2 s (7.4 times real time) |
| Words wrong, out of 100 | 7.3 | 7.8 |
| Text to speech, seconds of audio made per second | 9.3 | 1.9 |
| Text to speech, median wait for the first sound | 156 ms | 1,889 ms |
| Spoken sentences transcribed back, words wrong out of 100: by Oragon / by Ollama | 0.0 / 1.6 | 7.0 / 5.5 |

20 December 2026 ([M4 result](results/m4-macbook-16gb-voice-vs-ollama.json),
[Linux result](results/nvidia-t4-voice-vs-ollama.json)). The Linux machine
also has an NVIDIA T4, which Oragon's speech did not use. It ran the older
version and has not been rerun, so the two columns differ in version as well
as in processor. On four CPUs, text to speech keeps ahead of playback but
starts slowly.

**Against Ollama.** On the M4, Ollama's speech models run only on the Apple
GPU, so this is Oragon on the CPU against Ollama on the GPU
([chart](../docs/media/voice-vs-ollama.svg)):

| Apple M4 | Oragon, CPU | Ollama, Apple GPU |
|---|---|---|
| Words wrong, out of 100 | **7.3** | 8.1 |
| Transcribing, times real time | **33.6** | 14.0 |
| First word heard, median | **158 ms** | 187 ms |
| Speaking, times real time | 9.3 | **44.0** |

On the Linux machine, with the NVIDIA card available to it, Ollama
transcribed faster (23.3 times real time against 7.4) with more words wrong
(8.6 against 7.8); its text to speech model could not be installed there. We
have not measured Ollama's speech on a CPU.

**Voice agent**, [voice_agent.py](voice_agent.py), Apple M4: speech on the
CPU and the chat model on the GPU. The agent's first word comes 746 ms after
the caller stops, and it goes quiet 97 ms after being talked over (medians of
20, [result](results/m4-macbook-16gb-voice-agent.json)). We have not measured
a whole call with the chat model on the CPU too.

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

- **Same machine, one runtime loaded at a time, and the same model file.**
  Where the files differ, as on the NVIDIA T4, the result says so.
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
