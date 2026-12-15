# Bench and eval

Two free commands that work on any server that speaks the OpenAI API:
Oragon's engine, Ollama, LM Studio, other open servers, or a cloud API.

| Command | Answers |
|---|---|
| `oragon bench` | How fast is it, and are the answers still right when it is busy? |
| `oragon eval` | Does the model still pass my cases? (exit code for CI) |

Both find a server on this machine with `--base-url auto` (the default), or
take its address: `--base-url http://127.0.0.1:11434/v1`. Pick the model with
`--model` (default: the first one the server lists) and pass `--api-key` when
the server needs one.

## oragon bench

```bash
oragon bench --model qwen2.5:0.5b
oragon bench --concurrency 1,4,16 --requests 32 --check json
oragon bench --base-url http://gpu-box:8000/v1 --compare http://127.0.0.1:11434/v1
oragon bench --audio call.wav --reference "I want to check my balance" --model whisper-1
```

It sends the same requests at each concurrency level and reports, per level:

| Column | Meaning |
|---|---|
| `TTFT p50` / `p95` | time to the first token |
| `ITL` | time between tokens |
| `tok/s req` | tokens per second for one request |
| `tok/s all` | tokens per second for the whole server |
| `req/s` | finished requests per second |
| `err` | failed requests; the codes are listed under the table |
| `pass` | share of answers that passed `--check` |

`--check` is what an answer must satisfy, measured under load:

| Check | Passes when |
|---|---|
| `json` | the answer is JSON (asked for the way `response_schema` asks) |
| `json:schema.json` | the answer is JSON that fits the schema |
| `choice:approve,reject` | the answer is one of the labels |
| `contains:WORD` | the answer contains the word (any case) |

Speed alone hides a common problem: a server can stay fast under load while
more of its answers break. The `pass` column shows it.

Good to know:

- 8 requests per level by default (`--requests`), plus one warm-up request
  that is not counted (`--warmup`).
- Requests are not retried. A busy or rate-limited answer is counted as an
  error, by code (`overloaded`, `rate_limited`, `timeout`, ...).
- `choice` answers are not streamed, so that level shows time per answer
  instead of time to first token.
- `--prompts FILE` uses one prompt per line, in turn.
- `--compare URL` measures a second server the same way and shows both side
  by side (`--compare-model`, `--compare-api-key` if they differ).
- `--audio FILE --reference TEXT` measures speech to text instead: word error
  rate (`WER`, lowercase words, punctuation ignored) and real-time factor
  (`RTF`, time to transcribe divided by the length of the recording).
- `--json` prints the results as JSON.

Exit code: 0 when it measured, 1 when a server could not be reached or every
request failed, 2 for wrong arguments.

## oragon eval

```bash
oragon eval cases.jsonl --model qwen2.5:0.5b
oragon eval cases.jsonl --junit results.xml --json results.json
oragon eval cases.jsonl --baseline last-week.json
```

A case file has one case per line (blank lines and lines starting with `#`
are skipped). A `.json` file holding a list of cases also works.

```jsonl
{"id": "capital", "prompt": "Capital of France? One word.", "check": {"kind": "equals", "value": "Paris", "ignore_case": true}}
{"id": "refund", "prompt": "Customer asks for a refund after 90 days.", "check": {"kind": "choice", "choices": ["approve", "reject"], "expected": "reject"}}
{"id": "invoice", "prompt": "Invoice 42 is for $10.", "check": {"kind": "json_schema", "schema": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}, "expect": {"number": 42}}}
{"id": "sources", "prompt": "When was it founded?", "context": "[1] Founded in 2024.", "check": {"kind": "cites", "markers": ["[1]"]}}
{"id": "unknown", "prompt": "What is the CEO's phone number?", "check": {"kind": "refuses"}}
{"id": "tone", "prompt": "Reply to an angry customer.", "judge": "Polite, short, offers a next step."}
```

Each case has `prompt` or `messages` (a list of `role` and `content`), and
may add `id`, `system`, `context` and `max_tokens`.

| Check `kind` | Passes when | Fields |
|---|---|---|
| `equals` | the answer is exactly the value | `value`, `ignore_case` |
| `contains` | the answer contains every value (any case) | `value` (text or list) |
| `regex` | the pattern matches | `pattern`, `ignore_case` |
| `json_schema` | the SDK returns JSON that fits the schema | `schema`, `expect` (optional field values) |
| `choice` | the model picks the expected label | `choices`, `expected` |
| `cites` | the answer contains the citation markers | `markers`, `require` (`all` or `any`) |
| `refuses` | the answer declines with a marker | `markers` (default `NO_ANSWER`) |

`judge` is a rubric scored by a model. It is reported but never fails the
run. By default the same server and model grade the answer; use
`--judge-base-url` and `--judge-model` for another one, or `--no-judge` to
skip it.

| Option | Does |
|---|---|
| `--junit FILE` | JUnit XML for CI |
| `--json FILE` | the full result (`-` prints it) |
| `--baseline FILE` | compares with an earlier `--json` result: regressions, fixes, new and removed cases |
| `--concurrency N` | cases run at once (default 4) |
| `--temperature` | default 0, so runs repeat |

Exit code: 0 when every check passes, 1 when any fails or the server cannot
be reached, 2 when the case file or arguments are wrong. Errors in a case
file name the file and line.
