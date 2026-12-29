# Good first issues: unmapped servers

Each section below is an issue ready to file, for a cell of the server
matrix the SDK does not know yet. Each needs the server running on your
machine with a small model, and no change to Python code: a profile file, a
fixture and a line of docs. See [CONTRIBUTING.md](../../CONTRIBUTING.md),
"Add or fix a runtime".

Every issue uses the labels `good first issue` and `runtime`.

---

## SGLang: check the tool-calling and reasoning flags

**What is unknown.** The SGLang profile (`src/oragon/runtimes/profiles/sglang.json`)
leaves `tool_choice` unknown, and its hints do not say which launch flags
tool calls and reasoning need (`--tool-call-parser`, `--reasoning-parser`).
Users meet a silent "no tool call" or a 400 instead of a clear hint.

**What to do.**

1. Start SGLang with a small model that supports tools, once without and
   once with `--tool-call-parser` (and `--reasoning-parser` for a reasoning
   model).
2. Run `oragon doctor --base-url http://localhost:30000/v1 --report report.json --deep` for each.
3. Set `features.tool_choice` from what you saw, and add a hint, like vLLM's,
   naming the flag a missing tool call needs.
4. Add a fixture under `tests/fixtures/runtimes/sglang/<version>/` for the
   case without the parser.
5. In `js/`, run `npm ci && npm run sync-profiles` and commit the files it
   changes, so the JavaScript SDK gets the profile too.

**Done when** the profile states `tool_choice`, the hint names the flag, and
the fixture passes.

---

## Jan: map what its local API server supports

**What is unknown.** Jan's profile (`jan.json`) knows only its port (1337)
and marks every feature unknown, so the SDK checks each at run time and
`oragon doctor` cannot tell users what Jan lacks.

**What to do.**

1. Start Jan's local API server with a small model.
2. Run `oragon doctor --base-url http://localhost:1337/v1 --report report.json --deep`.
3. Fill `features` (`json_schema`, `json_object`, `tool_choice`,
   `max_completion_tokens`, `stream_usage`, `embeddings`) from the report.
4. If Jan has a route that identifies it, add it to `fingerprint` and drop
   `port_only`.
5. Note anything surprising in the Jan row of `docs/any-server.md`.
6. In `js/`, run `npm ci && npm run sync-profiles` and commit the files it
   changes, so the JavaScript SDK gets the profile too.

**Done when** no feature Jan clearly has or lacks is left `null`, and a
fixture under `tests/fixtures/runtimes/jan/<version>/` passes.

---

## Docker Model Runner on Docker Desktop

**What is unknown.** On Docker Desktop, Model Runner is reachable from the
host only after TCP access is turned on, and its profile
(`docker-model-runner.json`) marks most features unknown. Users on Desktop
get "no server found" without knowing why.

**What to do.**

1. On Docker Desktop, turn on host TCP access for Model Runner (port 12434)
   and pull a small model with `docker model pull`.
2. Run `oragon doctor --base-url http://localhost:12434/engines/v1 --report report.json --deep`.
3. Fill `features` from the report.
4. Add a hint telling Desktop users how to turn TCP access on, and a line
   in the Docker Model Runner row of `docs/any-server.md`.
5. In `js/`, run `npm ci && npm run sync-profiles` and commit the files it
   changes, so the JavaScript SDK gets the profile too.

**Done when** the profile states its features, the hint is there, and a
fixture passes.

---

## Mistral.rs: add a profile

**What is unknown.** The SDK has no profile for
[mistral.rs](https://github.com/EricLBuehler/mistral.rs)' OpenAI-compatible
server, so it is treated as a generic server: nothing it lacks is known in
advance.

**What to do.**

1. Start the server with a small model.
2. Run `oragon doctor --base-url http://localhost:<port>/v1 --report report.json --deep`.
3. Add `src/oragon/runtimes/profiles/mistralrs.json`: `id`, `name`, the
   default port if it has one, a `fingerprint` route that only it answers,
   `features`, `reasoning_fields`, and a `get_model` hint.
4. Add a row to the table in `docs/any-server.md`.
5. In `js/`, run `npm ci && npm run sync-profiles` and commit the files it
   changes, so the JavaScript SDK gets the profile too.

**Done when** `oragon doctor` names it "mistral.rs" and a fixture passes.

---

## MLX server (`mlx_lm.server`): add a profile

**What is unknown.** Apple-silicon users run `mlx_lm.server`, which listens
on port 8080 by default, the same port as the llama.cpp server. Without a
profile it shows up as a generic server, or is mistaken for another.

**What to do.**

1. `pip install mlx-lm`, then start `mlx_lm.server` with a small MLX model.
2. Run `oragon doctor --base-url http://localhost:8080/v1 --report report.json --deep`.
3. Add `src/oragon/runtimes/profiles/mlx-lm.json` with a `fingerprint` that
   tells it apart from the llama.cpp server on the same port, and its
   `features`.
4. Add a row to `docs/any-server.md`.
5. In `js/`, run `npm ci && npm run sync-profiles` and commit the files it
   changes, so the JavaScript SDK gets the profile too.

**Done when** the SDK names it correctly with the llama.cpp server off and
on, and a fixture passes.

---

## Hugging Face TGI: add a profile

**What is unknown.** Text Generation Inference serves an OpenAI-compatible
chat route, and reports its limits on its own info route, but the SDK has
no profile for it: it is a generic server, and its context size is not read
before sending.

**What to do.**

1. Start TGI with a small model (its container image is the usual way).
2. Run `oragon doctor --base-url http://localhost:<port>/v1 --report report.json --deep`.
3. Add `src/oragon/runtimes/profiles/tgi.json`: a `fingerprint` on its info
   route, `features`, `reasoning_fields`, and a `get_model` hint.
4. Say in the issue which field of the info route holds the input limit, so
   the context size can be read before sending (that part needs a small
   code change, which we will do).
5. In `js/`, run `npm ci && npm run sync-profiles` and commit the files it
   changes, so the JavaScript SDK gets the profile too.

**Done when** `oragon doctor` names it "TGI" and a fixture passes.
