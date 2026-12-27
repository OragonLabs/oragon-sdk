#!/usr/bin/env python3
"""Oragon and Ollama in the situations a deployment meets, one runtime at a time.

Many users at once is the centre: a shared system prompt at 1 to 32 requests
at once, a mix of short questions and long documents, and floods far past
what either runtime holds, where a client keeps every declined request in
its own queue and sends it again until all are answered. Around that: the
first request after start, the same question asked again, one long document,
JSON that must match a schema, growing conversations, and one request alone.

Each runtime gets its own best documented settings, chosen by measurement
with `--tune`, and every setting used is written into the result. Only one
runtime runs at a time: the other is stopped, and its processes are checked
gone, before the next one starts.

    pip install oragon                    # and install Ollama
    python benchmarks/scenarios.py --gguf ./qwen2.5-0.5b-instruct-q4_k_m.gguf --tune
    python benchmarks/scenarios.py --gguf ./small.gguf --gguf-large ./large.gguf --rounds 2

On an NVIDIA GPU, Oragon serves a Hugging Face model through its GPU engine
(`pip install "oragon[gpu]"`) while Ollama keeps the GGUF file:

    python benchmarks/scenarios.py --gguf ./qwen2.5-0.5b-instruct-q4_k_m.gguf \
        --oragon-gpu-model Qwen/Qwen2.5-0.5B-Instruct

Options the GPU engine does not offer (the answer cache, a draft model) are
reported as not measured.

Oragon is driven through its Python SDK, which is where all of its
documented options live; Ollama through its own HTTP API, with its own
documented options. Up to 16 lanes are free on Oragon; more than 16 needs a paid plan, and this script uses
16, with Ollama matched at OLLAMA_NUM_PARALLEL=16. Run it on a quiet machine.
"""

import argparse
import collections
import concurrent.futures
import itertools
import json
import math
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import concurrency  # noqa: E402  (the machine record)
import vs_llama_cpp  # noqa: E402  (versions, stopping a server)
import vs_ollama  # noqa: E402  (memory)

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results" / "scenarios.local.json"
FREE_LANES = 16   # up to 16 lanes free; more than 16 needs a paid plan

# ---------------------------------------------------------------- prompts

TOPICS = ["billing", "data bundles", "roaming", "SIM swaps", "refunds", "outages", "device repairs",
          "porting a number", "family plans", "international calls", "account security", "contracts"]
RULES = [
    "When a customer asks about {t}, first confirm the account holder's name and the last four digits "
    "of the number on the account.",
    "Explain {t} in plain words, without internal codes, and keep each answer under one hundred words.",
    "If a request about {t} needs a supervisor, say so politely and give the expected wait in minutes.",
    "Never promise a credit for {t} above twenty dollars; larger credits go to the billing desk.",
    "For {t}, link to the help centre article only after answering the question directly.",
    "If the customer is upset about {t}, acknowledge it once, then move to what can be done today.",
    "Record every {t} case with a short summary, the outcome, and whether a follow-up is needed.",
    "Do not ask for passwords or full card numbers when handling {t}, under any circumstances.",
]
ISSUES = ["my bill is higher than last month", "my data ran out early", "roaming did not work abroad",
          "my new SIM is not active", "I was charged twice", "there is no signal at home",
          "my phone screen cracked", "I want to keep my number with a new provider",
          "I want to add my daughter to my plan", "calls to Ghana are very expensive",
          "someone tried to log in to my account", "I want to end my contract early",
          "my refund has not arrived", "the app shows the wrong balance", "my voicemail stopped working",
          "I cannot top up with my card"]
REGIONS = ["north", "south", "east", "west", "central", "coastal", "upland", "river"]


def system_prompt() -> str:
    """A long standing instruction, as an agent or a support bot has (about 1,500 tokens)."""
    lines = ["You are the support assistant for Northwind Mobile. Follow every rule below."]
    for n, (topic, rule) in enumerate(itertools.product(TOPICS, RULES[:5]), 1):
        lines.append(f"Rule {n}. " + rule.format(t=topic))
    return "\n".join(lines)


SYSTEM = system_prompt()


def question(n: int) -> str:
    return f"Customer {n}: {ISSUES[n % len(ISSUES)]}. What should I do?"


def document(n: int, sentences: int) -> str:
    """A report with facts of its own, so no two documents share text after the first line."""
    parts = [f"Operations report {n}."]
    for s in range(sentences):
        region = REGIONS[(n + s) % len(REGIONS)]
        parts.append(f"In week {s + 1}, the {region} depot of company {n} shipped {(n * 37 + s * 101) % 9000 + 100} "
                     f"units, recorded {(n + s * 7) % 13} incidents and hired {(n * 3 + s) % 9} people.")
    return " ".join(parts)


def doc_question(n: int, sentences: int) -> str:
    return (f"{document(n, sentences)}\n\nHow many units did the {REGIONS[n % len(REGIONS)]} depot ship in "
            f"week 1? Answer in one sentence.")


MEDIUM, LONG = 15, 94   # sentences per document: about 500 and about 3,000 tokens


def messages(kind: str, n: int) -> list:
    if kind == "shared":
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question(n)}]
    if kind == "short":
        return [{"role": "user", "content": question(n)}]
    if kind == "medium":
        return [{"role": "user", "content": doc_question(n, MEDIUM)}]
    if kind == "long":
        return [{"role": "user", "content": doc_question(n, LONG)}]
    raise ValueError(kind)


def mixed_kind(n: int) -> str:
    """The traffic mix: 55% shared system prompt, 25% short, 15% about 500 tokens, 5% about 3,000."""
    slot = n % 20
    return "long" if slot == 0 else "medium" if slot <= 3 else "short" if slot <= 8 else "shared"


ITEMS = ["rice", "beans", "tea", "soap", "paper", "batteries", "rope", "lamps"]
ORDER_SCHEMA = {
    "type": "object",
    "required": ["order_id", "customer", "items", "total", "paid"],
    "properties": {
        "order_id": {"type": "integer"},
        "customer": {"type": "string"},
        "items": {"type": "array", "items": {
            "type": "object", "required": ["name", "quantity"],
            "properties": {"name": {"type": "string"}, "quantity": {"type": "integer"}}}},
        "total": {"type": "number"},
        "paid": {"type": "boolean"},
    },
}


def order_text(n: int) -> list:
    first, second = ITEMS[n % len(ITEMS)], ITEMS[(n * 3 + 1) % len(ITEMS)]
    text = (f"Order {1000 + n}: {['Ada', 'Bola', 'Chen', 'Dana', 'Eli', 'Femi'][n % 6]} bought {n % 5 + 1} "
            f"bags of {first} and {n % 3 + 2} packs of {second} for a total of {40 + n * 7}.50 dollars. "
            f"Payment {'received' if n % 2 else 'still pending'}.")
    return [{"role": "user", "content": f"Extract the order as JSON.\n\n{text}"}]


def conforms(value, schema: dict) -> bool:
    """The parts of JSON Schema ORDER_SCHEMA uses: type, required, properties, items."""
    kind = schema.get("type")
    checks = {"object": dict, "array": list, "string": str, "boolean": bool}
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind in checks and not isinstance(value, checks[kind]):
        return False
    if kind == "object":
        if any(key not in value for key in schema.get("required", [])):
            return False
        return all(conforms(value[key], sub) for key, sub in schema.get("properties", {}).items() if key in value)
    if kind == "array":
        return all(conforms(item, schema.get("items", {})) for item in value)
    return True


# ---------------------------------------------------------------- runtimes

def result(started: float, first, tokens, status="ok", retry_after=None) -> dict:
    return {"status": status, "ttft": first, "seconds": time.perf_counter() - started,
            "tokens": tokens or 0, "retry_after": retry_after, "finished_at": time.perf_counter()}


class OragonRuntime:
    """Oragon's on-device engine through its Python SDK, with documented options only."""

    name = "oragon"

    def __init__(self, model: str, options: dict, timeout: float):
        self.model, self.options, self.timeout = model, dict(options), timeout
        self.client = None
        self.served = collections.Counter()

    def describe(self) -> dict:
        shown = {"warm_prompt": "the shared system prompt"}
        if "draft_model" in self.options:   # a file name, not where it sits on this machine
            shown["draft_model"] = pathlib.Path(str(self.options["draft_model"])).name
        return {"interface": "Python SDK, Oragon(engine=Engine.EMBEDDED, ...)", "model": pathlib.Path(self.model).name,
                **{key: shown.get(key, value) for key, value in self.options.items()}}

    def start(self) -> None:
        from oragon import Engine, Oragon

        self.client = Oragon(engine=Engine.EMBEDDED, model=self.model, timeout=self.timeout, **self.options)

    def ready(self) -> None:
        """The engine is up and its model loaded (and any warm prompt read).

        On an NVIDIA GPU the engine answers pings while its model is still loading, so one
        one-token request waits for the load to finish. Its prompt shares nothing with the
        timed prompts, so it warms no cache they use."""
        self.client.ping(timeout=600)
        self.client.chat.generate(messages=[{"role": "user", "content": "Say ok."}],
                                  settings=self._settings(1))

    def lanes(self):
        try:
            return (self.client.stats().get("slots_total"))
        except Exception:  # noqa: BLE001 - only for the report
            return None

    def _settings(self, max_tokens: int):
        from oragon import Settings

        return Settings(max_tokens=max_tokens, temperature=0)

    def stream(self, msgs: list, max_tokens: int, session=None) -> dict:
        from oragon import EngineBusyError

        started, first, final = time.perf_counter(), None, None
        extra = {"session": session} if session else {}
        try:
            for item in self.client.chat.generate(messages=msgs, stream=True,
                                                  settings=self._settings(max_tokens), **extra):
                if isinstance(item, str):
                    if item and first is None:
                        first = time.perf_counter() - started
                else:
                    final = item
        except EngineBusyError as busy:
            return result(started, None, 0, "declined", getattr(busy, "retry_after", None))
        except Exception as error:  # noqa: BLE001 - every other outcome is counted, by name
            return result(started, None, 0, type(error).__name__)
        usage = getattr(final, "usage", None)
        usage = usage if isinstance(usage, dict) else (usage.dict() if hasattr(usage, "dict") else {})
        if usage.get("served_from"):
            self.served[str(usage["served_from"])] += 1
        return result(started, first, usage.get("completion_tokens"), "ok" if first is not None else "no tokens")

    def structured(self, msgs: list, max_tokens: int) -> dict:
        from oragon import EngineBusyError, ExtractionError

        started = time.perf_counter()
        try:
            value = self.client.chat.generate(messages=msgs, response_schema=ORDER_SCHEMA,
                                              settings=self._settings(max_tokens))
        except ExtractionError:
            return {**result(started, None, 0, "ok"), "valid": False}
        except EngineBusyError:
            return {**result(started, None, 0, "declined"), "valid": False}
        except Exception as error:  # noqa: BLE001
            return {**result(started, None, 0, type(error).__name__), "valid": False}
        return {**result(started, None, 0, "ok"), "valid": conforms(value, ORDER_SCHEMA)}

    def stop(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None


class OllamaRuntime:
    """`ollama serve` on its own port, through Ollama's own HTTP API and documented options."""

    name = "ollama"

    def __init__(self, binary: str, port: int, env: dict, model: str, options: dict, timeout: float):
        self.binary, self.port, self.env, self.model = binary, port, dict(env), model
        self.options, self.timeout = dict(options), timeout
        self.url = f"http://127.0.0.1:{port}"
        self.process = None

    def describe(self) -> dict:
        environment = {key: value for key, value in self.env.items() if key != "OLLAMA_MODELS"}
        return {"interface": "HTTP API, /api/chat", "environment": environment, "request_options": self.options,
                "keep_alive": -1}

    def start(self) -> None:
        self.process = subprocess.Popen([self.binary, "serve"], env={**os.environ, **self.env},
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=(os.name == "posix"))
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"ollama serve exited with code {self.process.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/api/version", timeout=2):
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(0.05)
        raise RuntimeError("ollama serve did not answer within 120 s")

    def ready(self) -> None:
        """Load the model and keep it loaded (a request with no prompt, keep_alive -1)."""
        self._post("/api/generate", {"model": self.model, "keep_alive": -1}, 600).read()

    def lanes(self):
        return int(self.env["OLLAMA_NUM_PARALLEL"]) if "OLLAMA_NUM_PARALLEL" in self.env else None

    def _post(self, path: str, body: dict, timeout: float):
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=timeout)

    def _body(self, msgs: list, max_tokens: int, stream: bool) -> dict:
        return {"model": self.model, "messages": msgs, "stream": stream, "keep_alive": -1,
                "options": {**self.options, "num_predict": max_tokens, "temperature": 0}}

    def _failure(self, started: float, error: Exception) -> dict:
        if isinstance(error, urllib.error.HTTPError):
            retry = error.headers.get("Retry-After") if error.headers else None
            try:
                retry = float(retry) if retry else None
            except ValueError:
                retry = None
            status = "declined" if error.code in (429, 503) else f"HTTP {error.code}"
            return result(started, None, 0, status, retry)
        reason = getattr(error, "reason", error)
        if isinstance(reason, (TimeoutError,)) or "timed out" in str(reason):
            return result(started, None, 0, "timed out")
        # Turned away before any reply (connection refused or reset): resent like a decline.
        return result(started, None, 0, "connection refused")

    def stream(self, msgs: list, max_tokens: int, session=None) -> dict:
        started, first, tokens = time.perf_counter(), None, None
        try:
            with self._post("/api/chat", self._body(msgs, max_tokens, True), self.timeout) as response:
                for raw in response:
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    if (event.get("message") or {}).get("content") and first is None:
                        first = time.perf_counter() - started
                    if event.get("done"):
                        tokens = event.get("eval_count")
                        break
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            return self._failure(started, error)
        return result(started, first, tokens, "ok" if first is not None else "no tokens")

    def structured(self, msgs: list, max_tokens: int) -> dict:
        started = time.perf_counter()
        body = {**self._body(msgs, max_tokens, False), "format": ORDER_SCHEMA}
        try:
            with self._post("/api/chat", body, self.timeout) as response:
                reply = json.load(response)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as error:
            return {**self._failure(started, error), "valid": False}
        try:
            value = json.loads((reply.get("message") or {}).get("content") or "")
        except ValueError:
            return {**result(started, None, reply.get("eval_count"), "ok"), "valid": False}
        return {**result(started, None, reply.get("eval_count"), "ok"), "valid": conforms(value, ORDER_SCHEMA)}

    def stop(self) -> None:
        if self.process is not None:
            vs_llama_cpp.stop(self.process)
            self.process = None


# ---------------------------------------------------------------- one at a time

def our_servers() -> dict:
    """{pid: command} of every process this script started (the server under test), minus `ps`."""
    try:
        listing = subprocess.check_output(["ps", "-A", "-o", "pid=,ppid=,comm="], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    children, names = collections.defaultdict(list), {}
    for row in listing.splitlines():
        fields = row.split(None, 2)
        if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
            children[int(fields[1])].append(int(fields[0]))
            names[int(fields[0])] = fields[2]
    found, todo = {}, list(children.get(os.getpid(), []))
    while todo:
        pid = todo.pop()
        if not names.get(pid, "").endswith("ps"):
            found[pid] = names.get(pid, "")
        todo += children.get(pid, [])
    return found


def gpu_memory_used():
    """MiB in use on the NVIDIA card this run uses (the first in CUDA_VISIBLE_DEVICES), or None."""
    if not shutil.which("nvidia-smi"):
        return None
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                       "-i", card], text=True, timeout=10)
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


GPU_IDLE_MIB = gpu_memory_used()   # before any server starts


def all_stopped(wait: float = 120) -> dict:
    """Wait until no server process this script started is left, and the GPU memory it held is
    given back, so the next runtime has the machine."""
    started = time.monotonic()
    while our_servers() and time.monotonic() - started < wait:
        time.sleep(0.5)
    left = our_servers()
    if left:
        raise RuntimeError(f"processes still running after the server stopped: {left}")
    if GPU_IDLE_MIB is not None:
        while (gpu_memory_used() or 0) > GPU_IDLE_MIB + 512 and time.monotonic() - started < wait:
            time.sleep(0.5)
        used = gpu_memory_used() or 0
        if used > GPU_IDLE_MIB + 512:
            raise RuntimeError(f"GPU memory still in use after the server stopped: {used} MiB "
                               f"(it was {GPU_IDLE_MIB} MiB before the run)")
    return {"seconds_to_stop": round(time.monotonic() - started, 1), "processes_left": 0}


class Memory(vs_ollama.MemoryWatch):
    """Peak memory of the server under test (not this script), and a series over time."""

    def __init__(self, every: float = 0.5):
        super().__init__(os.getpid(), every, include_root=False)
        self.series, self.began = [], time.perf_counter()

    def _run(self) -> None:
        while not self._stop.is_set():
            now = self.now_mb()
            self.peak_mb = max(self.peak_mb, now)
            self.series.append((round(time.perf_counter() - self.began, 1), round(now)))
            self._stop.wait(self.every)


# ---------------------------------------------------------------- measuring

def pct(values: list, p: float):
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def ms(value):
    return None if value is None else round(value * 1000)


def summary(results: list, wall: float) -> dict:
    done = [r for r in results if r["status"] == "ok"]
    ttfts = [r["ttft"] for r in done if r["ttft"] is not None]
    latencies = [r["seconds"] for r in done]
    return {
        "requests": len(results), "answered": len(done),
        "not_answered": dict(collections.Counter(r["status"] for r in results if r["status"] != "ok")),
        "wall_seconds": round(wall, 2),
        "total_tokens_per_second": round(sum(r["tokens"] for r in done) / wall, 1) if wall else None,
        "ttft_ms": {"p50": ms(pct(ttfts, 50)), "p95": ms(pct(ttfts, 95)), "p99": ms(pct(ttfts, 99))},
        "latency_s": {key: round(pct(latencies, p), 2) if latencies else None
                      for key, p in (("p50", 50), ("p95", 95), ("p99", 99))},
    }


def burst(runtime, jobs: list, level: int) -> tuple:
    """`jobs` (callables), `level` in flight at once, the first `level` released together."""
    barrier = threading.Barrier(min(level, len(jobs)))

    def run(index_job):
        index, job = index_job
        if index < level:
            barrier.wait()
        return job()

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
        results = list(pool.map(run, enumerate(jobs)))
    return results, time.perf_counter() - started


class Counter:
    """Fresh request numbers, so no two requests in one server's life ask the same thing."""

    def __init__(self, start: int):
        self._next, self._lock = start, threading.Lock()

    def take(self, n: int = 1) -> list:
        with self._lock:
            first, self._next = self._next, self._next + n
        return list(range(first, first + n))


# ---------------------------------------------------------------- scenarios

#: Times each runtime is started for the start-up figure: one start is one
#: moment of the machine, so the median of several is the figure.
STARTS = 5


def first_request(runtime, numbers: Counter, starts: int = STARTS) -> dict:
    """Process start to the first token, as the median of `starts` starts (each one kept),
    then the first request carrying the long system prompt."""
    times, statuses = [], []
    for start in range(starts):
        if start:
            runtime.stop()
            all_stopped()
        began = time.perf_counter()
        runtime.start()
        cold = runtime.stream(messages("short", numbers.take()[0]), 16)
        times.append(ms(cold["finished_at"] - cold["seconds"] + (cold["ttft"] or 0) - began))
        statuses.append(cold["status"])
    out = {"start_to_first_token_ms": pct(times, 50), "start_to_first_token_ms_each": times,
           "status": "ok" if all(status == "ok" for status in statuses) else statuses}
    first = runtime.stream(messages("shared", numbers.take()[0]), 32)
    second = runtime.stream(messages("shared", numbers.take()[0]), 32)
    out.update({"first_with_system_prompt_ttft_ms": ms(first["ttft"]),
                "second_with_system_prompt_ttft_ms": ms(second["ttft"])})
    return out


def warm_first_request(runtime, numbers: Counter) -> dict:
    """With the system prompt read at startup: the first request that carries it."""
    runtime.start()
    runtime.ready()
    first = runtime.stream(messages("shared", numbers.take()[0]), 32)
    return {"first_with_system_prompt_ttft_ms": ms(first["ttft"]), "status": first["status"]}


def levels_of(runtime, numbers: Counter, kind_of, levels: list, waves: int, max_tokens: int) -> list:
    rows = []
    for level in levels:
        jobs = [(lambda n=n: runtime.stream(messages(kind_of(n), n), max_tokens))
                for n in numbers.take(level * waves)]
        with Memory() as memory:
            results, wall = burst(runtime, jobs, level)
        rows.append({"at_once": level, **summary(results, wall), "peak_memory_mb": round(memory.peak_mb)})
        row = rows[-1]
        print(f"    {level:>3} at once: {row['total_tokens_per_second']} tok/s, first token p50 "
              f"{row['ttft_ms']['p50']} ms p95 {row['ttft_ms']['p95']} ms, answered {row['answered']}/"
              f"{row['requests']}", file=sys.stderr)
    return rows


def repeated(runtime, numbers: Counter, repeats: int) -> dict:
    """The same request again and again, one at a time: the time to the whole answer."""
    msgs = [{"role": "system", "content": "You are a helpful assistant. Answer in two sentences."},
            {"role": "user", "content": f"Request {numbers.take()[0]}: what is a lighthouse for?"}]
    served = sum(getattr(runtime, "served", {}).values())
    first = runtime.stream(msgs, 128)
    # An answer cache turns on once the engine knows its model file, which on a
    # fresh machine means reading the file once: until then a repeat is
    # generated. Ask, untimed, until it serves one (up to a minute), so the
    # timed repeats measure the cache rather than its start, and say how long.
    warm_up = None
    if hasattr(runtime, "served") and (getattr(runtime, "options", None) or {}).get("answer_cache"):
        started = time.monotonic()
        while time.monotonic() - started < 60:
            before = sum(runtime.served.values())
            runtime.stream(msgs, 128)
            if sum(runtime.served.values()) > before:
                warm_up = round(time.monotonic() - started, 1)
                break
            time.sleep(0.5)
        served = sum(runtime.served.values())
    again = [runtime.stream(msgs, 128) for _ in range(repeats)]
    times = [r["seconds"] for r in again if r["status"] == "ok"]
    return {"first_answer_ms": ms(first["seconds"]), "repeat_answer_ms_p50": round(pct(times, 50) * 1000, 1),
            "repeat_answer_ms_max": round(max(times) * 1000, 1) if times else None, "repeats": repeats,
            "answered": len(times), "served_from_answer_cache": sum(getattr(runtime, "served", {}).values()) - served,
            "cache_ready_after_s": warm_up}


def long_document(runtime, numbers: Counter, count: int) -> dict:
    """A different ~3,000-token document each time, one at a time: the time to the first token."""
    runs = [runtime.stream(messages("long", n), 32) for n in numbers.take(count)]
    ttfts = [r["ttft"] for r in runs if r["ttft"] is not None]
    return {"documents": count, "ttft_ms_p50": ms(pct(ttfts, 50)), "ttft_ms_max": ms(max(ttfts)) if ttfts else None}


def json_schema(runtime, numbers: Counter, levels: list, per_level: int) -> list:
    rows = []
    for level in levels:
        jobs = [(lambda n=n: runtime.structured(order_text(n), 200)) for n in numbers.take(per_level)]
        results, wall = burst(runtime, jobs, level)
        times = [r["seconds"] for r in results if r["status"] == "ok"]
        rows.append({"at_once": level, "requests": per_level,
                     "valid": sum(1 for r in results if r.get("valid")),
                     "answers_per_second": round(len(times) / wall, 2),
                     "seconds_per_answer_p50": round(pct(times, 50), 2) if times else None})
    return rows


def conversations(runtime, numbers: Counter, users: int, turns: int, session_option: bool) -> dict:
    """`users` conversations at once, each growing for `turns` turns: first-token time per turn."""
    per_turn = collections.defaultdict(list)

    def talk(user: int) -> None:
        history = [{"role": "system", "content": SYSTEM}]
        session = f"bench-{uuid.uuid4().hex}" if session_option else None
        for turn in range(turns):
            history.append({"role": "user", "content": question(numbers.take()[0])})
            reply = runtime.stream(history, 64, session=session)
            per_turn[turn].append(reply["ttft"])
            history.append({"role": "assistant", "content": f"(answer {turn + 1} for user {user})"})

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
        list(pool.map(talk, range(users)))
    later = [t for turn in range(1, turns) for t in per_turn[turn] if t is not None]
    return {"users": users, "turns": turns, "first_turn_ttft_ms_p50": ms(pct([t for t in per_turn[0] if t], 50)),
            "later_turns_ttft_ms_p50": ms(pct(later, 50)), "later_turns_ttft_ms_p95": ms(pct(later, 95)),
            "wall_seconds": round(time.perf_counter() - started, 2)}


def alone(runtime, numbers: Counter, count: int, max_tokens: int) -> dict:
    """One request at a time: first token, and generation speed once it starts."""
    runs = [runtime.stream([{"role": "user", "content": f"Request {n}: write a short story about a "
                             f"{REGIONS[n % len(REGIONS)]} lighthouse keeper, about 200 words."}], max_tokens)
            for n in numbers.take(count)]
    speeds = [(r["tokens"] - 1) / (r["seconds"] - r["ttft"]) for r in runs
              if r["status"] == "ok" and r["tokens"] > 1 and r["seconds"] > r["ttft"]]
    return {"requests": count, "ttft_ms_p50": ms(pct([r["ttft"] for r in runs if r["ttft"]], 50)),
            "tokens_per_second_p50": round(pct(speeds, 50), 1) if speeds else None}


# ------------------------------------------------- production overload, with a client-side queue

class ClientQueue:
    """What a production client does with a declined request: keep it, and send it again later.

    A declined request waits its own short pause (the server's Retry-After when it gave one,
    otherwise a quarter to three quarters of a second, at random so they do not return in
    lockstep), then takes a place in a window: at most `window` resent requests in flight at
    once. The window grows by one with each resent request that is answered and halves,
    at most once a second, when one is declined again. The same logic for both runtimes.
    """

    def __init__(self, window: int = 16, floor: int = 4, ceiling: int = 256):
        self.window, self.floor, self.ceiling = window, floor, ceiling
        self.in_flight, self.last_cut = 0, 0.0
        self.waiting = collections.deque()
        self.lock = threading.Lock()

    def acquire(self, retry_after) -> None:
        time.sleep(float(retry_after) if retry_after else random.uniform(0.25, 0.75))
        with self.lock:
            if self.in_flight < self.window and not self.waiting:
                self.in_flight += 1
                return
            turn = threading.Event()
            self.waiting.append(turn)
        turn.wait()   # woken by release(), which has already counted it in flight

    def release(self, declined: bool) -> None:
        with self.lock:
            self.in_flight -= 1
            now = time.monotonic()
            if declined and now - self.last_cut >= 1.0:
                self.window, self.last_cut = max(self.floor, self.window // 2), now
            elif not declined:
                self.window = min(self.ceiling, self.window + 1)
            while self.waiting and self.in_flight < self.window:
                self.in_flight += 1
                self.waiting.popleft().set()


RESEND = ("declined", "connection refused")


def overload(runtime, numbers: Counter, arrivals: list, max_tokens: int, give_up: float) -> dict:
    """Requests arrive at the times in `arrivals` (seconds from the start; all 0 is a flood).

    Each is streamed; a declined one goes to the client queue and is sent again until it is
    answered, or until `give_up` seconds have passed since it first arrived (counted as never
    answered). Reports the time for all to finish, how each was answered, latency including
    retries, throughput and memory over time, and whether the server process changed.
    """
    queue = ClientQueue()
    began = time.perf_counter()
    records = []
    lock = threading.Lock()
    pids_before = set(our_servers())

    def one(n: int, at: float) -> None:
        delay = began + at - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        sent, tries, outcomes = time.perf_counter(), 1, collections.Counter()
        reply = runtime.stream(messages(mixed_kind(n), n), max_tokens)
        outcomes[reply["status"]] += 1
        while reply["status"] in RESEND and time.perf_counter() - sent < give_up:
            queue.acquire(reply["retry_after"])
            tries += 1
            reply = runtime.stream(messages(mixed_kind(n), n), max_tokens)
            outcomes[reply["status"]] += 1
            queue.release(declined=reply["status"] in RESEND)
        with lock:
            records.append({"status": reply["status"], "tries": tries, "declines": outcomes["declined"],
                            "refused": outcomes["connection refused"], "tokens": reply["tokens"],
                            "latency": time.perf_counter() - sent, "done_at": time.perf_counter() - began})

    with Memory(every=1.0) as memory:
        threads = [threading.Thread(target=one, args=(n, at), daemon=True)
                   for n, at in zip(numbers.take(len(arrivals)), arrivals)]
        for thread in threads:
            thread.start()
        for thread in threads:
            while thread.is_alive():
                thread.join(0.5)   # in steps, so Ctrl-C still stops the run
    makespan = time.perf_counter() - began
    answered = [r for r in records if r["status"] == "ok"]
    latencies = [r["latency"] for r in answered]
    bucket = 10
    series = collections.Counter()
    for r in answered:
        series[int(r["done_at"] // bucket) * bucket] += r["tokens"]
    mem = memory.series
    thirds = [mem[i * len(mem) // 3:(i + 1) * len(mem) // 3] for i in range(3)] if len(mem) >= 3 else []
    return {
        "requests": len(arrivals), "arrival_seconds": round(max(arrivals), 1) if arrivals else 0,
        "makespan_seconds": round(makespan, 1),
        "answered_first_try": sum(1 for r in answered if r["tries"] == 1),
        "answered_after_resending": sum(1 for r in answered if r["tries"] > 1),
        "never_answered": len(records) - len(answered),
        "never_answered_by_reason": dict(collections.Counter(r["status"] for r in records if r["status"] != "ok")),
        "declines_total": sum(r["declines"] for r in records),
        "connection_refusals_total": sum(r["refused"] for r in records),
        "timed_out": sum(1 for r in records if r["status"] == "timed out"),
        "most_tries": max((r["tries"] for r in records), default=0),
        "latency_s": {key: round(pct(latencies, p), 1) if latencies else None
                      for key, p in (("p50", 50), ("p95", 95), ("p99", 99))},
        "tokens_per_second_by_10s": [round(series[t] / bucket, 1) for t in range(0, int(makespan) + 1, bucket)],
        "peak_memory_mb": round(memory.peak_mb),
        "memory_mb_by_third": [round(statistics.mean(v for _, v in part)) for part in thirds if part],
        "server_processes_changed": set(our_servers()) != pids_before,
    }


def capacity(runtime, numbers: Counter, level: int, max_tokens: int) -> float:
    """Requests per second this runtime sustains on the overload mix, measured at `level` at once.

    A request turned away as busy is sent again after its pause, as a production client does, so a
    runtime that declines rather than queues is not counted as answering less."""

    def until_answered(n: int, give_up: float = 120.0) -> dict:
        started = time.monotonic()
        while True:
            reply = runtime.stream(messages(mixed_kind(n), n), max_tokens)
            if reply["status"] not in RESEND or time.monotonic() - started > give_up:
                return reply
            time.sleep(reply.get("retry_after") or 0.25)

    jobs = [(lambda n=n: until_answered(n)) for n in numbers.take(level * 2)]
    results, wall = burst(runtime, jobs, level)
    return sum(1 for r in results if r["status"] == "ok") / wall


# ---------------------------------------------------------------- the plan

def run_config(make, label: str, steps, report_rows: list, round_no: int) -> None:
    """Start one runtime, run `steps(runtime, numbers)`, stop it, and check it is gone."""
    runtime = make()
    numbers = Counter(round_no * 1_000_000 + len(report_rows) * 10_000)
    print(f"  {label}", file=sys.stderr)
    entry = {"round": round_no, "runtime": runtime.name, "config": label, "settings": runtime.describe()}
    try:
        entry.update(steps(runtime, numbers))
        entry["lanes_or_parallel"] = runtime.lanes()
    finally:
        runtime.stop()
        entry["stopped"] = all_stopped()
    report_rows.append(entry)


def main() -> int:
    parser = argparse.ArgumentParser(description="Oragon and Ollama, scenario by scenario, one at a time.")
    parser.add_argument("--gguf", required=True, help="the model file both runtimes load")
    parser.add_argument("--gguf-large", help="a larger model file for the one-request test (and a draft test)")
    parser.add_argument("--oragon-gpu-model",
                        help='on an NVIDIA GPU: the Hugging Face model Oragon serves with gpu_server="auto" '
                             "(Ollama keeps --gguf)")
    parser.add_argument("--rounds", type=int, default=2, help="times every scenario runs (default 2)")
    parser.add_argument("--tune", action="store_true", help="first find each runtime's best settings by measuring")
    parser.add_argument("--settings-from", help="use the settings an earlier --tune result chose, instead of tuning")
    parser.add_argument("--part", choices=["all", "overload", "startup"], default="all",
                        help="every scenario (default), only the overload tests, or only start-up")
    parser.add_argument("--context", type=int, default=8192, help="tokens per request on both (default 8192)")
    parser.add_argument("--levels", default="1,2,4,8,16,32", help="requests at once (default 1,2,4,8,16,32)")
    parser.add_argument("--waves", type=int, default=3, help="requests per level = level x waves (default 3)")
    parser.add_argument("--flood", default="500,2000", help="requests sent at the same instant (default 500,2000)")
    parser.add_argument("--rates", default="1.5,3", help="open arrival rates, times what each sustains (default 1.5,3)")
    parser.add_argument("--rate-seconds", type=float, default=60, help="how long requests keep arriving (default 60)")
    parser.add_argument("--ollama-parallel", default="4,8,16,32", help="OLLAMA_NUM_PARALLEL values --tune tries")
    parser.add_argument("--ollama-port", type=int, default=11435)
    parser.add_argument("--ollama", default="ollama", help="the ollama command")
    parser.add_argument("--ollama-models", help="OLLAMA_MODELS for the Ollama started here (default: Ollama's own)")
    parser.add_argument("--only", choices=["oragon", "ollama"])
    parser.add_argument("--cpu", action="store_true",
                        help="both on the CPU only: Oragon with cpu=True, Ollama with num_gpu 0")
    parser.add_argument("--oragon-lanes", type=int, default=FREE_LANES,
                        help=f"Oragon's lanes, also after --settings-from (default {FREE_LANES}, all free)")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per request")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    gguf = pathlib.Path(args.gguf).expanduser().resolve()
    gpu_model = args.oragon_gpu_model
    if gpu_model and args.cpu:
        print("--oragon-gpu-model runs on the GPU; leave out --cpu", file=sys.stderr)
        return 2
    large = pathlib.Path(args.gguf_large).expanduser().resolve() if args.gguf_large else None
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    floods = [int(x) for x in args.flood.split(",") if x.strip()]
    rates = [float(x) for x in args.rates.split(",") if x.strip()]
    if not shutil.which(args.ollama) and args.only != "oragon":
        print(f"`{args.ollama}` is not installed", file=sys.stderr)
        return 2
    if vs_ollama.in_use(args.ollama_port):
        print(f"something already answers on port {args.ollama_port}", file=sys.stderr)
        return 2
    if our_servers():
        print("this script already has child processes; start it from a clean shell", file=sys.stderr)
        return 2

    ollama_names = {gguf: "scenarios-bench"}
    if large:
        ollama_names[large] = "scenarios-bench-large"
    base_env = {"OLLAMA_HOST": f"127.0.0.1:{args.ollama_port}", "OLLAMA_KEEP_ALIVE": "-1",
                "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_NOPRUNE": "1"}
    if args.ollama_models:
        base_env["OLLAMA_MODELS"] = str(pathlib.Path(args.ollama_models).expanduser().resolve())

    def ollama_create() -> None:
        """Build Ollama models from the files, through an Ollama started only for that."""
        runtime = OllamaRuntime(args.ollama, args.ollama_port, base_env, "", {}, args.timeout)
        runtime.start()
        try:
            env = {**os.environ, **base_env}
            for path, name in ollama_names.items():
                with tempfile.TemporaryDirectory() as folder:
                    modelfile = pathlib.Path(folder) / "Modelfile"
                    modelfile.write_text(f"FROM {path}\n")
                    subprocess.run([args.ollama, "create", name, "-f", str(modelfile)], env=env, check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            runtime.stop()
            all_stopped()

    def ollama_remove() -> None:
        runtime = OllamaRuntime(args.ollama, args.ollama_port, base_env, "", {}, args.timeout)
        runtime.start()
        try:
            for name in ollama_names.values():
                subprocess.run([args.ollama, "rm", name], env={**os.environ, **base_env},
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            runtime.stop()
            all_stopped()

    oragon_best = {"lanes": FREE_LANES, "context_size": args.context}
    if gpu_model:
        oragon_best["gpu_server"] = "auto"
    # On the GPU engine there is no answer cache and no draft model: those runs are
    # reported as not measured, never filled in from another engine.
    not_measured = ({"answer_cache": "not available on the GPU engine",
                     "draft_model": "not available on the GPU engine"} if gpu_model else {})
    ollama_best = {"env": {"OLLAMA_NUM_PARALLEL": str(FREE_LANES), "OLLAMA_KV_CACHE_TYPE": "f16"},
                   "options": {"num_ctx": args.context}}

    def oragon(model=None, **extra):
        return lambda: OragonRuntime(str(model or gpu_model or gguf), {**oragon_best, **extra}, args.timeout)

    def ollama(model=gguf, env=None, options=None):
        return lambda: OllamaRuntime(args.ollama, args.ollama_port,
                                     {**base_env, **ollama_best["env"], **(env or {})}, ollama_names[model],
                                     {**ollama_best["options"], **(options or {})}, args.timeout)

    report = {"machine": concurrency.machine(),
              "versions": {"oragon": vs_llama_cpp.oragon_version(),
                           "ollama": vs_llama_cpp.version_of([args.ollama, "--version"]).split()[-1]},
              # An engine other than the SDK's own, named without its path.
              "oragon_engine": "ORAGON_SERVE_BIN" if os.environ.get("ORAGON_SERVE_BIN") else "the SDK's",
              "model": gguf.name, "model_large": large.name if large else None, "same_file": not gpu_model,
              "oragon_model": gpu_model or gguf.name, "not_measured": not_measured,
              "model_files": [concurrency.model_file(path) for path in (gguf, large) if path],
              "context": args.context, "levels": levels, "waves": args.waves,
              "free_lanes": FREE_LANES, "tuning": [], "runs": []}
    names = [args.only] if args.only else ["oragon", "ollama"]
    shared = lambda n: "shared"  # noqa: E731
    if args.settings_from:
        earlier = json.loads(pathlib.Path(args.settings_from).read_text())
        chosen = earlier["chosen"]
        oragon_best.update(chosen["oragon"])
        ollama_best["env"].update(chosen["ollama"]["env"])
        ollama_best["options"].update(chosen["ollama"]["options"])
        report.update({"tuning": earlier.get("tuning", []), "chosen": chosen,
                       "settings_from": pathlib.Path(args.settings_from).name})
    oragon_best["lanes"] = args.oragon_lanes
    if args.cpu:
        oragon_best["cpu"] = True
        ollama_best["options"]["num_gpu"] = 0
    report["hardware"] = "CPU only" if args.cpu else "GPU"
    report["part"] = args.part
    everything = args.part == "all"

    if "ollama" in names:
        ollama_create()
    try:
        if args.tune:
            print("tuning", file=sys.stderr)
            tune_levels = [16, 32]

            def tune_steps(runtime, numbers):
                runtime.start()
                runtime.ready()
                runtime.stream(messages("shared", numbers.take()[0]), 8)
                return {"shared_prompt": levels_of(runtime, numbers, shared, tune_levels, 2, 128)}

            def score(entry):
                return entry["shared_prompt"][-1]["total_tokens_per_second"] or 0

            if "oragon" in names and gpu_model:
                # The model server sizes and types its own cache, so there is nothing to tune.
                report["tuning_oragon"] = "not tuned: the GPU engine sizes its own cache"
            elif "oragon" in names:
                tried = []
                for precision, pool in itertools.product(["full", "half"], [None, "auto"]):
                    extra = {"cache_precision": precision, **({"shared_cache": pool} if pool else {})}
                    run_config(oragon(**extra), f"tune oragon {extra}", tune_steps, tried, 0)
                report["tuning"] += tried
                best = max(tried, key=score)
                oragon_best.update({k: v for k, v in best["settings"].items()
                                    if k in ("cache_precision", "shared_cache")})
            if "ollama" in names:
                tried = []
                for parallel, kv in itertools.product(args.ollama_parallel.split(","), ["f16", "q8_0"]):
                    env = {"OLLAMA_NUM_PARALLEL": parallel.strip(), "OLLAMA_KV_CACHE_TYPE": kv}
                    run_config(ollama(env=env), f"tune ollama {env}", tune_steps, tried, 0)
                report["tuning"] += tried
                best = max(tried, key=score)
                ollama_best["env"].update({k: best["settings"]["environment"][k]
                                           for k in ("OLLAMA_NUM_PARALLEL", "OLLAMA_KV_CACHE_TYPE")})
                batches = []

                def batch_steps(runtime, numbers):
                    runtime.start()
                    runtime.ready()
                    return {"long_document": long_document(runtime, numbers, 3)}

                for batch in (512, 2048):
                    run_config(ollama(options={"num_batch": batch}), f"tune ollama num_batch {batch}",
                               batch_steps, batches, 0)
                report["tuning"] += batches
                best = min(batches, key=lambda e: e["long_document"]["ttft_ms_p50"] or 1e9)
                ollama_best["options"]["num_batch"] = best["settings"]["request_options"]["num_batch"]
            report["chosen"] = {"oragon": dict(oragon_best), "ollama": json.loads(json.dumps(ollama_best))}
            print(f"  chosen: {report['chosen']}", file=sys.stderr)

        for round_no in range(1, args.rounds + 1):
            print(f"round {round_no}", file=sys.stderr)
            rows = report["runs"]

            def main_steps(runtime, numbers):
                out = {"first_request": first_request(runtime, numbers)}
                print("    shared system prompt", file=sys.stderr)
                out["shared_prompt"] = levels_of(runtime, numbers, shared, levels, args.waves, 128)
                print("    mixed traffic", file=sys.stderr)
                out["mixed"] = levels_of(runtime, numbers, mixed_kind, [8, 32], 2, 128)
                out["long_document"] = long_document(runtime, numbers, 3)
                out["json_schema"] = json_schema(runtime, numbers, [1, 8], 16)
                out["conversations"] = conversations(runtime, numbers, 4, 5, False)
                if runtime.name == "oragon":
                    out["conversations_with_session"] = conversations(runtime, numbers, 4, 5, True)
                out["repeated"] = repeated(runtime, numbers, 10)
                out["alone"] = alone(runtime, numbers, 3, 256)
                return out

            def overload_steps(runtime, numbers):
                runtime.start()
                runtime.ready()
                runtime.stream(messages("shared", numbers.take()[0]), 8)
                cap = capacity(runtime, numbers, max(levels), 64)
                out = {"capacity_requests_per_second": round(cap, 2), "flood": [], "arrival_rate": []}
                for count in floods:
                    print(f"    flood of {count}", file=sys.stderr)
                    out["flood"].append(overload(runtime, numbers, [0.0] * count, 64, 1800))
                for times in rates:
                    rate = cap * times
                    count = int(rate * args.rate_seconds)
                    print(f"    {times}x capacity: {rate:.1f} requests/s for {args.rate_seconds:.0f} s",
                          file=sys.stderr)
                    entry = overload(runtime, numbers, [i / rate for i in range(count)], 64, 1800)
                    out["arrival_rate"].append({"times_capacity": times, "requests_per_second": round(rate, 2),
                                                **entry})
                return out

            def alone_steps(runtime, numbers):
                runtime.start()
                runtime.ready()
                runtime.stream(messages("short", numbers.take()[0]), 8)
                return {"alone": alone(runtime, numbers, 3, 256)}

            def warm_steps(runtime, numbers):
                return {"first_request": warm_first_request(runtime, numbers)}

            def cache_steps(runtime, numbers):
                runtime.start()
                runtime.ready()
                return {"repeated": repeated(runtime, numbers, 10)}

            def matched_steps(runtime, numbers):
                runtime.start()
                runtime.ready()
                runtime.stream(messages("shared", numbers.take()[0]), 8)
                return {"shared_prompt": levels_of(runtime, numbers, shared, levels, args.waves, 128),
                        "mixed": levels_of(runtime, numbers, mixed_kind, [8, 32], 2, 128),
                        "json_schema": json_schema(runtime, numbers, [1, 8], 16)}

            def startup_steps(runtime, numbers):
                return {"first_request": first_request(runtime, numbers)}

            for name in names:
                if args.part == "startup":
                    if name == "oragon":
                        run_config(oragon(), "best settings", startup_steps, rows, round_no)
                    else:
                        run_config(ollama(), "best settings", startup_steps, rows, round_no)
                        if ollama_best["env"]["OLLAMA_NUM_PARALLEL"] != str(FREE_LANES):
                            run_config(ollama(env={"OLLAMA_NUM_PARALLEL": str(FREE_LANES)}),
                                       f"OLLAMA_NUM_PARALLEL={FREE_LANES}", startup_steps, rows, round_no)
                    continue
                if name == "oragon":
                    if everything:
                        run_config(oragon(), "best settings", main_steps, rows, round_no)
                        run_config(oragon(warm_prompt=SYSTEM), "best settings + warm_prompt", warm_steps, rows,
                                   round_no)
                        if "answer_cache" not in not_measured:
                            run_config(oragon(answer_cache="auto"), "best settings + answer_cache", cache_steps,
                                       rows, round_no)
                    run_config(oragon(max_queue_wait=10), "best settings + max_queue_wait=10",
                               overload_steps, rows, round_no)
                    if large and everything and not gpu_model:
                        run_config(oragon(model=large), "larger model", alone_steps, rows, round_no)
                        run_config(oragon(model=large, draft_model=str(gguf)), "larger model + draft_model",
                                   alone_steps, rows, round_no)
                else:
                    if everything:
                        run_config(ollama(), "best settings", main_steps, rows, round_no)
                    if everything and ollama_best["env"]["OLLAMA_NUM_PARALLEL"] != str(FREE_LANES):
                        run_config(ollama(env={"OLLAMA_NUM_PARALLEL": str(FREE_LANES)}),
                                   f"OLLAMA_NUM_PARALLEL={FREE_LANES}",
                                   matched_steps, rows, round_no)
                    run_config(ollama(), "best settings, overload", overload_steps, rows, round_no)
                    if ollama_best["env"]["OLLAMA_NUM_PARALLEL"] != str(FREE_LANES):
                        run_config(ollama(env={"OLLAMA_NUM_PARALLEL": str(FREE_LANES)}),
                                   f"OLLAMA_NUM_PARALLEL={FREE_LANES}, overload", overload_steps, rows, round_no)
                    if large and everything and not gpu_model:
                        run_config(ollama(model=large), "larger model", alone_steps, rows, round_no)
    finally:
        if "ollama" in names:
            ollama_remove()
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"results: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
