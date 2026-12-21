#!/usr/bin/env python3
"""Oragon against Ollama, same model, same machine, one command.

Starts each server in turn on its own port, sends both the same streamed
requests at 1, 2, 4 and 8 at once, and records what a caller feels: total
tokens per second, time to the first token, and the peak memory of the
server's processes. Only one server is loaded at a time. It writes the
results as JSON and draws them as a chart (chart.py). Standard library only.

    pip install oragon                    # and install Ollama
    python benchmarks/vs_ollama.py        # qwen2.5-0.5b on both, about five minutes

    python benchmarks/vs_ollama.py --chart docs/media/benchmark-vs-ollama.svg
    python benchmarks/vs_ollama.py --gguf ./qwen2.5-0.5b-instruct-q4_k_m.gguf   # the very same file on both
    python benchmarks/vs_ollama.py --ollama-parallel 8 --oragon-args "--lanes 8"  # both at 8

Both answer the same number of requests at once: Oragon runs 16 lanes, and
Ollama gets OLLAMA_NUM_PARALLEL=16 to match, not its own default. Change
either with `--oragon-args` and `--ollama-parallel`; the settings used are
recorded in the result. Up to 16 lanes are free on Oragon (from the next
release; 4 before it); more than 16 needs a paid plan. Run it on a quiet
machine: other programs change the numbers.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import chart  # noqa: E402
import concurrency  # noqa: E402  (the same prompts and machine record)
import vs_llama_cpp  # noqa: E402  (starting and stopping a server)

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results" / "vs-ollama.local.json"
# Oragon runs up to 16 lanes free (more than 16 needs a paid plan); Ollama is
# given the same parallelism unless told otherwise.
FREE_LANES = 16


def stream_one(url: str, model: str, n: int, max_tokens: int, timeout: float) -> dict:
    """One streamed request: when the first token came, how many, how long."""
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": concurrency.prompt(n)}]}
    request = urllib.request.Request(
        url + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ.get('ORAGON_AUTH_TOKEN', 'local')}"})
    started = time.perf_counter()
    first, pieces, usage = None, 0, None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"].get("completion_tokens")
                for choice in event.get("choices") or []:
                    if (choice.get("delta") or {}).get("content"):
                        pieces += 1
                        if first is None:
                            first = time.perf_counter() - started
    except urllib.error.HTTPError as error:
        try:
            said = error.read(2000).decode("utf-8", "replace")
        except OSError:
            said = ""
        return {"ok": False, "status": error.code, "said": said}
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"ok": False, "status": str(error)}
    seconds = time.perf_counter() - started
    counted_by = "usage" if isinstance(usage, int) else "stream pieces"
    return {"ok": first is not None, "status": None if first is not None else "no tokens", "seconds": seconds, "ttft": first,
            "tokens": usage if isinstance(usage, int) else pieces, "counted_by": counted_by}


class MemoryWatch:
    """The peak resident memory of a process and everything it started, sampled
    from outside with `ps` (macOS and Linux). With `include_root=False`, only
    what it started: a script measuring the servers it runs, not itself."""

    def __init__(self, pid: int, every: float = 0.25, include_root: bool = True):
        self.pid, self.every, self.peak_mb = pid, every, 0.0
        self.include_root = include_root
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def now_mb(self) -> float:
        try:
            listing = subprocess.check_output(["ps", "-A", "-o", "pid=,ppid=,rss="], text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return 0.0
        children, rss = {}, {}
        for row in listing.splitlines():
            fields = row.split()
            if len(fields) == 3 and all(field.isdigit() for field in fields):
                pid, ppid, kb = (int(field) for field in fields)
                children.setdefault(ppid, []).append(pid)
                rss[pid] = kb
        total, todo = 0, [self.pid]
        while todo:
            pid = todo.pop()
            if pid != self.pid or self.include_root:
                total += rss.get(pid, 0)
            todo += children.get(pid, [])
        return total / 1024

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self.now_mb())
            self._stop.wait(self.every)

    def __enter__(self) -> "MemoryWatch":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self.now_mb())


def level_of(url: str, model: str, pid: int, level: int, waves: int, args, offset: int) -> dict:
    """`level * waves` requests, `level` in flight at once, the first wave released together."""
    total = level * waves
    barrier = threading.Barrier(level)

    def run(n: int) -> dict:
        if n < level:
            barrier.wait()
        return stream_one(url, model, offset + n, args.max_tokens, args.timeout)

    with MemoryWatch(pid) as memory:
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
            results = list(pool.map(run, range(total)))
        wall = time.perf_counter() - started
    done = [r for r in results if r["ok"]]
    ttfts = sorted(r["ttft"] * 1000 for r in done)
    return {
        "concurrency": level,
        "requests": total,
        "answered": len(done),
        "failed": total - len(done),
        "failures": sorted({str(r["status"]) for r in results if not r["ok"]}),
        "wall_seconds": round(wall, 2),
        "total_tokens_per_second": round(sum(r["tokens"] for r in done) / wall, 1) if wall else None,
        "ttft_median_ms": round(statistics.median(ttfts)) if ttfts else None,
        "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))]) if ttfts else None,
        "peak_memory_mb": round(memory.peak_mb),
        "tokens_counted_by": sorted({r["counted_by"] for r in done}),
    }


def ready(url: str, process: subprocess.Popen, wait: float) -> None:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the server exited with code {process.returncode} before it was ready")
        try:
            with urllib.request.urlopen(url + "/models", timeout=5):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    raise RuntimeError(f"nothing answered at {url} after {wait:.0f} s")


def served_name(url: str, model: str) -> str:
    """The name the server lists the model under: a server given a file path
    may list it by its own name, and answers 404 to the path."""
    try:
        with urllib.request.urlopen(url + "/models", timeout=10) as response:
            listed = [entry.get("id") for entry in json.load(response).get("data") or []]
    except (urllib.error.URLError, OSError, ValueError, AttributeError):
        return model
    if model in listed or len(listed) != 1 or not isinstance(listed[0], str):
        return model
    return listed[0]


def in_use(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError):
        return False


def measure(name: str, command: list, env: dict, url: str, model: str, args, levels: list,
            prepare=None) -> list:
    print(f"{name}:", file=sys.stderr)
    process = start_with_env(command, env or {})
    try:
        ready(url, process, args.startup_timeout)
        if prepare:
            prepare()
        model = served_name(url, model)
        # Load the model before the clock starts. A server whose model is
        # still loading (Oragon's vLLM backend starts its model server first)
        # answers 429 busy, which is a "come back shortly": wait and ask again.
        deadline = time.monotonic() + args.startup_timeout
        while True:
            warm = stream_one(url, model, 0, 8, args.timeout)
            if warm["ok"] or warm["status"] not in (429, 503) or time.monotonic() > deadline:
                break
            time.sleep(5)
        if not warm["ok"]:
            said = warm.get("said")
            raise RuntimeError(f"the first request failed ({warm['status']})" + (f": {said}" if said else ""))
        runs, offset = [], 1
        for level in levels:
            result = level_of(url, model, process.pid, level, args.waves, args, offset)
            offset += result["requests"]
            result["runtime"] = name
            runs.append(result)
            print(f"  {level:>2} at once: {result['total_tokens_per_second']} tok/s, first token "
                  f"{result['ttft_median_ms']} ms, peak {result['peak_memory_mb']} MB, "
                  f"{result['failed']} failed", file=sys.stderr)
        return runs
    finally:
        vs_llama_cpp.stop(process)
        time.sleep(args.settle)   # let memory come back before the next server loads


def start_with_env(command: list, env: dict) -> subprocess.Popen:
    shown = [f"{key}={shlex.quote(value)}" for key, value in env.items()] + [shlex.quote(p) for p in command]
    print("  $ " + " ".join(shown), file=sys.stderr)
    return subprocess.Popen(command, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=(os.name == "posix"))


def table(runs: list) -> str:
    rows = ["| At once | Oragon tok/s | Ollama tok/s | Oragon first token | Ollama first token |",
            "|---|---|---|---|---|"]
    by = {(run["runtime"], run["concurrency"]): run for run in runs}
    for level in sorted({run["concurrency"] for run in runs}):
        ours, theirs = by.get(("oragon", level), {}), by.get(("ollama", level), {})
        rows.append(f"| {level} | {ours.get('total_tokens_per_second', '')} | "
                    f"{theirs.get('total_tokens_per_second', '')} | {ours.get('ttft_median_ms', '')} ms | "
                    f"{theirs.get('ttft_median_ms', '')} ms |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Oragon against Ollama, same model, one at a time.")
    parser.add_argument("--oragon-model", default="qwen2.5-0.5b", help="model for Oragon (default qwen2.5-0.5b)")
    parser.add_argument("--ollama-model", default="qwen2.5:0.5b", help="model for Ollama (default qwen2.5:0.5b)")
    parser.add_argument("--gguf", help="one .gguf file for both servers, instead of the two model names")
    parser.add_argument("--concurrency", default="1,2,4,8", help="comma-separated (default 1,2,4,8)")
    parser.add_argument("--waves", type=int, default=3, help="requests per level = level x waves (default 3)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600, help="seconds per request")
    parser.add_argument("--startup-timeout", type=float, default=600, help="seconds to wait for a server")
    parser.add_argument("--settle", type=float, default=10, help="seconds between servers (default 10)")
    parser.add_argument("--oragon-port", type=int, default=8091)
    parser.add_argument("--ollama-port", type=int, default=11435)
    parser.add_argument("--oragon", default="oragon", help="the oragon command (default: oragon)")
    parser.add_argument("--ollama", default="ollama", help="the ollama command (default: ollama)")
    parser.add_argument("--oragon-args", default="", help="extra flags for oragon serve")
    parser.add_argument("--ollama-parallel", type=int, default=FREE_LANES,
                        help=f"OLLAMA_NUM_PARALLEL for Ollama (default {FREE_LANES}, the lanes Oragon's "
                             "free plan runs, so both answer as many requests at once; 0 for Ollama's own default)")
    parser.add_argument("--only", choices=["oragon", "ollama"], help="measure just this one")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"the JSON result (default {DEFAULT_OUT.name})")
    parser.add_argument("--chart", help="where to draw the chart (default: the JSON's name, .svg)")
    args = parser.parse_args()

    levels = [int(level) for level in args.concurrency.split(",") if level.strip()]
    names = [args.only] if args.only else ["oragon", "ollama"]
    for name in names:
        command = args.oragon if name == "oragon" else args.ollama
        if not shutil.which(command):
            print(f"`{command}` is not installed", file=sys.stderr)
            return 2
    for port in (args.oragon_port, args.ollama_port):
        if in_use(port):
            print(f"something already answers on port {port}; stop it or pick another port", file=sys.stderr)
            return 2
    for port, label in ((8080, "an Oragon server"), (11434, "Ollama")):
        if in_use(port):
            print(f"note: {label} is already running on port {port}; for a fair result, stop it "
                  "so it holds no memory or processor time", file=sys.stderr)

    gguf = pathlib.Path(args.gguf).expanduser().resolve() if args.gguf else None
    if gguf and not gguf.is_file():
        print(f"no model file at {gguf}", file=sys.stderr)
        return 2
    oragon_model = str(gguf) if gguf else args.oragon_model
    ollama_model = "vs-ollama-bench" if gguf else args.ollama_model
    ollama_env = {"OLLAMA_HOST": f"127.0.0.1:{args.ollama_port}"}
    if args.ollama_parallel:
        ollama_env["OLLAMA_NUM_PARALLEL"] = str(args.ollama_parallel)

    def ollama_model_ready() -> None:
        """Pull the model, or build it from the GGUF file, through the server just started."""
        env = {**os.environ, "OLLAMA_HOST": ollama_env["OLLAMA_HOST"]}
        if gguf:
            with tempfile.TemporaryDirectory() as folder:
                modelfile = pathlib.Path(folder) / "Modelfile"
                modelfile.write_text(f"FROM {gguf}\n")
                subprocess.run([args.ollama, "create", ollama_model, "-f", str(modelfile)], env=env, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.run([args.ollama, "pull", ollama_model], env=env, check=True)

    def oragon_lanes() -> None:
        """Record how many lanes the Oragon server runs, as it reports them."""
        try:
            with urllib.request.urlopen(oragon_url + "/status", timeout=10) as response:
                total = (json.load(response).get("lanes") or {}).get("total")
        except (urllib.error.URLError, OSError, ValueError, AttributeError):
            return
        if isinstance(total, int):
            report["lanes"]["oragon"] = total

    oragon_url = f"http://127.0.0.1:{args.oragon_port}/v1"
    ollama_url = f"http://127.0.0.1:{args.ollama_port}/v1"
    servers = {
        "oragon": ([args.oragon, "serve", oragon_model, "--host", "127.0.0.1", "--port", str(args.oragon_port),
                    *shlex.split(args.oragon_args)], None, oragon_url, oragon_model, oragon_lanes),
        "ollama": ([args.ollama, "serve"], ollama_env, ollama_url, ollama_model, ollama_model_ready),
    }

    report = {
        "machine": concurrency.machine(),
        "models": {"oragon": pathlib.Path(oragon_model).name if gguf else oragon_model,
                   "ollama": gguf.name if gguf else ollama_model},
        "same_file": bool(gguf),
        "model_file": concurrency.model_file(gguf) if gguf else None,
        "max_tokens": args.max_tokens,
        "waves": args.waves,
        "versions": {"oragon": vs_llama_cpp.oragon_version(),
                     "ollama": vs_llama_cpp.version_of([args.ollama, "--version"]).split()[-1]},
        "settings": {"oragon": args.oragon_args or "defaults",
                     "ollama": f"OLLAMA_NUM_PARALLEL={args.ollama_parallel}" if args.ollama_parallel
                     else "defaults"},
        # Requests each answers at once: Oragon's lanes as its server reports
        # them, Ollama's OLLAMA_NUM_PARALLEL (None: Ollama's own default).
        "lanes": {"oragon": None, "ollama": args.ollama_parallel or None},
        "runs": [],
    }
    for name in names:
        command, env, url, model, prepare = servers[name]
        try:
            report["runs"] += measure(name, command, env, url, model, args, levels, prepare)
        except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
            print(f"  {name}: {error}", file=sys.stderr)
            return 1

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    drawing = pathlib.Path(args.chart) if args.chart else out.with_suffix(".svg")
    drawing.parent.mkdir(parents=True, exist_ok=True)
    drawing.write_text(chart.render(report))
    print(table(report["runs"]), file=sys.stderr)
    print(f"results: {out}\nchart:   {drawing}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
