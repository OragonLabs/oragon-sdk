#!/usr/bin/env python3
"""Oragon against the stock llama.cpp server, same model file, same machine.

Oragon is built on llama.cpp (see docs/built-on.md). This measures what the
layers on top change when many requests arrive at once: it starts each server
in turn with the same GGUF file and the same number of lanes, sends the same
requests as concurrency.py, stops it, and prints both side by side. Only one
server is loaded at a time. Standard library only.

    pip install oragon                     # and build or install llama.cpp's llama-server
    python benchmarks/vs_llama_cpp.py --model ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf
    python benchmarks/vs_llama_cpp.py --model ./my.gguf --lanes 4 --concurrency 1,8,16,32 --json

What is held equal:

- the model file, the machine, the prompts, `temperature 0` and `max_tokens`;
- lanes: Oragon `--slots N` and llama-server `--parallel N`;
- context per request: Oragon `--ctx C`; llama-server splits `--ctx-size`
  across its lanes, so it gets `C x N`;
- the GPU: both use it if there is one (llama-server is given
  `--n-gpu-layers 999`, which Oragon does on its own).

Anything else each server does by default, it does here too. Pass extra flags
with `--oragon-args` and `--llama-args`, and say which you used when you
share a result. Up to 16 lanes are free on Oragon (from the next release; 4
before it); more than 16 needs a paid plan.
"""

import argparse
import json
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import concurrency  # noqa: E402  (same requests and measurements as concurrency.py)


def version_of(command: list) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = (done.stdout + done.stderr).strip().splitlines()
    return next((line.strip() for line in lines if "version" in line.lower()), lines[-1] if lines else "unknown")


def oragon_version() -> str:
    try:
        from importlib.metadata import version
        return version("oragon")
    except Exception:  # noqa: BLE001 - only for the report
        return "unknown"


def start(command: list) -> subprocess.Popen:
    """Its own process group, so stopping it stops everything it started."""
    print("  $ " + " ".join(shlex.quote(part) for part in command), file=sys.stderr)
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=(os.name == "posix"))


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait(timeout=30)


def served_model(url: str, process: subprocess.Popen, wait: float) -> str:
    """Wait for the server's model list, and return the id it serves."""
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the server exited with code {process.returncode} before it was ready")
        try:
            with urllib.request.urlopen(url + "/models", timeout=5) as response:
                models = json.loads(response.read()).get("data") or []
            if models:
                return models[0]["id"]
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
            pass
        time.sleep(1)
    raise RuntimeError(f"no model at {url} after {wait:.0f} s")


def measure(name: str, command: list, url: str, args, levels: list) -> list:
    print(f"{name}:", file=sys.stderr)
    process = start(command)
    try:
        target = {"url": url, "model": served_model(url, process, args.startup_timeout)}
        token = os.environ.get("ORAGON_AUTH_TOKEN", "local")
        warm = concurrency.one(target, token, 0, 8, args.timeout)   # load before the clock starts
        if not warm["ok"]:
            raise RuntimeError(f"the first request failed ({warm['status']})")
        runs, offset = [], 0
        for level in levels:
            total = args.requests or level
            result = concurrency.round_of(target, token, level, total, args.max_tokens, args.timeout, offset)
            offset += total
            result["runtime"] = name
            runs.append(result)
            print(f"  {level:>3} at once, {total:>5} requests: {result['wall_seconds']:>8.2f} s, "
                  f"{result['total_tokens_per_second']} tok/s total, "
                  f"{result['answered']} answered, {result['failed']} failed", file=sys.stderr)
        return runs
    finally:
        stop(process)
        time.sleep(args.settle)   # let memory come back before the next server loads


def table(oragon_runs: list, llama_runs: list) -> str:
    rows = ["| At once | Requests | Oragon | llama-server | Oragon tok/s | llama-server tok/s |",
            "|---|---|---|---|---|---|"]
    for ours, theirs in zip(oragon_runs, llama_runs):
        rows.append(f"| {ours['concurrency']} | {ours['requests']} | {ours['wall_seconds']} s | "
                    f"{theirs['wall_seconds']} s | {ours['total_tokens_per_second']} | "
                    f"{theirs['total_tokens_per_second']} |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Oragon against llama.cpp's llama-server, one at a time.")
    parser.add_argument("--model", required=True, help="a .gguf file both servers load")
    parser.add_argument("--lanes", type=int, default=4, help="requests generating at once, on both (default 4)")
    parser.add_argument("--ctx", type=int, default=4096, help="context per request, in tokens (default 4096)")
    parser.add_argument("--concurrency", default="1,8,16,32", help="comma-separated (default 1,8,16,32)")
    parser.add_argument("--requests", type=int, help="requests per round (default: the concurrency)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600, help="seconds per request")
    parser.add_argument("--startup-timeout", type=float, default=600, help="seconds to wait for a server")
    parser.add_argument("--settle", type=float, default=5, help="seconds between servers (default 5)")
    parser.add_argument("--port", type=int, default=8090, help="port both servers use, one at a time")
    parser.add_argument("--oragon", default="oragon", help="the oragon command (default: oragon)")
    parser.add_argument("--llama-server", default="llama-server", help="llama.cpp's server (default: llama-server)")
    parser.add_argument("--oragon-args", default="", help="extra flags for oragon serve")
    parser.add_argument("--llama-args", default="", help="extra flags for llama-server")
    parser.add_argument("--only", choices=["oragon", "llama-server"], help="measure just this one")
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    args = parser.parse_args()

    model = pathlib.Path(args.model).expanduser().resolve()
    if not model.is_file():
        print(f"no model file at {model}", file=sys.stderr)
        return 2
    levels = [int(level) for level in args.concurrency.split(",") if level.strip()]
    url = f"http://127.0.0.1:{args.port}/v1"
    servers = {
        "oragon": [args.oragon, "serve", str(model), "--host", "127.0.0.1", "--port", str(args.port),
                   "--ctx", str(args.ctx), "--slots", str(args.lanes), *shlex.split(args.oragon_args)],
        "llama-server": [args.llama_server, "--model", str(model), "--host", "127.0.0.1", "--port", str(args.port),
                         "--ctx-size", str(args.ctx * args.lanes), "--parallel", str(args.lanes),
                         "--n-gpu-layers", "999", *shlex.split(args.llama_args)],
    }
    names = [args.only] if args.only else ["oragon", "llama-server"]

    report = {
        "machine": concurrency.machine(),
        "model_file": model.name,
        "model_file_sha256": concurrency.model_file(model)["sha256"],
        "lanes": args.lanes, "ctx_per_request": args.ctx, "max_tokens": args.max_tokens,
        "versions": {"oragon": oragon_version(), "llama-server": version_of([args.llama_server, "--version"])},
        "commands": {name: " ".join(shlex.quote(part) for part in servers[name]) for name in names},
        "runs": [],
    }
    results = {}
    for name in names:
        try:
            results[name] = measure(name, servers[name], url, args, levels)
        except (RuntimeError, OSError) as error:
            print(f"  {name}: {error}", file=sys.stderr)
            return 1
        report["runs"] += results[name]

    if len(results) == 2:
        print(table(results["oragon"], results["llama-server"]), file=sys.stderr)
    if args.json:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
