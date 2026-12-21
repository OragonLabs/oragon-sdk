#!/usr/bin/env python3
"""Many requests at once, against any OpenAI-compatible server.

Fires requests at the same instant and reports how long they take: the whole
batch, each request, and tokens per second. Every request asks something
different, so no answer is served from a cache. Standard library only.

    oragon serve qwen2.5-1.5b                       # in another terminal
    python benchmarks/concurrency.py                # Oragon at 1, 8, 16 and 32 at once

    ollama serve                                    # and pull the same model
    python benchmarks/concurrency.py --compare ollama

    python benchmarks/concurrency.py --concurrency 16 --requests 1000   # 1,000 requests, 16 at a time
    python benchmarks/concurrency.py --json > benchmarks/results/my-machine.local.json

For a fair comparison, give both runtimes the same model file and the same
machine, and keep only one of them loaded while it is measured: run the
script once per runtime (`--only ollama`) and stop the other between runs.
Ollama answers one request at a time unless `OLLAMA_NUM_PARALLEL` is raised;
say which setting you used when you share a result.
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

TARGETS = {
    "oragon": {"url": "http://127.0.0.1:8080/v1", "model": "qwen2.5-1.5b"},
    "ollama": {"url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:1.5b"},
}
TOPICS = ["rivers", "bridges", "volcanoes", "deserts", "libraries", "markets", "trains", "forests",
          "harbours", "mountains", "islands", "bakeries", "lighthouses", "stadiums", "museums", "gardens"]


def prompt(n: int) -> str:
    topic = TOPICS[n % len(TOPICS)]
    return f"Request {n}: write four sentences about {topic}, numbered, with one surprising fact."


def post(url: str, token: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def one(target: dict, token: str, n: int, max_tokens: int, timeout: float) -> dict:
    started = time.perf_counter()
    try:
        reply = post(target["url"], token, {
            "model": target["model"], "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt(n)}],
        }, timeout)
    except urllib.error.HTTPError as error:
        return {"ok": False, "status": error.code, "seconds": time.perf_counter() - started}
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"ok": False, "status": str(error), "seconds": time.perf_counter() - started}
    seconds = time.perf_counter() - started
    tokens = int((reply.get("usage") or {}).get("completion_tokens") or 0)
    return {"ok": True, "seconds": seconds, "tokens": tokens}


def round_of(target: dict, token: str, concurrency: int, total: int, max_tokens: int,
             timeout: float, offset: int) -> dict:
    """`total` requests, `concurrency` in flight at once, released together."""
    barrier = threading.Barrier(min(concurrency, total))

    def run(n: int) -> dict:
        if n < concurrency:
            barrier.wait()   # the first wave leaves at the same instant
        return one(target, token, offset + n, max_tokens, timeout)

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(run, range(total)))
    wall = time.perf_counter() - started
    done = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    per_request = [r["tokens"] / r["seconds"] for r in done if r["seconds"] > 0 and r["tokens"]]
    return {
        "concurrency": concurrency,
        "requests": total,
        "wall_seconds": round(wall, 2),
        "answered": len(done),
        "failed": len(failed),
        "failures": sorted({str(r["status"]) for r in failed}),
        "slowest_seconds": round(max((r["seconds"] for r in done), default=0), 2),
        "median_seconds": round(statistics.median([r["seconds"] for r in done]), 2) if done else None,
        "total_tokens_per_second": round(sum(r["tokens"] for r in done) / wall, 1) if wall else None,
        "slowest_request_tokens_per_second": round(min(per_request), 1) if per_request else None,
    }


def machine() -> dict:
    """What the numbers were measured on. No hostname, address or serial number."""
    info = {"os": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    try:
        if sys.platform == "darwin":
            info["memory_gb"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30, 1)
            info["chip"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as meminfo:
                kb = int(meminfo.readline().split()[1])
            info["memory_gb"] = round(kb / 2**20, 1)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return info


def model_file(path) -> dict:
    """The exact model file a run used, so anyone can fetch the same one:
    its name, size and SHA-256. Read once, before anything is timed."""
    import hashlib
    import pathlib

    path = pathlib.Path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Many requests at once against OpenAI-compatible servers.")
    parser.add_argument("--compare", choices=["ollama"], help="also measure this runtime, after Oragon")
    parser.add_argument("--only", choices=sorted(TARGETS), help="measure just this runtime")
    parser.add_argument("--concurrency", default="1,8,16,32", help="comma-separated (default 1,8,16,32)")
    parser.add_argument("--requests", type=int, help="requests per round (default: the concurrency)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--oragon-url", default=TARGETS["oragon"]["url"])
    parser.add_argument("--oragon-model", default=TARGETS["oragon"]["model"])
    parser.add_argument("--ollama-url", default=TARGETS["ollama"]["url"])
    parser.add_argument("--ollama-model", default=TARGETS["ollama"]["model"])
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    args = parser.parse_args()

    targets = {"oragon": {"url": args.oragon_url, "model": args.oragon_model},
               "ollama": {"url": args.ollama_url, "model": args.ollama_model}}
    names = [args.only] if args.only else ["oragon"] + ([args.compare] if args.compare else [])
    levels = [int(level) for level in args.concurrency.split(",") if level.strip()]
    token = os.environ.get("ORAGON_AUTH_TOKEN", "local")

    report = {"machine": machine(), "max_tokens": args.max_tokens, "runs": []}
    offset = 0
    for name in names:
        target = targets[name]
        print(f"{name}: {target['model']} at {target['url']}", file=sys.stderr)
        warm = one(target, token, 0, 8, args.timeout)   # load the model before the clock starts
        if not warm["ok"]:
            print(f"  not reachable ({warm['status']}); is it running?", file=sys.stderr)
            return 1
        for level in levels:
            total = args.requests or level
            result = round_of(target, token, level, total, args.max_tokens, args.timeout, offset)
            offset += total
            result["runtime"], result["model"] = name, target["model"]
            report["runs"].append(result)
            print(f"  {level:>3} at once, {total:>5} requests: {result['wall_seconds']:>8.2f} s, "
                  f"slowest {result['slowest_seconds']:.2f} s, {result['total_tokens_per_second']} tok/s total, "
                  f"{result['answered']} answered, {result['failed']} failed", file=sys.stderr)

    if args.json:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
