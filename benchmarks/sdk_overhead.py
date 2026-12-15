"""How much time the SDK adds to a request, compared with a raw HTTP call.

    python benchmarks/sdk_overhead.py            # 300 requests each way
    python benchmarks/sdk_overhead.py --requests 1000 --json

Starts a stand-in server on 127.0.0.1 that answers every chat request at
once with the same reply, so no model runs and the difference between the
two columns is the SDK's own work: building the request, reading the reply
into one shape, the checks, and recording the request on this machine.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from oragon import Oragon, user

_REPLY = json.dumps({
    "id": "x", "object": "chat.completion", "created": 1, "model": "stub",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
}).encode()
_MODELS = json.dumps({"object": "list", "data": [{"id": "stub", "object": "model", "owned_by": "x"}]}).encode()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(_MODELS)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(_REPLY)


def _timed(call, n: int) -> list:
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    payload = {"model": "stub", "messages": [{"role": "user", "content": "hi"}]}
    try:
        with httpx.Client() as raw, Oragon(base_url=base, model="stub") as client:
            for _ in range(20):  # warm both paths
                raw.post(base + "/v1/chat/completions", json=payload)
                client.chat.generate(messages=[user("hi")])
            raw_ms = _timed(lambda: raw.post(base + "/v1/chat/completions", json=payload).json(), args.requests)
            sdk_ms = _timed(lambda: client.chat.generate(messages=[user("hi")]), args.requests)
    finally:
        server.shutdown()

    result = {
        "requests": args.requests,
        "raw_http_ms_p50": round(statistics.median(raw_ms), 3),
        "sdk_ms_p50": round(statistics.median(sdk_ms), 3),
        "overhead_ms_p50": round(statistics.median(sdk_ms) - statistics.median(raw_ms), 3),
        "raw_http_ms_p95": round(sorted(raw_ms)[int(0.95 * len(raw_ms)) - 1], 3),
        "sdk_ms_p95": round(sorted(sdk_ms)[int(0.95 * len(sdk_ms)) - 1], 3),
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"raw HTTP  p50 {result['raw_http_ms_p50']:.2f} ms   p95 {result['raw_http_ms_p95']:.2f} ms")
        print(f"SDK       p50 {result['sdk_ms_p50']:.2f} ms   p95 {result['sdk_ms_p95']:.2f} ms")
        print(f"overhead  p50 {result['overhead_ms_p50']:.2f} ms per request")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
