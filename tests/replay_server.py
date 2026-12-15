"""A stub model server that replays one recorded runtime exchange.

It answers the runtime's own routes (`routes`, keyed "GET /api/version",
"POST /api/show", ...) with the recorded JSON, lists `models` at
/v1/models unless a route says otherwise, and serves chat replies in
order, keeping every chat request it was sent. Used by the contract tier
(test_runtime_fixtures.py) and by tests that need a runtime the
general stand-in does not pose as. No model, no network beyond 127.0.0.1.
"""

from __future__ import annotations

import json
import threading
import typing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ReplayServer:
    """Answers one fixture's routes and chat replies on 127.0.0.1."""

    def __init__(self, fixture: typing.Mapping[str, typing.Any]):
        server = fixture.get("server") or {}
        self.routes = dict(server.get("routes") or {})
        self.models = list(server.get("models") or ["tiny-model"])
        self.replies = [e["reply"] for e in fixture.get("exchanges") or []]
        self.requests: typing.List[typing.Dict[str, typing.Any]] = []
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.root = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler(self) -> typing.Type[BaseHTTPRequestHandler]:
        replay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: typing.Any) -> None:
                pass

            def _send(self, status: int, body: typing.Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _route(self, method: str) -> bool:
                key = f"{method} {self.path}"
                if key in replay.routes:
                    self._send(200, replay.routes[key])
                    return True
                if key == "GET /v1/models":
                    self._send(200, {"object": "list", "data": [
                        {"id": m, "object": "model", "owned_by": "organization"} for m in replay.models]})
                    return True
                return False

            def do_GET(self) -> None:
                if not self._route("GET"):
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self._route("POST"):
                    return
                if not self.path.endswith("/chat/completions"):
                    return self._send(404, {"error": "not found"})
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                with replay._lock:
                    replay.requests.append({"path": self.path, "body": body})
                    reply = replay.replies.pop(0) if replay.replies else None
                if reply is None:
                    return self._send(500, {"error": {"message": "the fixture has no reply left for this request"}})
                if "stream" in reply:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for delta in reply["stream"]:
                        delta = dict(delta)
                        event = {"id": "s1", "object": "chat.completion.chunk", "created": 1, "model": body.get("model"),
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": delta.pop("finish_reason", None)}]}
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    if reply.get("usage") and (body.get("stream_options") or {}).get("include_usage"):
                        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': reply['usage']})}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return None
                return self._send(int(reply.get("status", 200)), reply.get("body"))

        return Handler
