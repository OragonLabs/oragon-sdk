"""A stand-in for Ollama on 127.0.0.1, so the tests need no model and no network.

It answers Ollama's identifying routes and serves `/v1/chat/completions`
from a list of replies the test queues, keeping what the client sent.
"""

from __future__ import annotations

import json
import threading
import typing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class StubOllama:
    def __init__(self, model: str = "qwen2.5:1.5b"):
        self.model = model
        self.replies: typing.List[str] = []
        self.requests: typing.List[typing.Dict[str, typing.Any]] = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler(self) -> typing.Type[BaseHTTPRequestHandler]:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: typing.Any) -> None:
                pass

            def _json(self, body: typing.Any, status: int = 200) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    return self._json({"object": "list", "data": [{"id": stub.model, "object": "model", "owned_by": "library"}]})
                if self.path == "/api/version":
                    return self._json({"version": "0.40.22"})
                if self.path == "/api/ps":
                    return self._json({"models": [{"name": stub.model, "model": stub.model, "context_length": 8192}]})
                return self._json({"error": "not found"}, 404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/api/show":
                    return self._json({"capabilities": ["completion", "tools"], "model_info": {}})
                if self.path != "/v1/chat/completions":
                    return self._json({"error": "not found"}, 404)
                stub.requests.append(body)
                content = stub.replies.pop(0) if stub.replies else "{}"
                return self._json({
                    "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": stub.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 80},
                })

        return Handler
