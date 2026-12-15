"""A stand-in for the Anthropic Messages API, for testing the SDK's adapter.

Serves `GET /v1/models` and `POST /v1/messages` from a script: each test
queues the replies it wants (a message, an error, a stream of events) and
reads back what the SDK sent, headers included. No network beyond
127.0.0.1, and never the real API.
"""

from __future__ import annotations

import json
import threading
import typing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeAnthropic:
    def __init__(self, models: typing.Sequence[str] = ("test-model-a",), key: str = "test-key"):
        self.models = list(models)
        self.key = key
        self.requests: typing.List[typing.Dict[str, typing.Any]] = []
        self.replies: typing.List[typing.Dict[str, typing.Any]] = []
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.httpd.server_address[1]
        self.root = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # -- scripting -------------------------------------------------------

    def reply(self, content: typing.Sequence[typing.Dict[str, typing.Any]], stop_reason: str = "end_turn",
              usage: typing.Optional[typing.Dict[str, int]] = None) -> None:
        self.replies.append({"message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": list(content),
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": usage or {"input_tokens": 7, "output_tokens": 3},
        }})

    def text(self, text: str, **kw: typing.Any) -> None:
        self.reply([{"type": "text", "text": text}], **kw)

    def fail(self, status: int, kind: str, message: str, headers: typing.Optional[typing.Dict[str, str]] = None) -> None:
        self.replies.append({"status": status, "body": {"type": "error", "error": {"type": kind, "message": message}},
                             "headers": headers or {}})

    def stream(self, events: typing.Sequence[typing.Dict[str, typing.Any]]) -> None:
        self.replies.append({"events": list(events)})

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- the server ------------------------------------------------------

    def _handler(self) -> typing.Type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: typing.Any) -> None:
                pass

            def _json(self, status: int, body: typing.Any, headers: typing.Optional[typing.Dict[str, str]] = None) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def _authorised(self) -> bool:
                if self.headers.get("x-api-key") != fake.key or not self.headers.get("anthropic-version"):
                    self._json(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
                    return False
                return True

            def do_GET(self) -> None:
                if self.path.split("?")[0] != "/v1/models":
                    return self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": "not found"}})
                if self._authorised():
                    self._json(200, {"data": [{"type": "model", "id": m, "display_name": m} for m in fake.models],
                                     "has_more": False})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path != "/v1/messages":
                    return self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": "not found"}})
                if not self._authorised():
                    return None
                body = json.loads(raw or b"{}")
                with fake._lock:
                    fake.requests.append({"body": body, "headers": {k.lower(): v for k, v in self.headers.items()}})
                    script = fake.replies.pop(0) if fake.replies else None
                if script is None:
                    script = {"message": {"id": "msg_0", "type": "message", "role": "assistant",
                                          "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                          "usage": {"input_tokens": 1, "output_tokens": 1}}}
                if "status" in script:
                    return self._json(script["status"], script["body"], script["headers"])
                if "events" in script:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for event in script["events"]:
                        self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
                    return None
                return self._json(200, {**script["message"], "model": body.get("model")})

        return Handler
