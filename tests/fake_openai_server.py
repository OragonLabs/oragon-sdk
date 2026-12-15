"""A stand-in model server for testing the SDK against other runtimes.

It answers like one runtime (`flavor`: "ollama", "vllm", "lmstudio",
"oragon", "kokoro" or "generic") on its identifying routes, and serves
`/v1/chat/completions` from a script: each test queues the replies it wants
(a message, an error status, a stream of chunks) and reads back what the SDK
sent. No model, no network beyond 127.0.0.1.

`speech=True` adds `/v1/audio/speech`: it answers `SPEECH_SAMPLES` as raw
PCM when asked for "pcm", as a WAV file (with the streamed form's unknown
size, `speech_rate` per second) when asked for "wav", in pieces of odd sizes.
"""

from __future__ import annotations

import io
import json
import struct
import threading
import time
import typing
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


#: What the fake speaks: 16-bit mono samples.
SPEECH_SAMPLES = struct.pack("<8h", 0, 1000, -1000, 32767, -32768, 5, -5, 0)


def wav_bytes(samples: bytes, rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(samples)
    return out.getvalue()


class FakeServer:
    def __init__(self, flavor: str = "generic", models: typing.Sequence[str] = ("tiny-model",), **extra: typing.Any):
        self.flavor = flavor
        self.models = list(models)
        self.extra = extra
        self.requests: typing.List[typing.Dict[str, typing.Any]] = []
        self.replies: typing.List[typing.Any] = []
        self.files: typing.List[typing.Dict[str, typing.Any]] = []
        #: Seconds each chat reply waits before it is sent, for tests of
        #: what a caller does while a request is in flight.
        self.delay = 0.0
        self._lock = threading.Lock()
        handler = self._handler()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.root = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    # -- scripting -------------------------------------------------------

    def reply(self, content: typing.Optional[str] = "ok", **message: typing.Any) -> None:
        """Queue one chat reply. Extra keys go on the message (tool_calls,
        reasoning_content, ...); `finish_reason` and `usage` on the choice;
        `reply_id` is the completion's id."""
        finish = message.pop("finish_reason", "stop")
        usage = message.pop("usage", {"prompt_tokens": 5, "completion_tokens": 2})
        reply_id = message.pop("reply_id", "chatcmpl-1")
        self.replies.append({"message": {"role": "assistant", "content": content, **message}, "finish_reason": finish,
                             "usage": usage, "id": reply_id})

    def fail(self, status: int, body: typing.Any, headers: typing.Optional[typing.Dict[str, str]] = None) -> None:
        self.replies.append({"status": status, "body": body, "headers": headers or {}})

    def stream(self, chunks: typing.Sequence[typing.Dict[str, typing.Any]], usage: typing.Optional[typing.Dict[str, int]] = None) -> None:
        self.replies.append({"stream": list(chunks), "usage": usage})

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- the server ------------------------------------------------------

    def _models_body(self) -> typing.Dict[str, typing.Any]:
        owner = {"vllm": "vllm", "oragon": "oragon", "kokoro": "kokoro"}.get(self.flavor, "organization")
        data = []
        for name in self.models:
            entry: typing.Dict[str, typing.Any] = {"id": name, "object": "model", "owned_by": owner}
            if self.flavor == "vllm" and "max_model_len" in self.extra:
                entry["max_model_len"] = self.extra["max_model_len"]
            data.append(entry)
        return {"object": "list", "data": data}

    def _handler(self) -> typing.Type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: typing.Any) -> None:  # quiet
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

            def do_GET(self) -> None:
                path, flavor = self.path, fake.flavor
                if path == "/v1/models" or (path == "/engines/v1/models" and flavor == "docker"):
                    return self._json(200, fake._models_body())
                if flavor == "ollama" and path == "/api/version":
                    return self._json(200, {"version": "0.40.19"})
                if flavor == "ollama" and path == "/api/ps":
                    return self._json(200, {"models": fake.extra.get("loaded", [])})
                if flavor == "llamacpp" and path == "/props":
                    return self._json(200, {"default_generation_settings": {"n_ctx": fake.extra.get("n_ctx", 4096)}})
                if flavor == "kokoro" and path == "/v1/audio/voices":
                    return self._json(200, {"voices": [{"id": "af_heart", "name": "af_heart"}, "am_adam"],
                                            "default_voice": "af_heart"})
                if flavor == "vllm" and path == "/version":
                    return self._json(200, {"version": "0.11.0"})
                if flavor == "lmstudio" and path.startswith("/api/v0/models"):
                    if path == "/api/v0/models":
                        return self._json(200, {"data": [{"id": m, "type": "llm"} for m in fake.models]})
                    return self._json(200, {"id": fake.models[0], "type": "llm", "max_context_length": fake.extra.get("context", 4096)})
                return self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                if self.path == "/api/show" and fake.flavor == "ollama":
                    return self._json(200, {"capabilities": fake.extra.get("capabilities", ["completion", "tools"]), "model_info": {}})
                if self.path.endswith("/audio/transcriptions"):
                    fake.files.append({"headers": dict(self.headers), "size": len(raw)})
                    return self._json(200, {"text": " hello world ", "duration": 1.5, "segments": [{"start": 0.0, "end": 1.5, "text": "hello world"}]})
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                with fake._lock:
                    fake.requests.append({"path": self.path, "body": body})
                if self.path.endswith("/audio/speech"):
                    if not fake.extra.get("speech"):
                        return self._json(404, {"error": "not found"})
                    with fake._lock:
                        script = fake.replies.pop(0) if fake.replies else None
                    if script is not None and "status" in script:
                        return self._json(script["status"], script["body"], script["headers"])
                    kind = body.get("response_format")
                    if kind == "pcm":
                        data = SPEECH_SAMPLES
                    elif kind == "wav":
                        data = bytearray(wav_bytes(SPEECH_SAMPLES, fake.extra.get("speech_rate", 24000)))
                        data[4:8] = data[40:44] = b"\xff\xff\xff\xff"  # streamed: size unknown
                        data = bytes(data)
                    else:
                        data = b"ID3-not-really-mp3"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    for at in range(0, len(data), 5):  # odd pieces: samples split across them
                        self.wfile.write(data[at:at + 5])
                        self.wfile.flush()
                    return None
                if self.path.endswith("/embeddings"):
                    texts = body.get("input") or []
                    data = [{"index": i, "embedding": [float(len(t)), 1.0, float(i)]} for i, t in enumerate(texts)]
                    return self._json(200, {"data": data})
                if self.path.endswith("/rerank"):
                    if not fake.extra.get("rerank"):
                        return self._json(404, {"error": "not found"})
                    docs = body.get("documents") or []
                    results = [{"index": i, "relevance_score": 1.0 / (i + 1)} for i in reversed(range(len(docs)))]
                    return self._json(200, {"results": results})
                if fake.delay:
                    time.sleep(fake.delay)
                if fake.extra.get("strict_models") and body.get("model") not in fake.models:
                    return self._json(404, {"error": {"message": f"model '{body.get('model')}' not found"}})
                with fake._lock:
                    script = fake.replies.pop(0) if fake.replies else {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
                if "status" in script:
                    return self._json(script["status"], script["body"], script["headers"])
                if "stream" in script:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in script["stream"]:
                        event = {"id": "s1", "object": "chat.completion.chunk", "created": 1, "model": body.get("model"),
                                 "choices": [{"index": 0, "delta": chunk, "finish_reason": chunk.pop("finish_reason", None)}]}
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    if script.get("usage"):
                        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': script['usage']})}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return None
                return self._json(200, {
                    "id": script.get("id", "chatcmpl-1"), "object": "chat.completion", "created": 1, "model": body.get("model"),
                    "choices": [{"index": 0, "message": script["message"], "finish_reason": script["finish_reason"]}],
                    "usage": script["usage"],
                })

        return Handler
