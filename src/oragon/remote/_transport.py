"""One HTTP connection to a model server, shared by chat, audio and embeddings.

Finds the server on first use (so constructing a client never blocks), keeps
one connection pool, caps how many calls run at once, retries a busy server
with backoff, and turns every server's way of failing into the SDK's typed
errors, each saying whether a retry can help.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import typing

import httpx

from .._logging import logger as _root_logger
from ..local.errors import (
    ContextOverflowError,
    EngineBusyError,
    EngineTimeoutError,
    EngineUnauthorizedError,
    FeatureUnsupportedError,
    LocalEngineError,
    MalformedRequestError,
    ModelNotFoundError,
    RateLimitedError,
    ServerError,
    ServerNotRunningError,
)
from ..runtimes import Server, resolve
from ..runtimes._discover import _headers as auth_headers
from . import _network

log = _root_logger.getChild("remote")

_RETRIES = 3
_BACKOFF_CAP = 10.0

_CONTEXT = re.compile(
    r"context (?:length|window|size)|maximum context|too many tokens|prompt is too long|"
    r"input is too long|exceeds the (?:model|maximum)|max_model_len|longer than the maximum",
    re.I,
)
_NO_MODEL = re.compile(r"model ['\"]?[^'\"]*['\"]? (?:not found|does not exist)|no such model|model not found", re.I)
_NO_TOOLS = re.compile(r"does not support tools|tool(?:s| calling| choice)? (?:is |are )?not supported|auto-tool-choice", re.I)
_NO_FORMAT = re.compile(r"response_format|json_schema|guided|structured output", re.I)


def _message(reply: httpx.Response) -> str:
    try:
        body = reply.json()
    except ValueError:
        return reply.text.strip()[:500] or f"HTTP {reply.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        for key in ("error", "detail", "message"):
            if isinstance(body.get(key), str):
                return body[key]
    return json.dumps(body)[:500]


def _retry_after(reply: httpx.Response) -> typing.Optional[float]:
    value = reply.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def error_for_reply(reply: httpx.Response, server: typing.Optional[Server], model: typing.Optional[str]) -> LocalEngineError:
    """The typed error for a failed reply."""
    status, text = reply.status_code, _message(reply)
    where = server.name if server is not None else "the server"
    error: LocalEngineError
    if status in (503, 529):  # 529: Anthropic's "overloaded"
        error = EngineBusyError(body=f"{where} is busy: {text}")
    elif status == 429:
        error = RateLimitedError(body=f"{where} is limiting requests: {text}")
    elif status in (401, 403):
        error = EngineUnauthorizedError(body=f"{where} refused the request ({status}): {text}. Check api_key")
    elif _CONTEXT.search(text):
        error = ContextOverflowError(body=f"the request is longer than {where} accepts for this model: {text}")
    elif status == 404 or _NO_MODEL.search(text):
        hint = ""
        if server is not None and server.runtime == "ollama" and model:
            hint = f". Pull it first: `ollama pull {model}`"
        elif server is not None and server.models:
            hint = ". Models it lists: " + ", ".join(server.models[:8])
        error = ModelNotFoundError(body=f"{where} has no model {model!r}{hint}" if model else text)
    elif _NO_TOOLS.search(text):
        error = FeatureUnsupportedError(body=f"{where} cannot use tools with this model: {text}")
    elif status in (400, 422) and _NO_FORMAT.search(text):
        error = FeatureUnsupportedError(body=f"{where} does not accept this response format: {text}")
    elif status >= 500:
        error = ServerError(body=f"{where} failed ({status}): {text}")
        error.retryable = True  # type: ignore[misc]
    else:
        error = MalformedRequestError(body=f"{where} rejected the request ({status}): {text}")
    error.status_code = status
    error.retry_after = _retry_after(reply)
    return error


def _timed_out(where: str, exc: Exception) -> EngineTimeoutError:
    """A server that did not answer in time. Retryable: nothing about the
    request was wrong, and a chat request changes nothing on the server, so
    the caller may ask again. Not retried here: a slow server asked again at
    once is slower still."""
    error = EngineTimeoutError(body=f"{where} did not answer in time: {exc}")
    error.retryable = True  # type: ignore[misc]
    return error


def _retryable(error: LocalEngineError) -> bool:
    # A rate limit is not waited out silently: a limit nobody notices they
    # hit is one they cannot plan for (the same rule as the engine's).
    return isinstance(error, (EngineBusyError, ServerError)) and bool(error.retryable)


class Transport:
    """The HTTP side of a remote client. Thread-safe."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: typing.Optional[str] = None,
        timeout: typing.Optional[float] = None,
        connect_timeout: float = 5.0,
        max_concurrency: typing.Optional[int] = None,
        retries: int = _RETRIES,
        httpx_client: typing.Optional[httpx.Client] = None,
    ):
        self._target = base_url
        self._api_key = api_key
        self._server: typing.Optional[Server] = None
        self._resolve_lock = threading.Lock()
        self._retries = max(0, retries)
        self._slots = threading.BoundedSemaphore(max_concurrency) if max_concurrency else None
        connections = max_concurrency or 64
        self._owns_client = httpx_client is None
        self._client = httpx_client or httpx.Client(
            # Generation on a CPU can take minutes; a connection that never
            # opens is known in seconds.
            timeout=httpx.Timeout(timeout if timeout is not None else 600.0, connect=connect_timeout),
            limits=httpx.Limits(max_connections=connections, max_keepalive_connections=max(1, connections // 4)),
            follow_redirects=True,
        )

    @property
    def server(self) -> Server:
        """The server, found on first use."""
        if self._server is None:
            with self._resolve_lock:
                if self._server is None:
                    self._server = resolve(self._target, self._api_key)
                    _network.check_plain_http(self._server.root)
        return self._server

    def _url(self, path: str) -> str:
        if path.startswith("http"):
            return path
        if path.startswith("@"):  # a native route, relative to the server root
            return self.server.root + path[1:]
        return self.server.base_url.rstrip("/") + path

    def _headers(self) -> typing.Dict[str, str]:
        return auth_headers(self._api_key, self.server.profile.api_style)

    def _send(self, method: str, path: str, model: typing.Optional[str], **kwargs: typing.Any) -> httpx.Response:
        attempt = 0
        while True:
            try:
                if self._slots is not None:
                    self._slots.acquire()
                try:
                    reply = self._client.request(method, self._url(path), headers=self._headers(), **kwargs)
                finally:
                    if self._slots is not None:
                        self._slots.release()
            except httpx.ConnectError as exc:
                raise ServerNotRunningError(
                    body=f"could not connect to {self.server.base_url}: {exc}. Is the server running?"
                ) from exc
            except httpx.TimeoutException as exc:
                raise _timed_out(self.server.name, exc) from exc
            if reply.status_code < 400:
                return reply
            error = error_for_reply(reply, self._server, model)
            if not _retryable(error) or attempt >= self._retries:
                raise error
            attempt += 1
            pause = error.retry_after if error.retry_after is not None else 0.25 * (2 ** attempt)
            time.sleep(min(_BACKOFF_CAP, pause) * (0.5 + random.random()))
            log.debug("%s was busy; retry %d of %d", self.server.name, attempt, self._retries)

    def post_json(self, path: str, payload: typing.Any, model: typing.Optional[str] = None) -> typing.Any:
        reply = self._send("POST", path, model, json=payload)
        try:
            return reply.json()
        except ValueError as exc:
            raise ServerError(body=f"{self.server.name} answered with something that is not JSON") from exc

    def get_json(self, path: str) -> typing.Any:
        try:
            return self._send("GET", path, None).json()
        except ValueError as exc:
            raise ServerError(body=f"{self.server.name} answered with something that is not JSON") from exc

    def post_files(self, path: str, data: typing.Dict[str, typing.Any], files: typing.Any, model: typing.Optional[str] = None) -> httpx.Response:
        return self._send("POST", path, model, data=data, files=files)

    def stream_events(
        self, path: str, payload: typing.Any, model: typing.Optional[str] = None
    ) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        """Server-sent events, parsed. A busy server is retried before the
        first event only: after that, text has been handed over."""
        attempt = 0
        sent = False
        while True:
            if self._slots is not None:
                self._slots.acquire()
            try:
                try:
                    with self._client.stream("POST", self._url(path), json=payload, headers=self._headers()) as reply:
                        if reply.status_code >= 400:
                            reply.read()
                            raise error_for_reply(reply, self._server, model)
                        for line in reply.iter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                return
                            try:
                                event = json.loads(data)
                            except ValueError:
                                continue
                            if isinstance(event, dict):
                                if isinstance(event.get("error"), (dict, str)):
                                    message = event["error"]["message"] if isinstance(event["error"], dict) else event["error"]
                                    raise ServerError(body=f"{self.server.name} failed while streaming: {message}")
                                sent = True
                                yield event
                        return
                except httpx.ConnectError as exc:
                    raise ServerNotRunningError(
                        body=f"could not connect to {self.server.base_url}: {exc}. Is the server running?"
                    ) from exc
                except httpx.TimeoutException as exc:
                    raise _timed_out(self.server.name, exc) from exc
            except LocalEngineError as error:
                if sent or not _retryable(error) or attempt >= self._retries:
                    raise
                attempt += 1
                pause = error.retry_after if error.retry_after is not None else 0.25 * (2 ** attempt)
                time.sleep(min(_BACKOFF_CAP, pause) * (0.5 + random.random()))
            finally:
                if self._slots is not None:
                    self._slots.release()

    def stream_bytes(
        self, path: str, payload: typing.Any, model: typing.Optional[str] = None
    ) -> typing.Iterator[bytes]:
        """A binary reply (audio), piece by piece as it arrives. A busy
        server is retried before the first piece only."""
        attempt = 0
        sent = False
        while True:
            if self._slots is not None:
                self._slots.acquire()
            try:
                try:
                    with self._client.stream("POST", self._url(path), json=payload, headers=self._headers()) as reply:
                        if reply.status_code >= 400:
                            reply.read()
                            raise error_for_reply(reply, self._server, model)
                        for piece in reply.iter_bytes():
                            if piece:
                                sent = True
                                yield piece
                        return
                except httpx.ConnectError as exc:
                    raise ServerNotRunningError(
                        body=f"could not connect to {self.server.base_url}: {exc}. Is the server running?"
                    ) from exc
                except httpx.TimeoutException as exc:
                    raise _timed_out(self.server.name, exc) from exc
            except LocalEngineError as error:
                if sent or not _retryable(error) or attempt >= self._retries:
                    raise
                attempt += 1
                pause = error.retry_after if error.retry_after is not None else 0.25 * (2 ** attempt)
                time.sleep(min(_BACKOFF_CAP, pause) * (0.5 + random.random()))
            finally:
                if self._slots is not None:
                    self._slots.release()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
