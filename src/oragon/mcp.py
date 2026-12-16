"""MCP servers as tools for `client.chat.act`.

An MCP (Model Context Protocol) server offers tools: read files, query a
database, search a ticket system. Pass one to `act()` next to your own
functions and the model can call its tools too:

    from oragon import Oragon, MCPServer

    files = MCPServer.stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp")
    tickets = MCPServer.http("http://localhost:8000/mcp", headers={"Authorization": "Bearer ..."})

    with files, tickets:
        answer = client.chat.act(
            messages="Which notes in /tmp mention the outage?",
            tools=[my_function, files, tickets],
        )

Works the same with Oragon's engine and with any OpenAI-compatible server.

- `MCPServer.stdio(command, *args)` starts the server as a program on this
  machine and talks to it over its standard input and output.
- `MCPServer.http(url)` talks to a server already running at a URL
  (the "Streamable HTTP" transport).

The connection opens on first use and stays open until `close()` (or the end
of a `with` block, or the end of the program), so one server can serve many
`act()` calls. Its tool list is read once and kept; `tools(refresh=True)`
reads it again.

Tool names: each tool keeps the name its server gives it. Only when two
sources offer the same name (two servers, or a server and one of your
functions) is the server's tool renamed to `<server name>__<tool name>`, for
example `files__read_file`; your functions always keep their names. Give
servers distinct names with `name=` when two of them would otherwise clash.

Only the tools of the servers you pass are offered to the model, and
`allowed_tools=` narrows a server to the tools you name, for example only the
read-only ones of a filesystem server.

A tool that reports a failure raises `MCPToolError`; inside `act()` the model
receives that error as the tool's result, so it can retry or explain. A
server that cannot be started, reached or understood raises `MCPError`.
"""

import itertools
import json
import os
import re
import shutil
import subprocess
import threading
import time
import typing
import weakref
from collections import deque
from urllib.parse import urlparse

from ._logging import logger as _root_logger
from ._version import __version__
from .local.errors import MCPError, MCPToolError

log = _root_logger.getChild("mcp")

# The protocol revision this client speaks. The server answers with the one it
# will use; both sides then keep to that.
_PROTOCOL_VERSION = "2025-06-18"

_DEFAULT_TIMEOUT = 60.0
# Pages of tools/list followed before giving up on a server that never stops.
_MAX_PAGES = 100
# Lines of a stdio server's stderr kept to explain a crash.
_STDERR_TAIL = 8
# Tool names a chat server accepts: letters, digits, _ and -, at most 64.
_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_NAME = 64


def _safe_name(text: str, fallback: str = "mcp") -> str:
    cleaned = _NAME_UNSAFE.sub("_", text).strip("_")[:_MAX_NAME]
    return cleaned or fallback


def _short(value: typing.Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _SessionExpired(Exception):
    """The HTTP server forgot this session; initialize again."""


# -- JSON-RPC helpers --------------------------------------------------------


def _answer_server_request(message: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """Reply to a request the server sent us. This client offers no
    capabilities, so only `ping` is answered; anything else is declined."""
    if message.get("method") == "ping":
        return {"jsonrpc": "2.0", "id": message.get("id"), "result": {}}
    return {
        "jsonrpc": "2.0",
        "id": message.get("id"),
        "error": {"code": -32601, "message": "method not supported by this client"},
    }


def _result_of(
    server: str, method: str, message: typing.Any
) -> typing.Dict[str, typing.Any]:
    """The `result` of one JSON-RPC response, or a typed error."""
    if not isinstance(message, dict):
        raise MCPError(f"MCP server {server!r} answered {method} with something that is not a JSON object")
    error = message.get("error")
    if error is not None:
        if isinstance(error, dict):
            text = error.get("message")
            code = error.get("code")
            text = text if isinstance(text, str) and text else "no message"
            suffix = f" (code {code})" if isinstance(code, int) else ""
            raise MCPError(f"MCP server {server!r} refused {method}: {_short(text)}{suffix}")
        raise MCPError(f"MCP server {server!r} refused {method}: {_short(error)}")
    result = message.get("result")
    if not isinstance(result, dict):
        raise MCPError(f"MCP server {server!r} answered {method} without a result object")
    return result


# -- transports ----------------------------------------------------------------


class _Transport:
    label: str = "mcp"

    def request(self, method: str, params: typing.Dict[str, typing.Any], timeout: float) -> typing.Any:
        raise NotImplementedError

    def notify(self, method: str, params: typing.Optional[typing.Dict[str, typing.Any]] = None) -> None:
        raise NotImplementedError

    def set_protocol_version(self, version: str) -> None:
        pass

    def reset(self) -> None:
        pass

    def close(self) -> None:
        raise NotImplementedError

    def on_notification(self, callback: typing.Callable[[str], None]) -> None:
        # Held weakly: the transport must not keep its MCPServer alive, so a
        # server nobody holds any more is cleaned up (see MCPServer.__init__).
        self._notification_callback = weakref.WeakMethod(callback)  # type: ignore[arg-type]

    def _notified(self, message: typing.Dict[str, typing.Any]) -> None:
        method = message.get("method")
        ref = getattr(self, "_notification_callback", None)
        callback = ref() if ref is not None else None
        if isinstance(method, str) and callback is not None:
            callback(method)


class _Pending:
    __slots__ = ("event", "message")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.message: typing.Any = None


class _StdioTransport(_Transport):
    """Newline-delimited JSON-RPC over a child process's stdin and stdout."""

    def __init__(
        self,
        command: str,
        args: typing.Sequence[str],
        env: typing.Optional[typing.Mapping[str, str]],
        cwd: typing.Optional[str],
        label: str,
    ) -> None:
        self.command = command
        self.args = list(args)
        self.env = dict(env) if env else None
        self.cwd = cwd
        self.label = label
        self._proc: typing.Optional[subprocess.Popen] = None
        self._ids = itertools.count(1)
        self._pending: typing.Dict[int, _Pending] = {}
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stderr_tail: typing.Deque[str] = deque(maxlen=_STDERR_TAIL)
        self._threads: typing.List[threading.Thread] = []
        self._dead: typing.Optional[str] = None
        self._closed = False

    # -- lifecycle

    def start(self) -> None:
        with self._lock:
            if self._closed:
                raise MCPError(f"MCP server {self.label!r} was closed; create a new MCPServer to use it again")
            if self._proc is not None:
                return
            executable = shutil.which(self.command) or self.command
            env = {**os.environ, **self.env} if self.env else None
            try:
                proc = subprocess.Popen(
                    [executable, *self.args],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    cwd=self.cwd,
                )
            except (OSError, ValueError) as exc:
                raise MCPError(
                    f"Could not start MCP server {self.label!r} ({self.command}): {exc}. "
                    "Check the command is installed and on PATH."
                ) from None
            self._proc = proc
            log.debug("started MCP server %s (pid %s)", self.label, proc.pid)
            for target, name in ((self._read_stdout, "out"), (self._read_stderr, "err")):
                thread = threading.Thread(
                    target=target, args=(proc,), name=f"oragon-mcp-{name}", daemon=True
                )
                thread.start()
                self._threads.append(thread)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
        if proc is None:
            return
        # Closing stdin is how a stdio server is asked to stop; a server that
        # does not is terminated, then killed.
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        for stop in (None, proc.terminate, proc.kill):
            if stop is not None:
                try:
                    stop()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
                break
            except subprocess.TimeoutExpired:
                continue
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=1.0)
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        self._fail_all(f"MCP server {self.label!r} was closed")
        log.debug("closed MCP server %s", self.label)

    # -- reading

    def _read_stdout(self, proc: subprocess.Popen) -> None:
        stream = proc.stdout
        assert stream is not None
        try:
            for raw in iter(stream.readline, b""):
                line = raw.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    log.debug("%s: ignoring a line that is not JSON", self.label)
                    continue
                for item in message if isinstance(message, list) else [message]:
                    self._dispatch(item)
        except (OSError, ValueError):
            pass
        # End of output: the server has exited (or closed its stdout).
        for thread in self._threads[1:]:
            thread.join(timeout=0.5)
        reason = self._why_stopped(proc)
        with self._lock:
            closing = self._closed
        if closing:
            return
        log.debug("%s", reason)
        self._fail_all(reason)

    def _why_stopped(self, proc: subprocess.Popen) -> str:
        code = None
        try:
            code = proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        reason = f"MCP server {self.label!r} stopped"
        if code is not None:
            reason += f" (exit code {code})"
        tail = " | ".join(self._stderr_tail)
        if tail:
            reason += f"; it last said: {_short(tail, 500)}"
        return reason

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        stream = proc.stderr
        assert stream is not None
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
                    log.debug("%s: %s", self.label, line)
        except (OSError, ValueError):
            pass

    def _dispatch(self, message: typing.Any) -> None:
        if not isinstance(message, dict):
            log.debug("%s: ignoring a message that is not a JSON object", self.label)
            return
        if "method" in message:
            if "id" in message:
                try:
                    self._write(_answer_server_request(message))
                except MCPError:
                    pass
            else:
                self._notified(message)
            return
        request_id = message.get("id")
        with self._lock:
            pending = self._pending.pop(request_id, None) if isinstance(request_id, int) else None
        if pending is None:
            log.debug("%s: ignoring an answer to no open request", self.label)
            return
        pending.message = message
        pending.event.set()

    def _fail_all(self, reason: str) -> None:
        with self._lock:
            self._dead = self._dead or reason
            pending, self._pending = list(self._pending.values()), {}
        for item in pending:
            item.event.set()

    # -- writing

    def _write(self, message: typing.Dict[str, typing.Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise MCPError(f"MCP server {self.label!r} is not running")
        data = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (OSError, ValueError):
                # The pipe can break before the reader has seen the exit:
                # say why it stopped, exit code included, either way.
                raise MCPError(self._dead or self._why_stopped(proc)) from None

    def request(self, method: str, params: typing.Dict[str, typing.Any], timeout: float) -> typing.Any:
        self.start()
        request_id = next(self._ids)
        pending = _Pending()
        with self._lock:
            if self._dead:
                raise MCPError(self._dead)
            self._pending[request_id] = pending
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        except MCPError:
            with self._lock:
                self._pending.pop(request_id, None)
            raise
        if not pending.event.wait(timeout):
            with self._lock:
                self._pending.pop(request_id, None)
            try:
                self._write({
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": request_id, "reason": "timed out"},
                })
            except MCPError:
                pass
            raise MCPError(
                f"MCP server {self.label!r} did not answer {method} within {timeout:g} s; "
                "raise timeout= if it needs longer"
            )
        if pending.message is None:
            raise MCPError(self._dead or f"MCP server {self.label!r} stopped")
        return pending.message

    def notify(self, method: str, params: typing.Optional[typing.Dict[str, typing.Any]] = None) -> None:
        self.start()
        message: typing.Dict[str, typing.Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._write(message)


class _HttpTransport(_Transport):
    """JSON-RPC over the Streamable HTTP transport: one POST per message, the
    answer as a JSON body or as a server-sent event stream."""

    def __init__(
        self, url: str, headers: typing.Optional[typing.Mapping[str, str]], label: str, timeout: float
    ) -> None:
        self.url = url
        self.headers = dict(headers or {})
        self.label = label
        self.timeout = timeout
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._client: typing.Any = None
        self._session_id: typing.Optional[str] = None
        self._protocol_version: typing.Optional[str] = None
        self._closed = False

    def _http(self) -> typing.Any:
        with self._lock:
            if self._closed:
                raise MCPError(f"MCP server {self.label!r} was closed; create a new MCPServer to use it again")
            if self._client is None:
                import httpx

                self._client = httpx.Client(timeout=self.timeout, headers=self.headers)
            return self._client

    def _headers(self) -> typing.Dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        with self._lock:
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id
            if self._protocol_version:
                headers["MCP-Protocol-Version"] = self._protocol_version
        return headers

    def set_protocol_version(self, version: str) -> None:
        with self._lock:
            self._protocol_version = version

    def reset(self) -> None:
        with self._lock:
            self._session_id = None
            self._protocol_version = None

    def _check_status(self, response: typing.Any, method: str, had_session: bool) -> None:
        status = response.status_code
        if status < 400:
            return
        if status == 404 and had_session:
            raise _SessionExpired()
        try:
            body = response.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - only for the message
            body = ""
        hint = ""
        if status in (401, 403):
            hint = "; check the credentials passed in headers="
        detail = f": {_short(body, 200)}" if body.strip() else ""
        raise MCPError(f"MCP server {self.label!r} answered {method} with HTTP {status}{detail}{hint}")

    def _send(
        self, message: typing.Dict[str, typing.Any], method: str, timeout: float
    ) -> typing.Any:
        """POST one message; the response object is returned open."""
        import httpx

        client = self._http()
        headers = self._headers()
        had_session = "Mcp-Session-Id" in headers
        try:
            request = client.build_request(
                "POST", self.url, content=json.dumps(message).encode("utf-8"), headers=headers,
                timeout=timeout,
            )
            response = client.send(request, stream=True)
        except httpx.TimeoutException:
            raise MCPError(
                f"MCP server {self.label!r} did not answer {method} within {timeout:g} s; "
                "raise timeout= if it needs longer"
            ) from None
        except httpx.HTTPError as exc:
            raise MCPError(f"Could not reach MCP server {self.label!r} at {self.url}: {_short(str(exc), 200)}") from None
        try:
            self._check_status(response, method, had_session)
        except BaseException:
            response.close()
            raise
        session = response.headers.get("mcp-session-id")
        if session:
            with self._lock:
                self._session_id = session
        return response

    def request(self, method: str, params: typing.Dict[str, typing.Any], timeout: float) -> typing.Any:
        import httpx

        request_id = next(self._ids)
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        deadline = time.monotonic() + timeout
        response = self._send(message, method, timeout)
        try:
            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind == "text/event-stream":
                found = self._from_events(response, request_id, method, deadline)
            else:
                body = response.read()
                try:
                    parsed = json.loads(body) if body.strip() else None
                except ValueError:
                    raise MCPError(f"MCP server {self.label!r} answered {method} with something that is not JSON") from None
                found = None
                for item in parsed if isinstance(parsed, list) else [parsed]:
                    if isinstance(item, dict) and item.get("id") == request_id and "method" not in item:
                        found = item
                        break
        except httpx.TimeoutException:
            raise MCPError(
                f"MCP server {self.label!r} did not answer {method} within {timeout:g} s; "
                "raise timeout= if it needs longer"
            ) from None
        except httpx.HTTPError as exc:
            raise MCPError(f"Lost the connection to MCP server {self.label!r}: {_short(str(exc), 200)}") from None
        finally:
            response.close()
        if found is None:
            raise MCPError(f"MCP server {self.label!r} sent no answer to {method}")
        return found

    def _from_events(
        self, response: typing.Any, request_id: int, method: str, deadline: float
    ) -> typing.Any:
        data: typing.List[str] = []

        def dispatch() -> typing.Any:
            if not data:
                return None
            text = "\n".join(data)
            data.clear()
            try:
                message = json.loads(text)
            except ValueError:
                log.debug("%s: ignoring an event that is not JSON", self.label)
                return None
            for item in message if isinstance(message, list) else [message]:
                if not isinstance(item, dict):
                    continue
                if "method" in item:
                    if "id" in item:
                        self._reply(_answer_server_request(item))
                    else:
                        self._notified(item)
                elif item.get("id") == request_id:
                    return item
            return None

        for line in response.iter_lines():
            if time.monotonic() > deadline:
                raise MCPError(
                    f"MCP server {self.label!r} did not answer {method} in time; "
                    "raise timeout= if it needs longer"
                )
            if not line:
                found = dispatch()
                if found is not None:
                    return found
                continue
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value[1:] if value.startswith(" ") else value)
        return dispatch()

    def _reply(self, message: typing.Dict[str, typing.Any]) -> None:
        try:
            self._send(message, "a reply", self.timeout).close()
        except (MCPError, _SessionExpired):
            pass

    def notify(self, method: str, params: typing.Optional[typing.Dict[str, typing.Any]] = None) -> None:
        message: typing.Dict[str, typing.Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message, method, self.timeout).close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            client, session = self._client, self._session_id
        if client is None:
            return
        if session:
            # Tell the server this session is over; it may not support it.
            try:
                client.delete(self.url, headers={"Mcp-Session-Id": session}, timeout=2.0)
            except Exception:  # noqa: BLE001 - best effort
                pass
        client.close()
        log.debug("closed MCP server %s", self.label)


def _close_quietly(transport: _Transport) -> None:
    try:
        transport.close()
    except Exception:  # noqa: BLE001 - cleanup at exit or collection
        pass


class MCPServer:
    """One MCP server, whose tools `client.chat.act` can call.

    Make one with `MCPServer.stdio(...)` or `MCPServer.http(...)`, then pass
    it in `tools=` next to your functions. It connects on first use; close it
    with `close()` or a `with` block. It is safe to use from several threads.
    """

    def __init__(
        self,
        _transport: _Transport,
        *,
        name: typing.Optional[str],
        fallback_name: str,
        timeout: float,
        allowed_tools: typing.Optional[typing.Iterable[str]],
    ) -> None:
        if not isinstance(_transport, _Transport):
            raise TypeError("make an MCPServer with MCPServer.stdio(...) or MCPServer.http(...)")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise TypeError("name= must be a non-empty string")
        if isinstance(allowed_tools, str):
            raise TypeError("allowed_tools= takes a list of tool names, not one string")
        self._transport = _transport
        self._given_name = name
        self._reported_name: typing.Optional[str] = None
        self._fallback_name = fallback_name
        self._timeout = float(timeout)
        self._allowed = frozenset(allowed_tools) if allowed_tools is not None else None
        # `_lock` guards connecting; `_tools_lock` only the cached list, so a
        # notification that arrives mid-connect never waits on the connect.
        self._lock = threading.Lock()
        self._tools_lock = threading.Lock()
        self._ready = False
        self._tools: typing.Optional[typing.List[typing.Dict[str, typing.Any]]] = None
        _transport.on_notification(self._on_notification)
        # Closed by close(), when this object is collected, or at exit,
        # whichever comes first, so no stdio server outlives its program.
        self._finalizer = weakref.finalize(self, _close_quietly, _transport)

    # -- constructors

    @classmethod
    def stdio(
        cls,
        command: str,
        *args: str,
        env: typing.Optional[typing.Mapping[str, str]] = None,
        cwd: typing.Optional[str] = None,
        name: typing.Optional[str] = None,
        timeout: float = _DEFAULT_TIMEOUT,
        allowed_tools: typing.Optional[typing.Iterable[str]] = None,
    ) -> "MCPServer":
        """A server run as a program on this machine.

        `command` and `args` start it, for example
        `MCPServer.stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp")`
        or `MCPServer.stdio("python", "my_server.py")`. `env` adds
        environment variables to this program's own; `cwd` is the folder it
        starts in. `name` is used to tell its tools apart from another
        source's tools of the same name (default: the name the server
        reports). `timeout` is how many seconds one request may take
        (the first can include the server's own start). `allowed_tools`
        offers only the tools named.

        The program starts on first use and is stopped by `close()`, at the
        end of a `with` block, or when this program exits.
        """
        if not isinstance(command, str) or not command:
            raise TypeError("command must be a non-empty string, such as 'npx' or 'python'")
        if not all(isinstance(a, str) for a in args):
            raise TypeError("each argument must be a string")
        if env is not None and not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise TypeError("env= must map strings to strings")
        fallback = _safe_name(os.path.splitext(os.path.basename(command))[0])
        label = name or fallback
        transport = _StdioTransport(command, args, env, cwd, label)
        return cls(transport, name=name, fallback_name=fallback, timeout=timeout, allowed_tools=allowed_tools)

    @classmethod
    def http(
        cls,
        url: str,
        headers: typing.Optional[typing.Mapping[str, str]] = None,
        *,
        name: typing.Optional[str] = None,
        timeout: float = _DEFAULT_TIMEOUT,
        allowed_tools: typing.Optional[typing.Iterable[str]] = None,
    ) -> "MCPServer":
        """A server running at a URL, such as `http://localhost:8000/mcp`.

        `headers` are sent with every request, for example
        `{"Authorization": "Bearer <token>"}`. `name`, `timeout` and
        `allowed_tools` are as for `MCPServer.stdio`.
        """
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise TypeError("url must start with http:// or https://")
        host = urlparse(url).hostname or "mcp"
        fallback = _safe_name(host.split(".")[0] if not host.replace(".", "").isdigit() else host)
        label = name or url
        transport = _HttpTransport(url, headers, label, float(timeout))
        return cls(transport, name=name, fallback_name=fallback, timeout=timeout, allowed_tools=allowed_tools)

    # -- identity

    @property
    def name(self) -> str:
        """The name given with `name=`, else the name the server reports
        about itself once connected, else one taken from the command or URL."""
        return self._given_name or self._reported_name or self._fallback_name

    def __repr__(self) -> str:
        return f"MCPServer({self.name!r})"

    # -- protocol

    def _connect(self) -> None:
        with self._lock:
            if self._ready:
                return
            transport = self._transport
            result = _result_of(self.name, "initialize", transport.request(
                "initialize",
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "oragon", "version": __version__},
                },
                self._timeout,
            ))
            version = result.get("protocolVersion")
            if not isinstance(version, str) or not version:
                raise MCPError(f"MCP server {self.name!r} did not say which protocol version it speaks")
            info = result.get("serverInfo")
            if isinstance(info, dict):
                reported = info.get("name")
                if isinstance(reported, str) and reported.strip():
                    self._reported_name = _safe_name(reported)
            if not self._given_name:
                self._transport.label = self.name
            transport.set_protocol_version(version)
            transport.notify("notifications/initialized")
            self._ready = True
            log.debug("connected to MCP server %s (protocol %s)", self.name, version)

    def _request(self, method: str, params: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
        for attempt in (1, 2):
            self._connect()
            try:
                return _result_of(self.name, method, self._transport.request(method, params, self._timeout))
            except _SessionExpired:
                if attempt == 2:
                    raise MCPError(f"MCP server {self.name!r} keeps ending the session") from None
                # The server forgot this session (it restarted, say): start
                # a new one and ask again.
                log.debug("MCP server %s ended the session; connecting again", self.name)
                with self._lock:
                    self._ready = False
                    self._transport.reset()
        raise AssertionError("unreachable")

    def _on_notification(self, method: str) -> None:
        if method == "notifications/tools/list_changed":
            with self._tools_lock:
                self._tools = None

    # -- public

    def tools(self, refresh: bool = False) -> typing.List[typing.Dict[str, typing.Any]]:
        """The tools this server offers, each a dict with `name`,
        `description` and `inputSchema`. Read once and kept; pass
        `refresh=True` to read the list again."""
        with self._tools_lock:
            cached = None if refresh else self._tools
        if cached is not None:
            return [dict(t) for t in cached]
        found: typing.List[typing.Dict[str, typing.Any]] = []
        seen_names: typing.Set[str] = set()
        cursor: typing.Optional[str] = None
        seen_cursors: typing.Set[str] = set()
        for _ in range(_MAX_PAGES):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            entries = result.get("tools")
            if not isinstance(entries, list):
                raise MCPError(f"MCP server {self.name!r} sent a tool list that is not a list")
            for entry in entries:
                tool = self._read_tool(entry)
                if tool["name"] in seen_names:
                    raise MCPError(f"MCP server {self.name!r} lists two tools named {tool['name']!r}")
                seen_names.add(tool["name"])
                if self._allowed is None or tool["name"] in self._allowed:
                    found.append(tool)
            cursor = result.get("nextCursor")
            if cursor is None or cursor == "":
                break
            if not isinstance(cursor, str):
                raise MCPError(f"MCP server {self.name!r} sent a page marker that is not a string")
            if cursor in seen_cursors:
                raise MCPError(f"MCP server {self.name!r} sent the same page of tools twice")
            seen_cursors.add(cursor)
        else:
            raise MCPError(f"MCP server {self.name!r} sent more than {_MAX_PAGES} pages of tools")
        with self._tools_lock:
            self._tools = found
        return [dict(t) for t in found]

    def _read_tool(self, entry: typing.Any) -> typing.Dict[str, typing.Any]:
        if not isinstance(entry, dict):
            raise MCPError(f"MCP server {self.name!r} sent a tool that is not a JSON object")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise MCPError(f"MCP server {self.name!r} sent a tool without a name")
        description = entry.get("description")
        if description is None:
            description = entry.get("title")
        if description is not None and not isinstance(description, str):
            raise MCPError(f"MCP server {self.name!r} sent a description for {name!r} that is not text")
        schema = entry.get("inputSchema")
        if schema is None:
            schema = {"type": "object", "properties": {}}
        elif not isinstance(schema, dict):
            raise MCPError(f"MCP server {self.name!r} sent an input schema for {name!r} that is not a JSON object")
        return {"name": name, "description": description or "", "inputSchema": schema}

    def call(self, name: str, arguments: typing.Optional[typing.Mapping[str, typing.Any]] = None) -> str:
        """Run one of this server's tools and return its result as text.

        Text parts of the result are joined with new lines; a part that is
        not text appears as a short placeholder such as `[image]`. Raises
        `MCPToolError` when the tool reports a failure, and `MCPError` when
        the server cannot be reached or understood.
        """
        if not isinstance(name, str) or not name:
            raise TypeError("name must be the tool's name")
        if arguments is not None and not isinstance(arguments, typing.Mapping):
            raise TypeError("arguments must be a dict")
        if self._allowed is not None and name not in self._allowed:
            raise MCPError(f"Tool {name!r} of MCP server {self.name!r} is not in allowed_tools")
        started = time.monotonic()
        result = self._request("tools/call", {"name": name, "arguments": dict(arguments or {})})
        log.debug("MCP tool %s.%s took %.0f ms", self.name, name, (time.monotonic() - started) * 1000.0)
        text = self._result_text(name, result)
        if result.get("isError") is True:
            raise MCPToolError(text or f"Tool {name!r} of MCP server {self.name!r} failed without saying why")
        return text

    def _result_text(self, tool: str, result: typing.Dict[str, typing.Any]) -> str:
        content = result.get("content")
        if content is None:
            content = []
        if not isinstance(content, list):
            raise MCPError(f"MCP server {self.name!r} sent a result for {tool!r} whose content is not a list")
        parts: typing.List[str] = []
        for item in content:
            if not isinstance(item, dict):
                raise MCPError(f"MCP server {self.name!r} sent a result part for {tool!r} that is not a JSON object")
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                if not isinstance(text, str):
                    raise MCPError(f"MCP server {self.name!r} sent a text part for {tool!r} without text")
                parts.append(text)
            elif kind == "resource":
                resource = item.get("resource")
                text = resource.get("text") if isinstance(resource, dict) else None
                if isinstance(text, str):
                    parts.append(text)
                else:
                    uri = resource.get("uri") if isinstance(resource, dict) else None
                    parts.append(f"[resource: {uri}]" if isinstance(uri, str) else "[resource]")
            elif kind == "resource_link":
                uri = item.get("uri")
                parts.append(f"[resource: {uri}]" if isinstance(uri, str) else "[resource]")
            elif isinstance(kind, str) and kind:
                parts.append(f"[{_safe_name(kind, 'content')}]")
            else:
                parts.append("[content]")
        if not parts and result.get("structuredContent") is not None:
            try:
                return json.dumps(result["structuredContent"])
            except (TypeError, ValueError):
                return ""
        return "\n".join(parts)

    def close(self) -> None:
        """Disconnect, and stop the server's program if this started one.
        Safe to call more than once."""
        self._finalizer.detach()
        self._transport.close()

    def __enter__(self) -> "MCPServer":
        return self

    def __exit__(self, *exc: typing.Any) -> None:
        self.close()

    # -- for act()

    def _act_tools(self) -> typing.List[typing.Tuple[str, str, typing.Dict[str, typing.Any]]]:
        """(name, description, parameters) per tool, names as listed."""
        return [(t["name"], t["description"], t["inputSchema"]) for t in self.tools()]

    def _act_callable(self, tool: str, exposed: str) -> typing.Callable[..., str]:
        def run(**arguments: typing.Any) -> str:
            return self.call(tool, arguments)

        run.__name__ = run.__qualname__ = exposed
        return run


__all__ = ["MCPServer", "MCPError", "MCPToolError"]
