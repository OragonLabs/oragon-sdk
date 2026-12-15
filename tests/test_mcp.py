"""MCP servers as tools: the protocol client and its place in `act()`.

The stdio tests run `mcp_stdio_server.py` (standard library only) as a real
child process; the HTTP tests run a small threaded server that answers like a
Streamable HTTP MCP server, with server-sent events. The `act()` tests use
`fake_openai_server.FakeServer` for the model. No network beyond 127.0.0.1.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import typing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import MCPServer, Oragon  # noqa: E402
from oragon.local.errors import LocalEngineError, MCPError, MCPToolError, error_for  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402

SCRIPT = str(Path(__file__).parent / "mcp_stdio_server.py")


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


def _stdio(*flags: str, **kw: typing.Any) -> MCPServer:
    return MCPServer.stdio(sys.executable, SCRIPT, *flags, **kw)


# -- stdio --------------------------------------------------------------------


def test_lists_tools_and_calls_them():
    with _stdio() as server:
        tools = server.tools()
        assert [t["name"] for t in tools] == ["echo", "add"]
        assert tools[1]["description"] == "Add two numbers."
        assert tools[1]["inputSchema"]["required"] == ["a", "b"]
        assert server.name == "fake-tools"  # as the server reports itself
        assert server.call("add", {"a": 2, "b": 3}) == "5"
        assert server.call("echo", {"text": "hi"}) == "hi"


def test_follows_pages_of_tools():
    with _stdio("--page-size", "1") as server:
        assert [t["name"] for t in server.tools()] == ["echo", "add"]


def test_lines_that_are_not_json_are_skipped():
    with _stdio("--noise") as server:
        assert server.call("echo", {"text": "still fine"}) == "still fine"


def test_non_text_parts_become_placeholders():
    with _stdio() as server:
        assert server.call("echo", {"text": "image"}) == "image\n[image]"


def test_a_tool_failure_is_a_typed_error():
    with _stdio() as server:
        with pytest.raises(MCPToolError) as caught:
            server.call("echo", {"text": "fail"})
    assert "echo refuses 'fail'" in str(caught.value)
    assert isinstance(caught.value, MCPError) and isinstance(caught.value, LocalEngineError)
    assert caught.value.error_code == "mcp_tool_error"
    assert error_for("mcp_failed", "x").__class__ is MCPError


def test_a_protocol_error_names_the_server():
    with _stdio(name="files") as server:
        with pytest.raises(MCPError, match="files.*unknown tool nope"):
            server.call("nope", {})


def test_a_crashed_server_is_a_typed_error_not_a_hang():
    server = _stdio()
    try:
        started = time.monotonic()
        with pytest.raises(MCPError) as caught:
            server.call("echo", {"text": "crash"})
        assert time.monotonic() - started < 10
        assert "exit code 3" in str(caught.value) and "dying on purpose" in str(caught.value)
        # And it stays an error, at once, afterwards.
        started = time.monotonic()
        with pytest.raises(MCPError):
            server.call("echo", {"text": "again"})
        assert time.monotonic() - started < 2
    finally:
        server.close()


def test_a_server_that_exits_at_start_is_a_typed_error():
    with _stdio("--exit-on-start") as server:
        with pytest.raises(MCPError, match="exit code 7"):
            server.tools()


def test_a_missing_command_is_a_typed_error():
    server = MCPServer.stdio("oragon-no-such-command-xyz")
    with pytest.raises(MCPError, match="Could not start"):
        server.tools()


def test_a_slow_tool_times_out():
    with _stdio(timeout=1.0) as server:
        server.tools()
        started = time.monotonic()
        with pytest.raises(MCPError, match="'fake-tools' did not answer tools/call within 1 s"):
            server.call("echo", {"text": "hang"})
        assert time.monotonic() - started < 5


def test_close_stops_the_program():
    server = _stdio()
    server.tools()
    proc = server._transport._proc
    server.close()
    assert proc.poll() is not None
    server.close()  # twice is fine
    with pytest.raises(MCPError, match="closed"):
        server.tools(refresh=True)


def test_calls_from_many_threads():
    with _stdio() as server:
        results: typing.List[str] = []
        lock = threading.Lock()

        def work(i: int) -> None:
            value = server.call("add", {"a": i, "b": 1})
            with lock:
                results.append(value)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results, key=int) == [str(i + 1) for i in range(20)]


def test_allowed_tools_narrows_what_is_offered():
    with _stdio(allowed_tools=["echo"]) as server:
        assert [t["name"] for t in server.tools()] == ["echo"]
        with pytest.raises(MCPError, match="allowed_tools"):
            server.call("add", {"a": 1, "b": 2})


# -- act() --------------------------------------------------------------------


@pytest.fixture
def model():
    fake = FakeServer()
    yield fake
    fake.close()


def _call(name: str, arguments: typing.Dict[str, typing.Any], call_id: str = "c1") -> typing.Dict[str, typing.Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _tool_results(model: FakeServer) -> typing.List[str]:
    return [m["content"] for m in model.requests[-1]["body"]["messages"] if m.get("role") == "tool"]


def test_act_runs_an_mcp_tool_end_to_end(model):
    model.reply(None, tool_calls=[_call("add", {"a": 2, "b": 3})])
    model.reply("2 + 3 is 5")
    with _stdio() as server:
        final = Oragon(base_url=model.root).chat.act(messages="what is 2+3?", tools=[server])
    assert final.choices[0].message.content == "2 + 3 is 5"
    offered = {t["function"]["name"]: t["function"] for t in model.requests[0]["body"]["tools"]}
    assert set(offered) == {"echo", "add"}
    assert offered["add"]["parameters"]["required"] == ["a", "b"]
    assert offered["add"]["description"] == "Add two numbers."
    assert _tool_results(model) == ["5"]


def test_act_hands_a_tool_failure_to_the_model(model):
    model.reply(None, tool_calls=[_call("echo", {"text": "fail"})])
    model.reply("it failed")
    with _stdio() as server:
        Oragon(base_url=model.root).chat.act(messages="go", tools=[server])
    (result,) = _tool_results(model)
    assert "MCPToolError" in result and "echo refuses 'fail'" in result


def test_act_mixes_functions_and_servers_and_renames_only_clashes(model):
    def echo(text: str) -> str:
        """My own echo."""
        return f"mine: {text}"

    model.reply(None, tool_calls=[_call("echo", {"text": "a"}, "c1"), _call("files__echo", {"text": "b"}, "c2")])
    model.reply("done")
    with _stdio(name="files") as server:
        Oragon(base_url=model.root).chat.act(messages="go", tools=[echo, server])
    names = [t["function"]["name"] for t in model.requests[0]["body"]["tools"]]
    assert names == ["echo", "files__echo", "add"]
    assert _tool_results(model) == ["mine: a", "b"]


def test_two_servers_sharing_names_are_prefixed(model):
    model.reply("nothing to do")
    with _stdio(name="one") as a, _stdio(name="two", allowed_tools=["add"]) as b:
        Oragon(base_url=model.root).chat.act(messages="go", tools=[a, b])
    names = [t["function"]["name"] for t in model.requests[0]["body"]["tools"]]
    assert names == ["echo", "one__add", "two__add"]


def test_two_servers_with_one_name_are_refused(model):
    with _stdio(name="same") as a, _stdio(name="same") as b:
        with pytest.raises(Exception, match="two tools named 'same__echo'.*name="):
            Oragon(base_url=model.root).chat.act(messages="go", tools=[a, b])


def test_act_still_refuses_what_is_not_a_tool(model):
    with pytest.raises(Exception, match="functions or MCPServer"):
        Oragon(base_url=model.root).chat.act(messages="go", tools=["echo"])


# -- Streamable HTTP ------------------------------------------------------------


class FakeHttpMCP:
    """An MCP server over Streamable HTTP: initialize answers with JSON and a
    session id; everything after needs that id and the protocol header, and is
    answered as server-sent events (with a ping request and a notification
    before the answer). `expire_once` answers one tools/call with 404, as a
    server that forgot the session does."""

    def __init__(self) -> None:
        self.seen: typing.List[typing.Dict[str, typing.Any]] = []
        self.deleted: typing.List[str] = []
        self.sessions = 0
        self.expire_once = False
        self.pongs = 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: typing.Any) -> None:
                pass

            def _send(self, status: int, body: bytes = b"", kind: str = "application/json",
                      headers: typing.Optional[typing.Dict[str, str]] = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_DELETE(self) -> None:
                fake.deleted.append(self.headers.get("Mcp-Session-Id") or "")
                self._send(200)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                message = json.loads(raw)
                fake.seen.append({"message": message, "headers": dict(self.headers)})
                if "text/event-stream" not in (self.headers.get("Accept") or ""):
                    return self._send(406)
                method, request_id = message.get("method"), message.get("id")
                if method == "initialize":
                    fake.sessions += 1
                    body = {"jsonrpc": "2.0", "id": request_id, "result": {
                        "protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                        "serverInfo": {"name": "web tools", "version": "1"}}}
                    return self._send(200, json.dumps(body).encode(), headers={"Mcp-Session-Id": f"s-{fake.sessions}"})
                if self.headers.get("Mcp-Session-Id") != f"s-{fake.sessions}":
                    return self._send(400, b'{"error": "missing session"}')
                if self.headers.get("MCP-Protocol-Version") != "2025-06-18":
                    return self._send(400, b'{"error": "missing protocol version"}')
                if method is None and request_id == "ping-1":
                    fake.pongs += 1
                    return self._send(202)
                if request_id is None:
                    return self._send(202)
                if method == "tools/call" and fake.expire_once:
                    fake.expire_once = False
                    fake.sessions += 1  # the old session is gone
                    return self._send(404)
                if method == "tools/list":
                    result: typing.Dict[str, typing.Any] = {"tools": [
                        {"name": "lookup", "description": "Look a word up.",
                         "inputSchema": {"type": "object", "properties": {"word": {"type": "string"}}}}]}
                elif method == "tools/call":
                    word = (message.get("params") or {}).get("arguments", {}).get("word")
                    result = {"content": [{"type": "text", "text": f"{word}: a star"}]}
                else:
                    return self._send(200, json.dumps({"jsonrpc": "2.0", "id": request_id,
                                                       "error": {"code": -32601, "message": "no"}}).encode())
                events = [
                    ": keep-alive",
                    "",
                    "data: " + json.dumps({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"}),
                    "",
                    "event: message",
                    "data: " + json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}),
                    "",
                    "id: 9",
                    "data: " + json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}),
                    "",
                    "",
                ]
                self._send(200, "\n".join(events).encode(), kind="text/event-stream")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def web():
    fake = FakeHttpMCP()
    yield fake
    fake.close()


def test_http_lists_and_calls_over_events(web):
    with MCPServer.http(web.url, headers={"Authorization": "Bearer t"}) as server:
        assert [t["name"] for t in server.tools()] == ["lookup"]
        assert server.call("lookup", {"word": "sun"}) == "sun: a star"
        assert server.name == "web_tools"
    first = web.seen[0]
    assert first["message"]["method"] == "initialize"
    assert first["headers"]["Authorization"] == "Bearer t"
    assert "MCP-Protocol-Version" not in first["headers"]
    assert web.seen[1]["message"]["method"] == "notifications/initialized"
    assert web.pongs == 2  # the server's pings were answered
    assert web.deleted == ["s-1"]  # the session was ended on close


def test_http_starts_a_new_session_when_the_server_forgets_one(web):
    with MCPServer.http(web.url) as server:
        server.tools()
        web.expire_once = True
        assert server.call("lookup", {"word": "moon"}) == "moon: a star"
    assert web.sessions == 3  # first, the one it forgot, and the new one


def test_http_nothing_listening_is_a_typed_error():
    server = MCPServer.http("http://127.0.0.1:9/mcp", timeout=2.0)
    with pytest.raises(MCPError, match="Could not reach"):
        server.tools()
    server.close()


def test_http_tool_in_act(web, model):
    model.reply(None, tool_calls=[_call("lookup", {"word": "sun"})])
    model.reply("The sun is a star.")
    with MCPServer.http(web.url) as server:
        final = Oragon(base_url=model.root).chat.act(messages="what is the sun?", tools=[server])
    assert final.choices[0].message.content == "The sun is a star."
    assert _tool_results(model) == ["sun: a star"]


# -- what the server sends, when it is wrong ------------------------------------


@pytest.mark.parametrize("tools_result", [
    {"tools": None},
    {"tools": "echo"},
    {"tools": [None]},
    {"tools": [{"name": 3}]},
    {"tools": [{"name": "x", "inputSchema": []}]},
    {"tools": [{"name": "x", "description": 5}]},
    {"tools": [], "nextCursor": 5},
])
def test_malformed_tool_lists_are_typed_errors(tools_result):
    server = _scripted_server({"tools/list": tools_result})
    with pytest.raises(MCPError):
        server.tools()


@pytest.mark.parametrize("call_result,expected", [
    ({"content": "text"}, MCPError),
    ({"content": [None]}, MCPError),
    ({"content": [{"type": "text", "text": 5}]}, MCPError),
    ({"content": [], "isError": True}, MCPToolError),
])
def test_malformed_call_results_are_typed_errors(call_result, expected):
    server = _scripted_server({"tools/call": call_result})
    with pytest.raises(expected):
        server.call("x", {})


@pytest.mark.parametrize("init_result", [None, [], {"protocolVersion": 3}, {}])
def test_malformed_initialize_is_a_typed_error(init_result):
    server = _scripted_server({"initialize": init_result})
    with pytest.raises(MCPError):
        server.tools()


def test_resource_parts_and_structured_content():
    server = _scripted_server({"tools/call": {"content": [
        {"type": "resource", "resource": {"uri": "file:///a", "text": "inline"}},
        {"type": "resource", "resource": {"uri": "file:///b", "blob": "AA=="}},
        {"type": "resource_link", "uri": "file:///c"},
        {"type": "audio"},
    ]}})
    assert server.call("x", {}) == "inline\n[resource: file:///b]\n[resource: file:///c]\n[audio]"
    server = _scripted_server({"tools/call": {"content": [], "structuredContent": {"n": 1}}})
    assert server.call("x", {}) == '{"n": 1}'


def _scripted_server(results: typing.Dict[str, typing.Any]) -> MCPServer:
    from oragon import mcp

    class Transport(mcp._Transport):
        label = "scripted"

        def request(self, method, params, timeout):
            if method == "initialize" and "initialize" not in results:
                return {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-06-18"}}
            return {"jsonrpc": "2.0", "id": 1, "result": results.get(method)}

        def notify(self, method, params=None):
            pass

        def close(self):
            pass

    return MCPServer(Transport(), name="scripted", fallback_name="scripted", timeout=5.0, allowed_tools=None)
