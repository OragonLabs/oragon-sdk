"""A tiny MCP server over stdio, standard library only, for tests/test_mcp.py.

Two tools: `echo(text)` and `add(a, b)`. Strict about the handshake: any
request before `initialize`, or `tools/*` before `notifications/initialized`,
is answered with a JSON-RPC error, so a client that skips a step fails.

Flags:
  --page-size N     list tools N per page (nextCursor pagination)
  --exit-on-start   exit with code 7 before reading anything
  --noise           write a non-JSON line to stdout before every answer

echo's special texts: "crash" exits with code 3, "hang" never answers,
"image" adds an image part, "fail" answers with isError.
"""

import json
import sys
import time

TOOLS = [
    {
        "name": "echo",
        "description": "Repeat the text back.",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
    {
        "name": "add",
        "description": "Add two numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    },
]


def send(message):
    if "--noise" in sys.argv:
        sys.stdout.write("not json at all\n")
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def error(request_id, code, text):
    send({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": text}})


def page_size():
    if "--page-size" in sys.argv:
        return int(sys.argv[sys.argv.index("--page-size") + 1])
    return len(TOOLS)


def call(request_id, params):
    name = params.get("name")
    args = params.get("arguments") or {}
    if name == "echo":
        text = args.get("text", "")
        if text == "crash":
            sys.stderr.write("fake server: dying on purpose\n")
            sys.stderr.flush()
            sys.exit(3)
        if text == "hang":
            time.sleep(60)
        if text == "fail":
            return send({"jsonrpc": "2.0", "id": request_id,
                         "result": {"content": [{"type": "text", "text": "echo refuses 'fail'"}], "isError": True}})
        content = [{"type": "text", "text": text}]
        if text == "image":
            content.append({"type": "image", "data": "AAAA", "mimeType": "image/png"})
        return send({"jsonrpc": "2.0", "id": request_id, "result": {"content": content}})
    if name == "add":
        a, b = args.get("a"), args.get("b")
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return send({"jsonrpc": "2.0", "id": request_id,
                         "result": {"content": [{"type": "text", "text": "a and b must be numbers"}], "isError": True}})
        total = a + b
        return send({"jsonrpc": "2.0", "id": request_id,
                     "result": {"content": [{"type": "text", "text": str(int(total) if total == int(total) else total)}]}})
    return error(request_id, -32602, f"unknown tool {name}")


def main():
    if "--exit-on-start" in sys.argv:
        sys.stderr.write("fake server: cannot start\n")
        sys.exit(7)
    sys.stderr.write("fake server: ready\n")
    sys.stderr.flush()
    initialized = notified = False
    for line in sys.stdin:
        message = json.loads(line)
        method, request_id = message.get("method"), message.get("id")
        params = message.get("params") or {}
        if method == "notifications/initialized":
            notified = True
            continue
        if request_id is None:
            continue
        if method == "initialize":
            if params.get("protocolVersion") != "2025-06-18" or params.get("clientInfo", {}).get("name") != "oragon":
                error(request_id, -32602, "bad initialize")
                continue
            initialized = True
            send({"jsonrpc": "2.0", "id": request_id, "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-tools", "version": "1.0"},
            }})
            continue
        if not (initialized and notified):
            error(request_id, -32002, "not initialized")
            continue
        if method == "tools/list":
            start = int(params.get("cursor") or 0)
            size = page_size()
            result = {"tools": TOOLS[start:start + size]}
            if start + size < len(TOOLS):
                result["nextCursor"] = str(start + size)
            send({"jsonrpc": "2.0", "id": request_id, "result": result})
        elif method == "tools/call":
            call(request_id, params)
        else:
            error(request_id, -32601, "method not found")


if __name__ == "__main__":
    main()
