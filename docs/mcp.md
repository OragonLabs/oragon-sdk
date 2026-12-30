# Tools from MCP servers

MCP (Model Context Protocol) servers offer tools to AI apps: reading files,
searching a database, calling an API. `client.chat.act()` takes MCP servers
next to your own Python functions, on Oragon's engine and on any server
that speaks the OpenAI API. Free, with no extra package.

```python
from oragon import Oragon, MCPServer

client = Oragon(base_url="auto")

def weather(city: str) -> str:
    """Today's weather in a city."""
    return "sunny"

with MCPServer.stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", "/data",
                     allowed_tools=["read_file", "list_directory"]) as files:
    answer = client.chat.act(messages="What do the notes in /data say about the launch?",
                             tools=[files, weather])
    print(answer.choices[0].message.content)
```

## Connecting

| Server | How |
|---|---|
| A local program | `MCPServer.stdio(command, *args, env=None, cwd=None)` |
| Over HTTP | `MCPServer.http(url, headers=None)` |

Both take `name=` (shown to the model when two tools share a name),
`timeout=` (seconds one request may take) and `allowed_tools=` (offer only
these tools; the rest stay hidden from the model).

## What happens

| Situation | Result |
|---|---|
| Two sources offer the same tool name | The MCP one becomes `<server>__<tool>`; your functions keep their names |
| A tool reports an error | The model gets the error text as the tool's result and can try something else |
| The server stops or never answers | A typed error (`MCPError`), never a hang |
| You call a tool yourself | `files.call("read_file", {"path": "/data/a.md"})` returns its text |

Only the tools of the servers you pass are offered. Close a server with
`with`, or `server.close()`, when you are done.
