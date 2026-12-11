import typing

from ..schema.message import MessageRequest
from ..schema.toolcall import ToolCall


def system(content: str) -> MessageRequest:
    return MessageRequest(role="system", content=content)

def user(content: str) -> MessageRequest:
    return MessageRequest(role="user", content=content)

def assistant(
    content: typing.Optional[str] = None,
    *,
    tool_calls: typing.Optional[typing.List[ToolCall]] = None,
) -> MessageRequest:
    return MessageRequest(role="assistant", content=content, tool_calls=tool_calls)

def tool(tool_call_id: str, content: str) -> MessageRequest:
    """A tool's result, answering the call with that id."""
    return MessageRequest(role="tool", content=content, tool_call_id=tool_call_id)
