"""The tool-call wire shape used across the SDK.

`arguments` is a minified JSON *string*, not a dict; callers `json.loads` it.
This follows the standard chat-completions convention, so code written against
other chat APIs runs here unchanged.
"""

from typing import Any, Dict
from .._core.pydantic_utilities import pydantic_v1


class ToolCallFunction(pydantic_v1.BaseModel):
    name: str = pydantic_v1.Field()
    arguments: str = pydantic_v1.Field()
    """The call arguments as a minified JSON string."""

    class Config:
        frozen = True


class ToolCall(pydantic_v1.BaseModel):
    id: str = pydantic_v1.Field()
    type: str = pydantic_v1.Field(default="function")
    function: ToolCallFunction = pydantic_v1.Field()

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "ToolCall":
        return cls(
            id=data["id"],
            type=data.get("type", "function"),
            function=ToolCallFunction(**data["function"]),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {"name": self.function.name, "arguments": self.function.arguments},
        }

    class Config:
        frozen = True
