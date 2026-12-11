import datetime as dt
from typing import List, Any, Dict, Optional
from .._core.pydantic_utilities import pydantic_v1
from .toolcall import ToolCall

class MessageRequest(pydantic_v1.BaseModel):
    role: str = pydantic_v1.Field()
    """
    The role of the message sender.
    """

    content: Optional[str] = pydantic_v1.Field(default=None)
    """
    The content of the message. None on an assistant message that chose to
    call tools instead of speaking.
    """

    tool_calls: Optional[List[ToolCall]] = pydantic_v1.Field(default=None)
    """
    Tool calls the assistant requested; append this whole message back into
    the history before sending the tool results.
    """

    tool_call_id: Optional[str] = pydantic_v1.Field(default=None)
    """
    On a role="tool" message: the id of the call this result answers.
    """

    reasoning: Optional[str] = pydantic_v1.Field(default=None)
    """
    What the model worked through before answering, when it reasons before
    it answers. Kept out of `content` so parsing and display see the answer
    alone; None for models that do not reason, or when reasoning was off.
    """

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "MessageRequest":
        # kwargs_with_defaults: Any = {"by_alias": True, "exclude_unset": True, **data}
        calls = data.get("tool_calls")
        if calls:
            data = {**data, "tool_calls": [
                c if isinstance(c, ToolCall) else ToolCall.from_json(c) for c in calls
            ]}
        return cls(**data)

    def to_json(self) -> Dict[str, Any]:
        # kwargs_with_defaults: Any = {"by_alias": True, "exclude_unset": True}
        json_data = self.dict()
        json_data["created_at"] = dt.datetime.now().isoformat()
        return json_data

    class Config:
        frozen = True
        smart_union = True
        extra = "allow"
