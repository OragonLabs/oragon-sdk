from typing import Any, Dict, Optional
from .._core.pydantic_utilities import pydantic_v1
from .message import MessageRequest

class ChatChoice(pydantic_v1.BaseModel):
    message: MessageRequest = pydantic_v1.Field()
    finish_reason: Optional[str] = pydantic_v1.Field(default=None)
    index: int = pydantic_v1.Field()

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "ChatChoice":
        message_data = data.get("message")
        if message_data is None:
            raise ValueError("Missing 'message' field in data")
        message = MessageRequest.from_json(message_data)
        finish_reason = data.get("finish_reason")
        index = data.get("index")
        if index is None:
            raise ValueError("Missing 'index' field in data")
        return cls(message=message, finish_reason=finish_reason, index=index)

    def to_json(self) -> Dict[str, Any]:
        data = {
            "message": self.message.to_json(),
            "finish_reason": self.finish_reason,
            "index": self.index,
        }
        return data

    class Config:
        allow_population_by_field_name = True
