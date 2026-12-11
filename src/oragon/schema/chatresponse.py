from typing import Any, Dict, List, Optional
from .._core.pydantic_utilities import pydantic_v1
from .choice import ChatChoice
from .usage import Usage

class ChatCompletionResponse(pydantic_v1.BaseModel):
    id: str = pydantic_v1.Field()
    choices: List[ChatChoice] = pydantic_v1.Field()
    created: int = pydantic_v1.Field()
    model: str = pydantic_v1.Field()
    object: str = pydantic_v1.Field()
    usage: Optional[Usage] = pydantic_v1.Field(default=None)
    """Token and timing accounting; a `Usage` (dict-compatible) via `from_json`."""
    function_call: Optional[Any] = pydantic_v1.Field(default=None)
    tool_calls: Optional[List[Any]] = pydantic_v1.Field(default=None)

    # allow_reuse: validators register globally by qualname, and this module
    # may legitimately be imported twice (the public-API tests do it on
    # purpose to catch import-order bugs).
    @pydantic_v1.validator("usage", pre=True, allow_reuse=True)
    def _usage_as_usage(cls, value: Any) -> Optional["Usage"]:
        # A plain dict passed to the constructor gets the same typed
        # accessors as one arriving through from_json.
        if value is None or isinstance(value, Usage):
            return value
        return Usage(value)

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "ChatCompletionResponse":
        # The hosted API wraps the completion in {"data": {...}}; the local
        # engine and callers holding a bare completion pass it flat. Accept
        # both: an absent wrapper means the dict already is the payload.
        data = data.get("data", data)
        choices = [ChatChoice.from_json(choice) for choice in data.get("choices", [])]
        usage = Usage(data.get("usage") or {})
        function_call = data.get("function_call")
        tool_calls = data.get("tool_calls")
        return cls(
            id=data["id"],
            choices=choices,
            created=data["created"],
            model=data["model"],
            object=data["object"],
            usage=usage,
            function_call=function_call,
            tool_calls=tool_calls,
        )

    class Config:
        allow_population_by_field_name = True
