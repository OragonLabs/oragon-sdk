from datetime import datetime as dt
import pathlib
import sys

current_dir = pathlib.Path(__file__)
previous_dir = current_dir.parent.parent

sys.path.append(str(previous_dir))
from oragon.schema.message import MessageRequest
from oragon.schema.choice import ChatChoice
from oragon.schema.chatresponse import ChatCompletionResponse

def test_chat_completion_response_from_json():
    message = MessageRequest(role="user", content="Hello, how can I help you?")
    chat_choice = ChatChoice(message=message, finish_reason=None, index=0)
    choices = [chat_choice.to_json()]
    usage = {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}
    data = {
        "id": "chatcmpl-123",
        "choices": choices,
        "created": int(dt.now().timestamp()),
        "model": "text-davinci-003",
        "object": "chat.completion",
        "usage": usage,
    }
    chat_completion_response = ChatCompletionResponse.from_json(data)
    assert chat_completion_response.id == "chatcmpl-123"
    assert len(chat_completion_response.choices) == 1
    assert chat_completion_response.choices[0].message.role == "user"
    assert chat_completion_response.choices[0].message.content == "Hello, how can I help you?"
    assert chat_completion_response.created > 0
    assert chat_completion_response.model == "text-davinci-003"
    assert chat_completion_response.object == "chat.completion"
    assert chat_completion_response.usage == usage
    assert chat_completion_response.function_call is None
    assert chat_completion_response.tool_calls is None

def test_chat_completion_response_from_json_with_optional_fields():
    message = MessageRequest(role="user", content="Hello, how can I help you?")
    chat_choice = ChatChoice(message=message, finish_reason=None, index=0)
    choices = [chat_choice.to_json()]
    usage = {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}
    function_call = {"name": "my_function", "arguments": "arg1, arg2"}
    tool_calls = [{"tool_name": "tool1", "tool_input": "input1"}]
    data = {
        "id": "chatcmpl-123",
        "choices": choices,
        "created": int(dt.now().timestamp()),
        "model": "text-davinci-003",
        "object": "chat.completion",
        "usage": usage,
        "function_call": function_call,
        "tool_calls": tool_calls,
    }
    chat_completion_response = ChatCompletionResponse.from_json(data)
    assert chat_completion_response.id == "chatcmpl-123"
    assert len(chat_completion_response.choices) == 1
    assert chat_completion_response.choices[0].message.role == "user"
    assert chat_completion_response.choices[0].message.content == "Hello, how can I help you?"
    assert chat_completion_response.created > 0
    assert chat_completion_response.model == "text-davinci-003"
    assert chat_completion_response.object == "chat.completion"
    assert chat_completion_response.usage == usage
    assert chat_completion_response.function_call == function_call
    assert chat_completion_response.tool_calls == tool_calls
