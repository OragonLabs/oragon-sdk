import pytest
import pathlib
import sys

current_dir = pathlib.Path(__file__)
previous_dir = current_dir.parent.parent

sys.path.append(str(previous_dir))
from oragon.schema.message import MessageRequest
from oragon.schema.choice import ChatChoice

def test_chat_choice_creation():
    message = MessageRequest(role="user", content="Hello, how can I help you?")
    chat_choice = ChatChoice(message=message, finish_reason=None, index=0)
    assert chat_choice.message == message
    assert chat_choice.finish_reason is None
    assert chat_choice.index == 0

def test_chat_choice_from_json():
    data = {
        "message": {"role": "assistant", "content": "I am a helpful AI assistant."},
        "finish_reason": "stop",
        "index": 1,
    }
    chat_choice = ChatChoice.from_json(data)
    assert chat_choice.message.role == "assistant"
    assert chat_choice.message.content == "I am a helpful AI assistant."
    assert chat_choice.finish_reason == "stop"
    assert chat_choice.index == 1

def test_chat_choice_from_json_missing_message():
    data = {"finish_reason": "stop", "index": 1}
    with pytest.raises(ValueError) as exc_info:
        ChatChoice.from_json(data)
    assert "Missing 'message' field in data" in str(exc_info.value)

def test_chat_choice_from_json_missing_finish_reason():
    data = {
        "message": {"role": "assistant", "content": "I am a helpful AI assistant."},
        "index": 1,
    }
    chat_choice = ChatChoice.from_json(data)
    assert chat_choice.message.role == "assistant"
    assert chat_choice.message.content == "I am a helpful AI assistant."
    assert chat_choice.finish_reason is None
    assert chat_choice.index == 1
