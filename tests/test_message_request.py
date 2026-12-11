import datetime as dt
import pathlib
import sys

current_dir = pathlib.Path(__file__)
previous_dir = current_dir.parent.parent

sys.path.append(str(previous_dir))
from oragon.schema.message import MessageRequest

def test_message_request_creation():
    message = MessageRequest(role="user", content="Hello, how can I help you?")
    assert message.role == "user"
    assert message.content == "Hello, how can I help you?"

def test_message_request_from_json():
    data = {"role": "assistant", "content": "I am a helpful AI assistant."}
    message = MessageRequest.from_json(data)
    assert message.role == "assistant"
    assert message.content == "I am a helpful AI assistant."

def test_message_request_to_json():
    message = MessageRequest(role="user", content="What is the current time?")
    current_time = dt.datetime.now()
    json_data = message.to_json()
    assert json_data["role"] == "user"
    assert json_data["content"] == "What is the current time?"
    assert "created_at" in json_data
    created_at_datetime = dt.datetime.fromisoformat(json_data["created_at"])
    time_diff_seconds = abs((created_at_datetime - current_time).total_seconds())
    assert time_diff_seconds < 5

def test_message_request_extra_fields():
    message = MessageRequest(role="user", content="Test extra fields", extra_field="value")
    assert message.role == "user"
    assert message.content == "Test extra fields"
    assert hasattr(message, "extra_field")
    assert message.extra_field == "value"
