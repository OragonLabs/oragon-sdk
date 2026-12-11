import pathlib
import sys

current_dir = pathlib.Path(__file__)
previous_dir = current_dir.parent.parent

sys.path.append(str(previous_dir))
from oragon.utils.message_utils import user, system

def test_system_function():
    content = "Hello how are you doing"

    message_request = system(content)

    assert message_request.role == "system"
    assert message_request.content == content

def test_user_function():
    content = "I am doing great what about you?"

    message_request = user(content)

    assert message_request.role == "user"
    assert message_request.content == content
