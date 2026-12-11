"""On-device inference: a resident Rust server driven over a pipe."""

from .client import LocalChatClient
from .engine import LocalEngine
from .errors import (
    ChatTemplateError,
    ContextOverflowError,
    EmptyPromptError,
    EngineBusyError,
    EngineDiedError,
    EngineTimeoutError,
    InferenceError,
    LocalEngineError,
    MalformedRequestError,
)

__all__ = [
    "LocalChatClient",
    "LocalEngine",
    "LocalEngineError",
    "ChatTemplateError",
    "ContextOverflowError",
    "EmptyPromptError",
    "EngineBusyError",
    "EngineDiedError",
    "EngineTimeoutError",
    "InferenceError",
    "MalformedRequestError",
]
