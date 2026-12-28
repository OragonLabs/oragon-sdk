"""Oragon: run language models locally, on a shared engine, or hosted.

    from oragon import Oragon, LocalModel, Settings, system, user

    client = Oragon(engine="embedded", model=LocalModel.QWEN2_5_1_5B)
    completion = client.chat.generate(
        model=LocalModel.QWEN2_5_1_5B,
        messages=[system("You are terse."), user("Name one primary color.")],
        settings=Settings(temperature=0.7),
    )

Everything supported is named in `__all__` below and nothing else. The rest of
the package is internal: it is reachable if you insist, and it will change
without notice. `dir(oragon)` shows the supported surface so that is what
autocomplete offers.

That line is drawn deliberately. The engine's behaviour lives in a compiled
binary; this package is the interface to it, and an interface that accidentally
exposes its plumbing cannot be changed without breaking somebody.
"""

from ._core.api_error import ApiError
from ._licensing import device_fingerprint
from ._logging import enable_debug, disable_debug
from ._observability import set_request_filter
from ._version import __version__, PROTOCOL_VERSION
from .client import Oragon, AsyncOragon
from .local.errors import (
    AmbiguousModelError,
    ChatTemplateError,
    EmptyPromptError,
    EngineUnauthorizedError,
    InferenceError,
    MalformedRequestError,
    SpeechError,
    AudioError,
    ContextOverflowError,
    EngineBusyError,
    EngineBusyWarning,
    RateLimitedError,
    EngineDiedError,
    EngineTimeoutError,
    InsufficientMemoryError,
    LaneLimitError,
    LocalEngineError,
    PaidPlanRequiredError,
    ModelLicenseError,
    LiveSessionEndedError,
    TranscriptionCancelledError,
    SpeechAllowanceError,
    CheckinRequiredError,
    CheckinConsentError,
    SignupRequiredError,
    TrialError,
    TrialAccountRequiredError,
    TrialUpdateRequiredError,
    TrialAllowanceError,
    TrialOfflineError,
    TrialRefusedError,
    SpeechUnavailableError,
    SpeechOutUnavailableError,
    TidyUnavailableError,
    TtsAllowanceError,
    TtsError,
    TtsUnavailableError,
    VoiceAllowanceError,
    VoiceCallLimitError,
    VoiceDialError,
    VoiceTrialEndedError,
    VoiceUnavailableError,
    ModelNotFoundError,
    EngineNotFoundError,
)
from .schema.chatresponse import ChatCompletionResponse
from ._decide import ExtractionError
from ._classify import Classification, classify
from .schema.decision import Decision
from .schema.message import MessageRequest
from .local.audio import CancelToken
from .mcp import MCPServer
from .schema.speech import LiveEvent, Segment, Speech, SpeechUpdate, TranscribeProgress, Transcript
from .schema.voice import VoiceEvent
from .voice import AsyncVoiceCall, VoiceCall
from .schema.toolcall import ToolCall, ToolCallFunction
from .types.engines import Engine, Engines
from .types.local_models import (
    EmbeddingModel,
    EmbeddingModels,
    CatalogModel,
    LocalModel,
    LocalModels,
    OragonModel,
    SpeechModel,
    SpeechModels,
)
from .types.settings import Settings
from .utils.message_utils import assistant, system, tool, user

__all__ = [
    # Entry points.
    "Oragon",
    "AsyncOragon",
    # Seeing what the SDK is doing, when it misbehaves.
    "enable_debug",
    "disable_debug",
    # Your own drop-or-mask hook over request events (the JSONL request log
    # and the `oragon.requests` logger).
    "set_request_filter",
    # This machine's id, as Oragon names it: what an application's backend
    # binds a device token to.
    "device_fingerprint",
    # Building a request.
    "Engine",
    "Engines",
    "CatalogModel",
    "LocalModel",
    "LocalModels",
    "OragonModel",
    "EmbeddingModel",
    "EmbeddingModels",
    "SpeechModel",
    "SpeechModels",
    "Settings",
    "system",
    "user",
    "assistant",
    "tool",
    # MCP servers as tools for `client.chat.act`, next to your functions.
    "MCPServer",
    # Reading a response. Exported so callers can annotate their own code.
    "ChatCompletionResponse",
    "Decision",
    # Putting a text under one of your labels, on any server.
    "classify",
    "Classification",
    "MessageRequest",
    "ToolCall",
    "ToolCallFunction",
    "SpeechUpdate",
    "Transcript",
    "Segment",
    "LiveEvent",
    "Speech",
    # Voice calls with an agent: `client.voice.open()`; `oragon.voice`
    # holds LocalAudio, the microphone and speaker.
    "VoiceCall",
    "AsyncVoiceCall",
    "VoiceEvent",
    # Failures worth catching. `ApiError` is the base of all of them, so
    # `except ApiError` still catches everything this SDK raises.
    "ApiError",
    "ExtractionError",
    "LocalEngineError",
    "AmbiguousModelError",
    "ChatTemplateError",
    "EmptyPromptError",
    "EngineUnauthorizedError",
    "InferenceError",
    "MalformedRequestError",
    "SpeechError",
    "ContextOverflowError",
    "EngineBusyError",
    "EngineBusyWarning",
    "RateLimitedError",
    "EngineDiedError",
    "EngineTimeoutError",
    "InsufficientMemoryError",
    "ModelLicenseError",
    "LaneLimitError",
    "PaidPlanRequiredError",
    "ModelNotFoundError",
    "EngineNotFoundError",
    "SpeechUnavailableError",
    "TidyUnavailableError",
    "SpeechOutUnavailableError",
    "TtsUnavailableError",
    "TtsAllowanceError",
    "TtsError",
    "VoiceUnavailableError",
    "VoiceTrialEndedError",
    "VoiceAllowanceError",
    "VoiceCallLimitError",
    "VoiceDialError",
    "SpeechAllowanceError",
    "CheckinRequiredError",
    "CheckinConsentError",
    "SignupRequiredError",
    "TrialError",
    "TrialAccountRequiredError",
    "TrialUpdateRequiredError",
    "TrialAllowanceError",
    "TrialOfflineError",
    "TrialRefusedError",
    "AudioError",
    "LiveSessionEndedError",
    "TranscriptionCancelledError",
    "CancelToken",
    "TranscribeProgress",
    # What this build is, and what wire protocol it speaks.
    "__version__",
    "PROTOCOL_VERSION",
]

# Importing the names above binds every subpackage they travelled through as an
# attribute of this one. Unbinding them keeps `oragon.<TAB>` honest about
# what is supported.
#
# This is discipline, not secrecy: `from oragon.local.engine import ...`
# still works, because Python cannot prevent it. What it does prevent is an
# internal becoming a compatibility obligation because it happened to be
# discoverable. `_user` is spelled with an underscore so it cannot collide with
# the public `user` helper; otherwise import order would decide whether
# `oragon.user` is the function or the module.
for _internal in ("_classify", "_core", "_decide", "_user", "_version", "chat", "client", "config",
                  "environment", "errors", "local", "llm", "schema",
                  "types", "utils"):
    globals().pop(_internal, None)
del _internal


def __dir__():
    """The supported surface, so autocomplete and `dir()` agree with the docs."""
    return sorted(__all__)


def __getattr__(name: str):
    """Explain the boundary rather than raising a bare AttributeError.

    Reached only for internals that were unbound above: someone exploring
    rather than importing. Saying where the thing lives is more useful than
    pretending it does not exist.
    """
    internals = {
        "local": "oragon.local",
        "chat": "oragon.chat",
        "types": "oragon.types",
        "schema": "oragon.schema",
        "utils": "oragon.utils",
        "config": "oragon.config",
        "client": "oragon.client",
        "errors": "oragon.errors",
        "_user": "oragon._user",
        "environment": "oragon.environment",
        "_core": "oragon._core",
    }
    if name in internals:
        raise AttributeError(
            f"{name!r} is internal to oragon and may change without notice. "
            f"The supported API is {', '.join(__all__)}. "
            f"If you need it anyway, import it directly: "
            f"`import {internals[name]}`."
        )
    raise AttributeError(
        f"module 'oragon' has no attribute {name!r}. "
        f"The supported API is {', '.join(__all__)}."
    )
