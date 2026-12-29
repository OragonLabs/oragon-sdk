"""Typed failures from the local engine.

The engine tags every error with a stable `code`; these are the Python side of
that contract. Branching on an exception type survives a reworded message,
whereas matching on prose does not.

All of them derive from `ApiError`, so code written against the hosted client's
error handling keeps working unchanged.
"""

import typing

from .._core.api_error import ApiError
from .._messages import worded


class LocalEngineError(ApiError):
    """Base for every failure originating in the local engine."""

    #: The wire code this class handles, or None for the catch-all.
    code: typing.ClassVar[typing.Optional[str]] = None

    #: Whether retrying the same request, unchanged, can succeed. True only
    #: where nothing about the request itself was wrong: the engine was
    #: busy, or died and will be restarted. A retry loop can branch on this
    #: instead of maintaining its own list of exception types.
    retryable: typing.ClassVar[bool] = False

    #: Seconds to wait before retrying, when the server said (a 429 or 503
    #: with `Retry-After`); None when it did not.
    retry_after: typing.Optional[float] = None

    def __init__(self, body: typing.Any = None, code: typing.Optional[str] = None):
        self.error_code = code or type(self).code
        # What a person reads is Oragon's current wording for the code
        # (`_messages`); what the error does is this class's.
        super().__init__(body=worded(self.error_code, body) if isinstance(body, str) else body)

    def __str__(self) -> str:
        # A person reads the message, as the engine or Oragon words it; the
        # hosted client's `status_code: ..., body: ...` form means nothing for
        # an error that never went over HTTP.
        if self.status_code is None and isinstance(self.body, str):
            return self.body
        return super().__str__()


class AmbiguousModelError(LocalEngineError):
    """A model name matched more than one file, so none of them was loaded.

    Names resolve as a filename prefix, which is convenient right up to the
    moment two files share one. Serving whichever sorted first would answer
    the request with weights the caller did not ask for, and the symptom of
    that is not an error; it is a model that seems to have got worse.
    """

    code = "ambiguous_model"


class ModelNotFoundError(LocalEngineError, FileNotFoundError):
    """No model by that name is on this machine, and none could be fetched.

    Also a `FileNotFoundError`, which is what this was raised as before it
    had a code, so code that catches that keeps working.
    """

    code = "model_not_found"


class EngineNotFoundError(LocalEngineError, FileNotFoundError):
    """No engine is installed, and none could be fetched (offline, or with
    `ORAGON_AUTO_DOWNLOAD=0`). Also a `FileNotFoundError`, as before."""

    code = "engine_not_found"


class MalformedRequestError(LocalEngineError):
    """The engine could not parse what the SDK sent, or a value in it was out
    of range (a live session option, say); the message names the field."""

    code = "malformed_request"


class EmptyPromptError(LocalEngineError):
    """Nothing to answer: no message with any text, or messages that render
    to no tokens. Send at least one message with text."""

    code = "empty_prompt"


class ContextOverflowError(LocalEngineError):
    """The prompt alone is larger than the context window.

    Retrying is pointless without shortening the prompt or raising `n_ctx`.
    """

    code = "context_overflow"


class ChatTemplateError(LocalEngineError):
    """The model's chat template rejected these messages, often because of an unknown role."""

    code = "template_error"


class EngineBusyError(LocalEngineError):
    """Too many requests are already queued; this one did no work.

    Not a refusal. A refusal is an *answer*, the model declining to support a
    claim from the source it was given. This is the engine saying it never
    started, which is the opposite situation and has the opposite remedy:
    trust a refusal, retry this.

    Distinct from a timeout too: nothing was started, so retrying is safe and
    costs the engine nothing it has already spent. Handle it the way you would
    any busy resource: retry with a little backoff, or hold the work in your
    own queue and feed it back as capacity frees. `retryable` is True to say
    exactly that, and `retry_after` is how many seconds the engine expects to
    need first (None from an engine that does not say).

    An exception rather than a warning, on purpose: there is no answer to
    hand back, so control flow has to change, and a warning can be filtered
    away. The warning form is `EngineBusyWarning`, attached to a request
    that *succeeded* while the engine was close to declining, which is the
    moment early enough to act on.
    """

    code = "overloaded"
    retryable = True


class InferenceError(LocalEngineError):
    """Inference itself failed. The engine drops its cached prefix afterwards."""

    code = "inference_failed"


class ModelLicenseError(LocalEngineError):
    """This machine is not licensed for the sealed model it asked for."""

    code = "license"


class LaneLimitError(LocalEngineError):
    """`slots=` asked for more lanes than this engine may serve.

    Up to 16 lanes are free; more than 16 needs a paid plan. A licence caps
    lanes at what its plan sells, so this can also mean the plan is smaller
    than the number asked for. The engine did not start. Ask for fewer, or
    leave `slots=` unset to get what this machine and plan allow; the message
    says which limit was hit and how to raise it. Not retryable: the same
    number fails the same way until the plan changes.
    """

    code = "lane_limit"


class PaidPlanRequiredError(LocalEngineError):
    """The shared engine (`engine="shared"`) is part of the paid plans, and
    this machine has no paid licence.

    Up to 16 lanes in one process are free with `engine="embedded"`. A shared
    engine (one engine and one copy of the model serving every process on
    the machine) needs a paid plan. The message says what was found (no
    licence, the Free plan, or an expired one) and how to start or renew a
    plan. The engine did not start. Not retryable: the same start fails the
    same way until the licence changes.
    """

    code = "paid_plan_required"


class RateLimitedError(LocalEngineError):
    """This caller started more requests this minute than its key allows.

    Not the engine being full (that is `EngineBusyError`), but *this
    tenant, specifically* exceeding the per-minute limit an operator wrote
    beside its key. The two have different remedies: a busy engine wants a
    short wait or a queue; a rate limit wants the caller to pace itself, and
    the message says how long until it may.

    Nothing was started, so retrying is safe. The SDK does not retry this
    one on its own, because a limit that is silently waited out is a limit
    nobody notices they are hitting.
    """

    code = "rate_limited"
    retryable = True


class EngineBusyWarning(UserWarning):
    """The engine served this request while close to declining work.

    A warning rather than an error because nothing went wrong: the answer in
    hand is complete. It is the engine saying *next time might be declined*,
    on the last request that still succeeded, which is the only moment early
    enough to act on. By the time `EngineBusyError` arrives, the load shedding
    it would have prompted is already overdue.

    What to do with it, in rough order of how much control you have:

    - shed or delay work of your own before it reaches the engine;
    - feed requests from a queue rather than all at once;
    - raise the lane count, or the accelerator's headroom, if this is steady
      rather than a spike.

    Being a warning, it obeys the usual controls: filter it away with
    `warnings.simplefilter("ignore", EngineBusyWarning)`, or turn it into an
    exception with `"error"` if a deployment would rather fail loudly than
    serve under pressure.
    """


class InsufficientMemoryError(LocalEngineError):
    """Loading this model would not leave the machine enough memory.

    Raised *before* the load, from a pre-flight check; the alternative is the
    OS swapping the whole desktop to disk, which reads as "the SDK froze my
    laptop". The message names the numbers and the ways out (smaller model,
    close applications, or ORAGON_MEMORY_CHECK=0 to override).
    """

    code = "out_of_memory"


class EngineUnauthorizedError(LocalEngineError):
    """The engine refused this connection's credentials.

    The shared engine requires its auth token before answering anything but a
    ping. Set ORAGON_AUTH_TOKEN (or pass `token=`) to the value the engine was
    started with.
    """

    code = "unauthorized"


class EngineTimeoutError(LocalEngineError):
    """The engine stopped answering and did not respond to a liveness probe.

    Distinct from "still working": a long generation is confirmed alive by a
    `pong` between tokens, so this really does mean wedged.
    """

    code = "timeout"


class EngineDiedError(LocalEngineError):
    """The engine process exited. Its last stderr output is attached.

    Retryable because the next call starts a replacement engine, though a
    model that reliably kills the engine will do it again.
    """

    code = "engine_died"
    retryable = True


class SpeechUnavailableError(LocalEngineError):
    """This engine cannot transcribe: it has no speech model, or not the one
    asked for.

    The SDK downloads the speech model on first use where downloads are
    allowed, so this usually means one of: automatic downloads are switched
    off (fetch it with `python -m oragon download oragon-speech-english-v2`), the engine
    is on another machine that does not have it, or a different speech model
    was named than the engine holds.
    """

    code = "no_speech_model"


class TidyUnavailableError(SpeechUnavailableError):
    """This engine cannot tidy text: its tidy model is not installed.

    The SDK downloads it on first use where downloads are allowed; otherwise
    fetch it with `python -m oragon download oragon-tidy-english`.
    """

    code = "no_tidy_model"


class SpeechAllowanceError(LocalEngineError):
    """This machine has transcribed its speech allowance for the month.

    Nothing was transcribed. The message says when the allowance starts
    again; a plan with the speech pack lifts it. Not retryable: the same
    request fails the same way until the month turns.
    """

    code = "speech_allowance_used"


class TtsUnavailableError(LocalEngineError):
    """This engine cannot speak text: it has no text-to-speech model.

    Nothing was spoken. The engine looks for one (`kokoro-82m`) in its
    models directory, or takes `--tts-model <directory>`.
    """

    code = "no_tts_model"


class TtsAllowanceError(LocalEngineError):
    """The text-to-speech minutes are used: the free trial's for this month,
    or the plan's.

    Nothing more was spoken. The message says when they start again; a plan
    (`python -m oragon signup`) has more. Not retryable: the same request
    fails the same way until the month turns.
    """

    code = "tts_allowance_used"


class TtsError(LocalEngineError):
    """The text-to-speech model is installed but could not say this text.
    Nothing more was spoken."""

    code = "tts_failed"


class VoiceUnavailableError(LocalEngineError):
    """This engine cannot hold a voice call: it was built without voice
    agents, or something a call needs (speech, chat or a voice) is missing.

    Nothing was opened. Upgrade the SDK, or name a chat model when the
    client is made; the message says what is missing.
    """

    code = "voice_unavailable"


class VoiceTrialEndedError(LocalEngineError):
    """This month's free voice call minutes are used.

    No new call was opened; calls already running finish. The message says
    when the minutes start again; a plan (`python -m oragon signup`) has
    more. Not retryable: the same call fails the same way until the month
    turns.
    """

    code = "voice_trial_ended"


class VoiceAllowanceError(LocalEngineError):
    """The plan's voice call minutes for this month are used.

    No new call was opened. The message says when they start again; a
    larger plan has more. Not retryable until the month turns.
    """

    code = "voice_allowance_used"


class VoiceCallLimitError(LocalEngineError):
    """This engine is already holding as many voice calls as it may at once.

    No new call was opened. Retry once a call ends: `retryable` is True. The
    free trial holds one call at a time; a plan holds more.
    """

    code = "voice_call_limit"
    retryable = True


class VoiceDialError(LocalEngineError):
    """The phone carrier would not place the call, for example a number it
    does not take or an account it refuses.

    Nothing was placed. The message is the carrier's reason. Not retryable:
    the same call fails the same way until the number or the account
    changes.
    """

    code = "dial_failed"


class CheckinRequiredError(LocalEngineError):
    """Free chat or speech needs a check-in, and this device could not make one.

    Free use runs on an allowance the device collects when it checks in with
    Oragon Labs, about once a week, and keeps for about ten days offline
    (more once connected to a free account). The SDK checks in on its own
    when one runs out; this means it could not reach the internet to do so.
    Free speech also needs the internet to start: it gets its key from Oragon
    each time the engine starts, then works offline until the engine stops.
    Nothing was generated or transcribed. Connect and try again. A paid
    licence never needs a check-in for chat.
    """

    code = "checkin_required"
    retryable = True


class CheckinConsentError(LocalEngineError):
    """Nobody has agreed to the usage counts Oragon's engine runs on.

    The engine needs agreement on the free tier and on every paid plan:
    counts, never prompts, answers, audio or transcripts. The message lists
    what is gathered and what for. Raised before the engine starts: when
    `ORAGON_CHECKIN=0` is set, when the question at the terminal was answered
    no, or when nothing is set and nobody is there to ask.

    To agree, set `ORAGON_CHECKIN=1`; on the free tier a free account's key
    agrees too. Your own server (`base_url=`) does not need it. Not
    retryable: the same call fails the same way until someone agrees.
    """

    code = "checkin_consent_required"


class SignupRequiredError(LocalEngineError):
    """This computer has used the chat it gets without an account.

    Nothing was generated. The message names the page to make a free
    account on; connect this computer with `python -m oragon activate`,
    or set `ORAGON_LICENSE_KEY` on a server or container. Chat is then
    unlimited again, still free. Not retryable: the same request fails the
    same way until the computer is connected.
    """

    code = "signup_required"


class AudioError(LocalEngineError):
    """The audio could not be used: not a format this engine reads, or longer
    than one request may be.

    Formats read: WAV, MP3, M4A, FLAC, Ogg and Opus (a WhatsApp voice note),
    or raw 16-bit PCM with its sample rate. A recording too long for one
    request can be streamed through a live session instead.
    """

    code = "bad_audio"


class SpeechError(LocalEngineError):
    """The speech model is installed but could not transcribe this."""

    code = "speech_failed"


class TranscriptionCancelledError(LocalEngineError):
    """The transcription was stopped with its `CancelToken`. Nothing more of
    it was transcribed or counted toward the speech allowance."""

    code = "cancelled"


class LiveSessionEndedError(LocalEngineError):
    """The engine closed a live session: no audio arrived for too long, or the
    session reached the engine's length limit. Open a new one to carry on."""

    code = "session_ended"


class TrialError(LocalEngineError):
    """A free trial of a sealed model could not run this request.

    Free accounts may try some sealed models, online only, within a monthly
    allowance. The subclasses say why this one did not run; nothing was
    generated. Your other models are not affected.
    """


class TrialAccountRequiredError(TrialError):
    """The free trial needs a free Oragon account on this computer.

    Connect one with `python -m oragon activate`, or set
    `ORAGON_LICENSE_KEY`, then try again.
    """

    code = "trial_account_required"


class TrialUpdateRequiredError(TrialError):
    """The free trial needs a newer version of the SDK. Update it, then try again."""

    code = "trial_update_required"


class TrialAllowanceError(TrialError):
    """This month's free trial allowance is used.

    It starts again next month, or a paid plan keeps the model.
    """

    code = "trial_allowance_used"


class TrialOfflineError(TrialError):
    """The free trial needs an internet connection, and none was available.

    Connect and try again. Your other models still work offline.
    """

    code = "trial_ticket_required"
    retryable = True


class TrialRefusedError(TrialError):
    """The free trial is not available right now. Try again later."""

    code = "trial_refused"
    retryable = True


class ServerNotRunningError(LocalEngineError):
    """Nothing answered at the server's address.

    The server is not running, is on another port, or (inside a container)
    `localhost` is the container rather than the machine: use
    `host.docker.internal` there. `python -m oragon doctor` checks every
    usual address. Safe to retry once the server is up.
    """

    code = "not_running"
    retryable = True


class FeatureUnsupportedError(LocalEngineError):
    """The server cannot do what this request asks, and no fallback applies.

    Raised before anything is sent where the SDK already knows (from
    `client.capabilities`), so no tokens are spent finding out. Retrying the
    same request will not help; change the request or the server.
    """

    code = "unsupported"


class SpeechOutUnavailableError(FeatureUnsupportedError):
    """This engine cannot speak text yet.

    `client.audio.speak()` keeps the same shape on every backend. Oragon's
    engine adds text to speech in a coming release; until then, a client
    built with `base_url=` speaks through any server that offers
    `/v1/audio/speech` today.
    """

    code = "tts_unavailable"


class ServerError(LocalEngineError):
    """The server failed while handling the request.

    `retryable` is True for a 5xx answer, where the same request may succeed
    next time, and False for anything the server says was wrong with it.
    """

    code = "server_error"


class TruncatedError(LocalEngineError):
    """The answer stopped at its token limit before it was complete.

    Raised where a partial answer is worse than none: structured output that
    could not be finished. Raise `max_tokens` and ask again. Free-form chat
    is returned with `finish_reason="length"` instead.
    """

    code = "truncated"


class MCPError(LocalEngineError):
    """An MCP server could not be started, reached or understood.

    The message names the server and what went wrong: a command that is not
    installed, an address nothing answers at, a request it did not answer in
    time, or a reply that does not follow the protocol. A server's tool that
    ran and reported a failure is `MCPToolError` instead.
    """

    code = "mcp_failed"


class MCPToolError(MCPError):
    """A tool of an MCP server ran and reported a failure.

    The message is what the tool said. Inside `client.chat.act` this is not
    raised to you: the model receives it as the tool's result, so it can
    retry with other arguments or explain.
    """

    code = "mcp_tool_error"


_BY_CODE: typing.Dict[str, typing.Type[LocalEngineError]] = {
    cls.code: cls
    for cls in (
        TidyUnavailableError,
        MalformedRequestError,
        EmptyPromptError,
        ContextOverflowError,
        ChatTemplateError,
        EngineBusyError,
        RateLimitedError,
        InferenceError,
        InsufficientMemoryError,
        ModelLicenseError,
        LaneLimitError,
        PaidPlanRequiredError,
        EngineUnauthorizedError,
        EngineTimeoutError,
        EngineDiedError,
        SpeechUnavailableError,
        SpeechAllowanceError,
        TtsUnavailableError,
        TtsAllowanceError,
        TtsError,
        VoiceUnavailableError,
        VoiceTrialEndedError,
        VoiceAllowanceError,
        VoiceCallLimitError,
        VoiceDialError,
        CheckinRequiredError,
        CheckinConsentError,
        SignupRequiredError,
        AudioError,
        SpeechError,
        LiveSessionEndedError,
        TranscriptionCancelledError,
        TrialAccountRequiredError,
        TrialUpdateRequiredError,
        TrialAllowanceError,
        TrialOfflineError,
        TrialRefusedError,
        ServerNotRunningError,
        FeatureUnsupportedError,
        SpeechOutUnavailableError,
        ServerError,
        TruncatedError,
        MCPError,
        MCPToolError,
    )
    if cls.code is not None
}
# Phone and browser connections are part of the paid engine: refused the way
# any other paid-only start is.
_BY_CODE["voice_door_unavailable"] = PaidPlanRequiredError


def error_for(
    code: typing.Optional[str],
    message: str,
    retry_after_ms: typing.Any = None,
) -> LocalEngineError:
    """Build the exception for a wire code.

    An unrecognised code is not an error in itself (a newer engine may know
    codes this SDK does not), so it falls back to the base class with the code
    preserved on the instance. `retry_after_ms` is when the engine says to send
    the request again; it becomes the error's `retry_after`, in seconds.
    """
    cls = _BY_CODE.get(code or "", LocalEngineError)
    if cls is SignupRequiredError:
        from .._checkin import turned_down

        # The engine knows only that no free chat is left. When Oragon turned
        # it down for another reason, that and what to do come first.
        message = turned_down() or message
    error = cls(body=message, code=code)
    if isinstance(retry_after_ms, (int, float)) and retry_after_ms >= 0:
        error.retry_after = retry_after_ms / 1000
    return error


__all__ = [
    "TrialError",
    "TrialAccountRequiredError",
    "TrialUpdateRequiredError",
    "TrialAllowanceError",
    "TrialOfflineError",
    "TrialRefusedError",
    "AmbiguousModelError",
    "EngineNotFoundError",
    "ModelNotFoundError",
    "LocalEngineError",
    "MalformedRequestError",
    "EmptyPromptError",
    "ContextOverflowError",
    "ChatTemplateError",
    "EngineBusyError",
    "EngineBusyWarning",
    "RateLimitedError",
    "InferenceError",
    "InsufficientMemoryError",
    "ModelLicenseError",
    "LaneLimitError",
    "PaidPlanRequiredError",
    "EngineUnauthorizedError",
    "EngineTimeoutError",
    "EngineDiedError",
    "SpeechUnavailableError",
    "SpeechAllowanceError",
    "TtsUnavailableError",
    "TtsAllowanceError",
    "TtsError",
    "VoiceUnavailableError",
    "VoiceTrialEndedError",
    "VoiceAllowanceError",
    "VoiceCallLimitError",
    "VoiceDialError",
    "CheckinRequiredError",
    "CheckinConsentError",
    "SignupRequiredError",
    "AudioError",
    "SpeechError",
    "LiveSessionEndedError",
    "TranscriptionCancelledError",
    "ServerNotRunningError",
    "FeatureUnsupportedError",
    "SpeechOutUnavailableError",
    "ServerError",
    "TruncatedError",
    "MCPError",
    "MCPToolError",
    "error_for",
]
