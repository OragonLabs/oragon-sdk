"""Voice calls with an agent on the engine: `client.voice`.

The engine runs the call: it listens, answers, speaks and handles being
talked over. This module only carries audio in and events out, over the same
connection chat and speech use, and runs the caller's tool functions when the
engine asks for them.
"""

import asyncio
import base64
import binascii
import collections
import collections.abc
import concurrent.futures
import inspect
import json
import queue
import threading
import typing
import uuid

from .._act import _fit_arguments, _parse_arguments, _result_json, tool_schema
from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from ..local.audio import _b64, _checking_in, _flag, _number, _speech_model, _string, _tts_model, _whole
from ..local.client import _to_wire
from ..local.engine import LocalEngine
from ..local.errors import (
    LocalEngineError,
    MalformedRequestError,
    SpeechUnavailableError,
    TidyUnavailableError,
    TtsUnavailableError,
    VoiceUnavailableError,
    error_for,
)
from ..schema.voice import VoiceEvent

log = _root_logger.getChild("voice")

NO_VOICE = (
    "this engine cannot hold voice calls: it is older than Oragon's voice agents, or was "
    "built without them. Upgrade the SDK"
)

#: How a call knows the caller has finished: `"smart"` from how they sound,
#: `"silence"` after a pause, `"manual"` only on `commit()`.
Turn = typing.Literal["smart", "silence", "manual"]

#: `"engine"`: the audio sent with each piece of the microphone includes what
#: the speaker just played (`LocalAudio` does this). `"none"`: nothing the
#: agent says can reach the microphone (a headset, a recording).
Echo = typing.Literal["engine", "none"]

#: A tool: a plain function, a tool definition (`{"type": "function", ...}`)
#: answered by `on_tool`, or `{name: function}`.
Tools = typing.Union[
    typing.Mapping[str, typing.Callable[..., typing.Any]],
    typing.Sequence[typing.Union[typing.Callable[..., typing.Any], typing.Dict[str, typing.Any]]],
]

#: The rate of the audio in both directions unless `sample_rate=` says
#: otherwise: the rate the agent speaks at, so its voice needs no conversion.
DEFAULT_SAMPLE_RATE = 24000

# Events kept for a caller who is not reading them. Past this the oldest go,
# so memory stays bounded whoever reads.
_EVENT_BACKLOG = 1024

# Tool functions running at once for one call.
_TOOL_WORKERS = 4

_CLOSE_TIMEOUT_S = 60.0

_ENDED = "this voice call is closed; open a new one"

# Put in a call's inbox to stop its reader once the call is thrown away.
_WAKE: typing.Dict[str, typing.Any] = {}

# Put after a call's last event: nothing more will come.
_END = object()


def _ended() -> LocalEngineError:
    return LocalEngineError(body=_ENDED, code="voice_closed")


def _event(kind: str, raw: typing.Dict[str, typing.Any]) -> VoiceEvent:
    """One engine event as a `VoiceEvent`, read tolerantly: a field missing or
    of the wrong type is None, never a failed call."""
    pcm = _string(raw.get("pcm"))
    return VoiceEvent(
        type=kind,
        utterance=_whole(raw.get("utterance")),
        reply=_whole(raw.get("reply")),
        text=_string(raw.get("text")),
        by=_string(raw.get("by")),
        seq=_whole(raw.get("seq")),
        sample_offset=_whole(raw.get("sample_offset")),
        rate=_whole(raw.get("rate")),
        pcm=_decoded(pcm) if pcm is not None else None,
        mode=_string(raw.get("mode")),
        reason=_string(raw.get("reason")),
        heard_text=_string(raw.get("heard_text")),
        call_id=_string(raw.get("call_id")),
        name=_string(raw.get("name")),
        args=_arguments(raw.get("args")),
        interrupted=_flag(raw.get("interrupted")),
        eou_ms=_number(raw.get("eou_ms")),
        ttft_ms=_number(raw.get("ttft_ms")),
        tts_first_ms=_number(raw.get("tts_first_ms")),
        v2v_ms=_number(raw.get("v2v_ms")),
        barge_silence_ms=_number(raw.get("barge_silence_ms")),
        voice_seconds=_number(raw.get("voice_seconds")),
        code=_string(raw.get("code")),
        message=_string(raw.get("message")),
        seconds_left=_number(raw.get("seconds_left")),
    )


def _decoded(pcm: str) -> typing.Optional[bytes]:
    try:
        return base64.b64decode(pcm, validate=True)
    except (binascii.Error, ValueError):
        return None


def _arguments(raw: typing.Any) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """A tool call's arguments: an object, or a JSON string of one."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return _parse_arguments(raw)[0]
    return None


def _tools(
    tools: typing.Optional[Tools],
) -> typing.Tuple[typing.List[typing.Dict[str, typing.Any]], typing.Dict[str, typing.Callable[..., typing.Any]]]:
    """The tool definitions the engine is sent, and the functions that answer them by name."""
    if not tools:
        return [], {}
    if isinstance(tools, collections.abc.Mapping):
        items: typing.Iterable[typing.Tuple[typing.Optional[str], typing.Any]] = tools.items()
    elif isinstance(tools, (str, bytes)):
        raise TypeError("tools= takes {name: function}, or a list of functions and tool definitions")
    else:
        items = ((None, tool) for tool in tools)
    definitions: typing.List[typing.Dict[str, typing.Any]] = []
    registry: typing.Dict[str, typing.Callable[..., typing.Any]] = {}
    for name, tool in items:
        if callable(tool):
            definition = tool_schema(tool)
            if name is not None:
                definition["function"]["name"] = str(name)
            name = definition["function"]["name"]
            if name in registry:
                raise ValueError(f"two tools are named {name!r}")
            registry[name] = tool
        elif isinstance(tool, dict) and name is None:
            definition = dict(tool)
        else:
            raise TypeError("tools= takes {name: function}, or a list of functions and tool definitions")
        definitions.append(definition)
    return definitions, registry


def _awaited(awaitable: typing.Any, loop: typing.Optional[asyncio.AbstractEventLoop]) -> typing.Any:
    """The result of an async tool: on the application's own event loop when
    the call was opened from one, else on a loop of its own."""

    async def wait() -> typing.Any:
        return await awaitable

    if loop is not None and loop.is_running():
        return asyncio.run_coroutine_threadsafe(wait(), loop).result()
    return asyncio.run(wait())


def _run_tool(
    fn: typing.Optional[typing.Callable[..., typing.Any]],
    on_tool: typing.Optional[typing.Callable[[str, typing.Dict[str, typing.Any]], typing.Any]],
    event: VoiceEvent,
    loop: typing.Optional[asyncio.AbstractEventLoop],
) -> str:
    """Run one tool call and return what the agent is told. A tool that
    raises is not the end of the call: the agent is told what went wrong."""
    name = event.name or ""
    if event.args is None:
        return json.dumps({"error": "arguments must be a JSON object"})
    try:
        if fn is not None:
            arguments, problem = _fit_arguments(fn, event.args)
            if problem is not None:
                return json.dumps({"error": problem})
            result = fn(**arguments)
        else:
            result = typing.cast(typing.Callable[..., typing.Any], on_tool)(name, dict(event.args))
        if inspect.isawaitable(result):
            result = _awaited(result, loop)
    except Exception as exc:  # noqa: BLE001 - the agent is told, typed
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
    return _result_json(result)


class VoiceCall:
    """A voice call with an agent, from `client.voice.open()`. Use it as a
    context manager, or call `close()`.

    Send the caller's audio with `send()` (or let `LocalAudio` do it), and
    read what happens with `events()` or `poll()`: what the caller said, the
    agent's reply as text and as audio to play, and when the agent stopped
    because it was talked over. `say()` makes the agent say a fixed line,
    `interrupt()` stops it (a "stop" button).

        with client.voice.open(instructions="You book tables at Mama's Kitchen.") as call:
            with LocalAudio(call):
                for event in call.events():
                    if event.type == "user_final":
                        print("caller:", event.text)
                    elif event.type == "reply_text":
                        print("agent:", event.text)

    `settings` is how the call runs, as the engine reports it; `voice` the
    voice it speaks with; `sample_rate` the rate of its audio in both
    directions. Leaving a `with` block closes the call, letting the turn in
    progress finish; leaving it on an error throws the call away at once.
    """

    def __init__(
        self,
        engine: LocalEngine,
        request: typing.Dict[str, typing.Any],
        registry: typing.Dict[str, typing.Callable[..., typing.Any]],
        on_tool: typing.Optional[typing.Callable[[str, typing.Dict[str, typing.Any]], typing.Any]],
        loop: typing.Optional[asyncio.AbstractEventLoop] = None,
    ):
        # Closed until the open is sent, so a call that never reached the
        # engine is never aborted.
        self._closed = True
        self._claim: typing.Any = None
        engine.start()
        self._engine = engine
        self._id = f"voice-{uuid.uuid4().hex[:12]}"
        self._registry = registry
        self._on_tool = on_tool
        self._loop = loop
        self._state = threading.Lock()
        self._sending = threading.Lock()
        self._closing = False
        self._aborted = False
        self._seq = 0
        # What the engine sent, for the caller: bounded, oldest dropped first.
        self._events: "queue.Queue[typing.Any]" = queue.Queue(maxsize=_EVENT_BACKLOG)
        # Taken from the queue but not yet handed over (`poll` met an error
        # after some events): handed over first.
        self._held: typing.Deque[typing.Any] = collections.deque()
        self._finished = False
        self._dropped = 0
        self._listeners: typing.List[typing.Callable[[VoiceEvent], None]] = []
        self._tool_pool: typing.Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._ended_reading = threading.Event()
        #: How the call runs, as the engine reports it.
        self.settings: typing.Dict[str, typing.Any] = {}
        #: The voice the agent speaks with.
        self.voice: typing.Optional[str] = None
        #: Samples a second of the audio in both directions (16-bit mono).
        self.sample_rate = int(request["rate_out"])
        self._rate_in = int(request["rate_in"])
        #: The call's length as counted, once it is over.
        self.voice_seconds: typing.Optional[float] = None
        self._claim = engine._waiting_on(self._id)
        self._inbox: "queue.Queue[typing.Any]" = self._claim.__enter__()
        try:
            engine._send({"type": "voice_open", "id": self._id, **request})
        except BaseException:
            self._release()
            raise
        self._closed = False
        try:
            ready = engine._next_event(self._inbox, engine._deadline())
        except BaseException:
            # The engine has the open and may yet act on it.
            self._abort_quietly()
            raise
        kind = _string(ready.get("type")) if isinstance(ready, dict) else None
        if kind == "error":
            self._closed = True
            self._release()
            raise error_for(_string(ready.get("code")), _string(ready.get("message")) or "the call did not open")
        if kind != "voice_ready":
            self._abort_quietly()
            raise LocalEngineError(body=f"the engine answered the call with {kind!r}; upgrade the SDK")
        settings = ready.get("settings")
        self.settings = dict(settings) if isinstance(settings, dict) else {}
        self.voice = _string(ready.get("voice"))
        self.sample_rate = _whole(ready.get("rate_out")) or self.sample_rate
        self._reader = threading.Thread(target=self._read, name=f"oragon-{self._id}", daemon=True)
        self._reader.start()

    @property
    def closed(self) -> bool:
        """Whether the call is over: closed by you, or by the engine."""
        return self._closed

    # -- sending -------------------------------------------------------------

    def send(
        self,
        mic: typing.Union[bytes, bytearray, memoryview],
        played: typing.Optional[typing.Union[bytes, bytearray, memoryview]] = None,
    ) -> None:
        """Send the next piece of the caller's audio: 16-bit mono PCM at
        `sample_rate`. With `echo="engine"`, `played` is what the speaker
        played over exactly the same moment, the same length as `mic`.
        `LocalAudio` sends both for you."""
        if self._closed:
            raise _ended()
        if played is not None and len(played) != len(mic):
            raise ValueError("mic and played must be the same length: they are the same moment of audio")
        with self._sending:
            message = {
                "type": "voice_audio",
                "id": self._id,
                "seq": self._seq,
                "mic": _b64(mic),
                "played": _b64(played) if played else "",
            }
            self._seq += 1
            self._engine._send(message)

    def mark(self, reply: int, played_samples: int) -> None:
        """Say how much of reply `reply` has been played: the sample it has
        reached. `LocalAudio` does this for you."""
        self._post({"type": "playout_mark", "reply": int(reply), "played_samples": int(played_samples)})

    def say(self, text: str, *, interruptible: bool = True) -> None:
        """Have the agent say `text` as it is, a greeting or a notice. With
        `interruptible=False` the caller cannot talk over it."""
        if not isinstance(text, str) or not text.strip():
            raise MalformedRequestError(body="there is no text to say")
        self._post({"type": "voice_say", "text": text, "interruptible": bool(interruptible)})

    def interrupt(self) -> None:
        """Stop the agent talking now, as a "stop" button does."""
        self._post({"type": "voice_interrupt"})

    def commit(self) -> None:
        """End the caller's turn now, as a push-to-talk button does when it
        comes up: the agent answers what was said. With `turn="manual"` this
        is how a turn ends."""
        self._post({"type": "voice_commit"})

    def tool_result(self, call_id: str, result: typing.Any) -> None:
        """Answer a `"tool_call"` event yourself: for tools given as
        definitions with no `on_tool`. A result that is not a string is sent
        as JSON."""
        self._post({"type": "tool_result", "call_id": str(call_id), "result": _result_json(result)})

    def _post(self, message: typing.Dict[str, typing.Any]) -> None:
        if self._closed:
            raise _ended()
        self._engine._send({**message, "id": self._id})

    # -- reading -------------------------------------------------------------

    def poll(self) -> typing.List[VoiceEvent]:
        """Every event that has arrived since the last call, without waiting.
        An error the engine sends for the call is raised; the events before
        it come back first, and those after it wait for the next call."""
        events: typing.List[VoiceEvent] = []
        while True:
            item = self._next(0)
            if item is None or item is _END:
                return events
            if isinstance(item, BaseException):
                if events:
                    self._held.appendleft(item)
                    return events
                raise item
            events.append(item)

    def events(self, timeout: typing.Optional[float] = None) -> typing.Iterator[VoiceEvent]:
        """Each event as it arrives, until the call is over (its last event is
        `"voice_closed"`). `timeout` bounds the wait for any one event; None
        waits as long as the call lasts. An error the engine sends for the
        call is raised when it is reached; iterate again to carry on."""
        while True:
            item = self._next(timeout)
            if item is None or item is _END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def _next(self, timeout: typing.Optional[float]) -> typing.Any:
        """The next thing kept for the caller; None when `timeout` passed first."""
        if self._held:
            return self._held.popleft()
        if self._finished:
            return _END
        try:
            item = self._events.get_nowait() if timeout == 0 else self._events.get(timeout=timeout)
        except queue.Empty:
            return None
        if item is _END:
            self._finished = True
        return item

    def _listen(self, listener: typing.Callable[[VoiceEvent], None]) -> None:
        """Hand every event to `listener` too, on the thread reading the
        call, as it arrives (`LocalAudio` plays the audio this way)."""
        self._listeners.append(listener)

    def _unlisten(self, listener: typing.Callable[[VoiceEvent], None]) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _read(self) -> None:
        """Read this call's events until it is over."""
        try:
            while True:
                raw = self._engine._next_event(self._inbox)
                if raw is _WAKE:
                    return
                if raw is None:
                    raise self._engine._died()
                if self._route(raw):
                    return
        except Exception as error:  # noqa: BLE001 - the caller gets it, raised where it is read
            self._deliver(error)
        finally:
            self._closed = True
            self._release()
            self._deliver(_END)
            self._ended_reading.set()
            self._stop_tools()

    def _route(self, raw: typing.Dict[str, typing.Any]) -> bool:
        """Hand one engine event on. True when it is the call's last."""
        kind = _string(raw.get("type")) or ""
        if kind == "error":
            self._deliver(error_for(_string(raw.get("code")), _string(raw.get("message")) or "the voice call failed"))
            return False
        event = _event(kind, raw)
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as exc:  # noqa: BLE001 - a listener never ends the call
                log.warning("a voice call listener failed: %s", exc)
        if kind == "tool_call" and (self._on_tool is not None or event.name in self._registry):
            self._answer(event)
        if kind == "voice_closed":
            self.voice_seconds = event.voice_seconds
        if kind == "voice_notice":
            log.warning("%s", event.message or event.code or "voice call notice")
        self._deliver(event)
        return kind == "voice_closed"

    def _deliver(self, item: typing.Any) -> None:
        """Keep `item` for the caller, dropping the oldest kept when full."""
        while True:
            try:
                self._events.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._events.get_nowait()
                except queue.Empty:
                    continue
                self._dropped += 1
                if self._dropped == 1:
                    log.debug("voice call events are not being read; the oldest are dropped")

    # -- tools ---------------------------------------------------------------

    def _answer(self, event: VoiceEvent) -> None:
        """Run the caller's tool for `event` off the reading thread, so audio
        keeps flowing while it works, and send the agent its result."""
        with self._state:
            if self._tool_pool is None:
                self._tool_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_TOOL_WORKERS, thread_name_prefix="oragon-voice-tool"
                )
            pool = self._tool_pool
        try:
            pool.submit(self._run_and_answer, event)
        except RuntimeError:
            pass  # the call is over: nobody is waiting for the result

    def _run_and_answer(self, event: VoiceEvent) -> None:
        result = _run_tool(self._registry.get(event.name or ""), self._on_tool, event, self._loop)
        try:
            self.tool_result(event.call_id or "", result)
        except ApiError as error:
            log.debug("tool %s finished after the call ended: %s", event.name, error)

    def _stop_tools(self) -> None:
        with self._state:
            pool, self._tool_pool = self._tool_pool, None
        if pool is not None:
            pool.shutdown(wait=False)

    # -- ending --------------------------------------------------------------

    def close(self, timeout: typing.Optional[float] = None) -> None:
        """End the call: the turn in progress finishes, then the call closes.
        Waits for the engine to say it is over (up to `timeout` seconds, 60
        when None), then throws it away if it has not. Never raises; safe to
        call more than once. Events not yet read stay readable."""
        with self._state:
            start = not self._closed and not self._closing
            self._closing = self._closing or start
        if start:
            try:
                self._engine._send({"type": "voice_close", "id": self._id})
            except ApiError:
                self._wake()
        if not self._ended_reading.wait(_CLOSE_TIMEOUT_S if timeout is None else timeout):
            self.abort()

    def abort(self) -> None:
        """Throw the call away at once: the agent stops, nothing more is
        sent or counted. Returns at once; safe from any thread."""
        with self._state:
            if self._aborted or self._ended_reading.is_set():
                return
            self._aborted = True
            self._closed = True
        try:
            self._engine._send({"type": "voice_abort", "id": self._id})
        except ApiError:
            pass  # the connection is gone, and the call with it
        finally:
            self._wake()

    def _abort_quietly(self) -> None:
        try:
            self._engine._send({"type": "voice_abort", "id": self._id})
        except ApiError:
            pass
        finally:
            self._closed = True
            self._release()

    def _wake(self) -> None:
        self._inbox.put(_WAKE)

    def _release(self) -> None:
        with self._state:
            claim, self._claim = self._claim, None
        if claim is not None:
            claim.__exit__(None, None, None)

    def __enter__(self) -> "VoiceCall":
        return self

    def __exit__(self, kind: typing.Optional[type], *exc: typing.Any) -> None:
        # Leaving normally, or with Ctrl-C, closes; anything else throws the
        # call away rather than waiting on a turn nobody will hear.
        if kind is None or issubclass(kind, KeyboardInterrupt):
            self.close()
        else:
            self.abort()


#: The end-of-turn model used when Oragon's catalogue names none (offline,
#: before it was ever read); otherwise the catalogue's default `turn` model.
TURN_FALLBACK = "smart-turn-v3"


def _turn_model(engine: LocalEngine) -> typing.Optional[str]:
    """The end-of-turn model for smart turns, chosen as the voice model is:
    this machine's, else the catalogue's default. None for an engine on
    another machine, whose models are its operator's."""
    if engine._tcp is not None:
        return None
    from ..local.download import default_model, installed_name

    return installed_name(default_model("turn", TURN_FALLBACK))


def _fetch_turn_model(engine: LocalEngine) -> None:
    """Install the end-of-turn model before a call with smart turns opens, on
    first use where fetching is allowed. The engine finds it when the call
    opens. Never fails the call: without the model, turns end on a pause."""
    name = _turn_model(engine)
    if name is None:
        return
    from ..local.download import maybe_download_speech

    try:
        maybe_download_speech(name)
    except (ApiError, OSError) as exc:
        log.info("smart turns will end on a pause: the end-of-turn model could not be fetched (%s)", exc)


def _missing_model(engine: LocalEngine, missing: BaseException) -> typing.Optional[str]:
    """The model to fetch for a call refused for want of it: only on this
    machine's own engine, whose models the SDK installs."""
    if engine._tcp is not None or isinstance(missing, TidyUnavailableError):
        return None
    if isinstance(missing, TtsUnavailableError):
        return _tts_model(engine)
    return _speech_model(engine, None)


def _with_models(engine: LocalEngine, open_call: typing.Callable[[], VoiceCall]) -> VoiceCall:
    """Open a call, checking in when the engine asks and fetching a speech or
    voice model it lacks, once each, as `client.audio` does."""
    fetched: typing.Set[str] = set()
    while True:
        try:
            return typing.cast(VoiceCall, _checking_in(engine, open_call))
        except (SpeechUnavailableError, TtsUnavailableError) as missing:
            name = _missing_model(engine, missing)
            if name is None or name in fetched:
                raise
            fetched.add(name)
            from ..local.download import maybe_download_speech

            if maybe_download_speech(name) is None:
                raise


def _switch(value: typing.Union[bool, str]) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


def _dial_request(
    to: str,
    from_: str,
    settings: typing.Dict[str, typing.Any],
) -> typing.Dict[str, typing.Any]:
    """`voice_dial` with the settings that were set, and only those."""
    request: typing.Dict[str, typing.Any] = {"type": "voice_dial", "to": str(to), "from": str(from_)}
    tools = settings.pop("tools", None)
    if tools is not None:
        if not all(isinstance(tool, collections.abc.Mapping) for tool in tools):
            raise TypeError("a phone call's tools are tool definitions (dicts); its webhook runs them")
        request["tools"] = [dict(tool) for tool in tools]
    for name, value in settings.items():
        if value is None:
            continue
        if name in ("interruptions", "dtmf_text"):
            value = _switch(value)
        elif name == "speed":
            value = float(value)
        else:
            value = str(value)
        request[name] = value
    return request


class LocalVoiceClient:
    """Voice calls with an agent on the engine: `client.voice`."""

    def __init__(self, engine: LocalEngine):
        self._engine = engine

    def open(
        self,
        *,
        instructions: typing.Optional[str] = None,
        history: typing.Optional[typing.Sequence[typing.Any]] = None,
        tools: typing.Optional[Tools] = None,
        on_tool: typing.Optional[typing.Callable[[str, typing.Dict[str, typing.Any]], typing.Any]] = None,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        turn: typing.Optional[Turn] = None,
        interruptions: typing.Optional[typing.Union[bool, str]] = None,
        echo: Echo = "engine",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> VoiceCall:
        """Open a voice call with an agent that listens and answers out loud.

        `instructions` says who the agent is and what it does; `history` is
        the conversation so far, as messages. `voice` is one of
        `client.audio.voices()`, `speed` 1.0 is normal.

        Talk over the agent and it stops to listen; a short "mm-hm" does not
        stop it. `interruptions=False` lets it finish whatever is said.
        `turn` is how it knows you have finished: `"smart"` from how you
        sound, so a pause to think does not end your turn; `"silence"`
        after a pause; `"manual"` only when you call `call.commit()`, as a
        push-to-talk button does. A setting left unset is the engine's default.

        `tools` lets the agent act: `{name: function}`, or a list of
        functions. When it calls one, the SDK runs your function (async
        functions too) and hands the agent the result; it says something
        while it waits. For tools given as definitions, `on_tool(name, args)`
        answers, or answer the `"tool_call"` event with `call.tool_result()`.

            def find_table(people: int, time: str) -> str:
                \"\"\"Find a free table.\"\"\"
                return "a table by the window at 8pm"

            with client.voice.open(instructions="You book tables.", tools=[find_table]) as call:
                with LocalAudio(call):
                    for event in call.events():
                        ...

        Audio both ways is 16-bit mono at `sample_rate`. `echo="engine"` (the
        default) is for a speaker the microphone can hear: send what was
        played with each piece of audio (`LocalAudio` does). Use
        `echo="none"` for a headset or recorded audio.

        Raises `VoiceUnavailableError` on an engine without voice calls,
        `VoiceTrialEndedError` or `VoiceAllowanceError` once the month's
        minutes are used, and `VoiceCallLimitError` when the engine already
        holds as many calls as it may (the free trial holds one).
        """
        return self._open(instructions, history, tools, on_tool, voice, speed, turn, interruptions, echo,
                          sample_rate, None)

    def dial(
        self,
        to: str,
        from_: str,
        *,
        instructions: typing.Optional[str] = None,
        greeting: typing.Optional[str] = None,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        turn: typing.Optional[Turn] = None,
        interruptions: typing.Optional[typing.Union[bool, str]] = None,
        tools: typing.Optional[typing.Sequence[typing.Mapping[str, typing.Any]]] = None,
        webhook: typing.Optional[str] = None,
        dtmf_interrupt: typing.Optional[str] = None,
        dtmf_text: typing.Optional[bool] = None,
    ) -> str:
        """Ring a phone number; when it is answered, the agent talks with
        whoever picks up. Needs the paid engine set up for phone calls.

        `to` is the number to ring and `from_` one of your phone numbers,
        such as `"+15550100"`. `greeting` is what the agent says first; the
        other settings are as for `open()`. The call has no client here:
        its events and its tool calls go to `webhook` (or the engine's own),
        and `tools` are tool definitions that webhook runs.
        `dtmf_interrupt` is the keypad keys that stop the agent, and
        `dtmf_text=True` passes keys pressed into the conversation.

            sid = client.voice.dial("+15550100", "+15550199",
                                    greeting="Hello, this is the clinic.")

        Returns the call's id from the phone carrier. Raises
        `PaidPlanRequiredError` on an engine or plan without phone calls,
        and `VoiceDialError` when the carrier will not place the call.
        """
        request = _dial_request(to, from_, {
            "instructions": instructions, "greeting": greeting, "voice": voice, "speed": speed,
            "turn": turn, "interruptions": interruptions, "tools": tools, "webhook": webhook,
            "dtmf_interrupt": dtmf_interrupt, "dtmf_text": dtmf_text,
        })
        answer = self._engine.control(request)
        return _string(answer.get("call_sid")) or ""

    def _open(
        self,
        instructions: typing.Optional[str],
        history: typing.Optional[typing.Sequence[typing.Any]],
        tools: typing.Optional[Tools],
        on_tool: typing.Optional[typing.Callable[[str, typing.Dict[str, typing.Any]], typing.Any]],
        voice: typing.Optional[str],
        speed: typing.Optional[float],
        turn: typing.Optional[str],
        interruptions: typing.Optional[typing.Union[bool, str]],
        echo: str,
        sample_rate: int,
        loop: typing.Optional[asyncio.AbstractEventLoop],
    ) -> VoiceCall:
        if on_tool is not None and not callable(on_tool):
            raise TypeError("on_tool must be a function taking (name, args)")
        definitions, registry = _tools(tools)
        engine = self._engine
        if "voice_agent" not in engine.features():
            raise VoiceUnavailableError(body=NO_VOICE)
        # The caller's settings and only those: an unset one is the engine's
        # to choose.
        request: typing.Dict[str, typing.Any] = {
            "echo": str(echo),
            "rate_in": int(sample_rate),
            "rate_out": int(sample_rate),
        }
        if instructions is not None:
            request["instructions"] = str(instructions)
        if history:
            request["history"] = [_to_wire(message) for message in history]
        if definitions:
            request["tools"] = definitions
        if voice is not None:
            request["voice"] = str(voice)
        if speed is not None:
            request["speed"] = float(speed)
        if turn is not None:
            request["turn"] = str(turn)
        if interruptions is not None:
            request["interruptions"] = _switch(interruptions)
        if turn in (None, "smart"):
            _fetch_turn_model(engine)
        return _with_models(engine, lambda: VoiceCall(engine, request, registry, on_tool, loop))


class AsyncVoiceCall:
    """`VoiceCall` for asyncio. Iterate it for events until the call is over."""

    def __init__(
        self,
        open_call: typing.Callable[[asyncio.AbstractEventLoop], VoiceCall],
        executor: "concurrent.futures.Executor",
    ):
        self._open = open_call
        self._call: typing.Optional[VoiceCall] = None
        self._executor = executor

    async def _opened(self) -> "AsyncVoiceCall":
        if self._call is None:
            from ..local.aio import _in_thread

            loop = asyncio.get_running_loop()
            self._call = await _in_thread(lambda: self._open(loop), self._executor)
        return self

    def __await__(self) -> typing.Generator[typing.Any, None, "AsyncVoiceCall"]:
        return self._opened().__await__()

    @property
    def _live(self) -> VoiceCall:
        if self._call is None:
            raise LocalEngineError(body="this voice call has not been opened; enter or await it first",
                                   code="voice_closed")
        return self._call

    @property
    def closed(self) -> bool:
        return self._call is not None and self._call.closed

    @property
    def settings(self) -> typing.Dict[str, typing.Any]:
        """`VoiceCall.settings`."""
        return self._live.settings

    @property
    def voice(self) -> typing.Optional[str]:
        """`VoiceCall.voice`."""
        return self._live.voice

    @property
    def sample_rate(self) -> int:
        """`VoiceCall.sample_rate`."""
        return self._live.sample_rate

    @property
    def voice_seconds(self) -> typing.Optional[float]:
        """`VoiceCall.voice_seconds`."""
        return self._live.voice_seconds

    async def _run(self, call: typing.Callable[[], typing.Any]) -> typing.Any:
        from ..local.aio import _in_thread

        return await _in_thread(call, self._executor)

    async def send(
        self,
        mic: typing.Union[bytes, bytearray, memoryview],
        played: typing.Optional[typing.Union[bytes, bytearray, memoryview]] = None,
    ) -> None:
        """`VoiceCall.send`."""
        call = self._live
        await self._run(lambda: call.send(mic, played))

    async def mark(self, reply: int, played_samples: int) -> None:
        """`VoiceCall.mark`."""
        call = self._live
        await self._run(lambda: call.mark(reply, played_samples))

    async def say(self, text: str, *, interruptible: bool = True) -> None:
        """`VoiceCall.say`."""
        call = self._live
        await self._run(lambda: call.say(text, interruptible=interruptible))

    async def interrupt(self) -> None:
        """`VoiceCall.interrupt`."""
        await self._run(self._live.interrupt)

    async def commit(self) -> None:
        """`VoiceCall.commit`."""
        await self._run(self._live.commit)

    async def tool_result(self, call_id: str, result: typing.Any) -> None:
        """`VoiceCall.tool_result`."""
        call = self._live
        await self._run(lambda: call.tool_result(call_id, result))

    def poll(self) -> typing.List[VoiceEvent]:
        """`VoiceCall.poll`."""
        return self._live.poll()

    async def close(self, timeout: typing.Optional[float] = None) -> None:
        """`VoiceCall.close`, off the event loop."""
        if self._call is not None:
            call = self._call
            await self._run(lambda: call.close(timeout))

    async def abort(self) -> None:
        """`VoiceCall.abort`."""
        if self._call is not None:
            await self._run(self._call.abort)

    def __aiter__(self) -> typing.AsyncIterator[VoiceEvent]:
        from ..local.aio import _aiter

        return _aiter(self._live.events(), self._executor)

    async def __aenter__(self) -> "AsyncVoiceCall":
        return await self._opened()

    async def __aexit__(self, kind: typing.Optional[type], *exc: typing.Any) -> None:
        if self._call is not None:
            call = self._call
            await self._run(lambda: call.__exit__(kind))


class AsyncLocalVoiceClient:
    """`LocalVoiceClient` for asyncio: `client.voice` on `AsyncOragon`."""

    def __init__(self, sync: LocalVoiceClient, executor: "concurrent.futures.Executor"):
        self._sync = sync
        self._executor = executor

    def open(
        self,
        *,
        instructions: typing.Optional[str] = None,
        history: typing.Optional[typing.Sequence[typing.Any]] = None,
        tools: typing.Optional[Tools] = None,
        on_tool: typing.Optional[typing.Callable[[str, typing.Dict[str, typing.Any]], typing.Any]] = None,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        turn: typing.Optional[Turn] = None,
        interruptions: typing.Optional[typing.Union[bool, str]] = None,
        echo: Echo = "engine",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> AsyncVoiceCall:
        """`LocalVoiceClient.open`, for asyncio: the same settings. The call
        opens when entered or awaited, and async tool functions run on your
        event loop:

            async with client.voice.open(instructions="You book tables.") as call:
                with LocalAudio(call):
                    async for event in call:
                        ...
        """
        return AsyncVoiceCall(
            lambda loop: self._sync._open(instructions, history, tools, on_tool, voice, speed, turn,
                                          interruptions, echo, sample_rate, loop),
            self._executor,
        )

    async def dial(
        self,
        to: str,
        from_: str,
        *,
        instructions: typing.Optional[str] = None,
        greeting: typing.Optional[str] = None,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        turn: typing.Optional[Turn] = None,
        interruptions: typing.Optional[typing.Union[bool, str]] = None,
        tools: typing.Optional[typing.Sequence[typing.Mapping[str, typing.Any]]] = None,
        webhook: typing.Optional[str] = None,
        dtmf_interrupt: typing.Optional[str] = None,
        dtmf_text: typing.Optional[bool] = None,
    ) -> str:
        """`LocalVoiceClient.dial`, for asyncio."""
        from ..local.aio import _in_thread

        sync = self._sync
        return await _in_thread(
            lambda: sync.dial(to, from_, instructions=instructions, greeting=greeting, voice=voice, speed=speed,
                              turn=turn, interruptions=interruptions, tools=tools, webhook=webhook,
                              dtmf_interrupt=dtmf_interrupt, dtmf_text=dtmf_text),
            self._executor,
        )


class _NoVoice:
    """`client.voice` where there is no engine on this machine to hold a call."""

    def __getattr__(self, name: str) -> typing.Any:
        raise VoiceUnavailableError(body="voice calls run on the local engines only")


def _sync_call(call: typing.Union[VoiceCall, AsyncVoiceCall]) -> VoiceCall:
    """The `VoiceCall` behind either kind of call."""
    if isinstance(call, AsyncVoiceCall):
        return call._live
    if isinstance(call, VoiceCall):
        return call
    raise TypeError("expected a call from client.voice.open()")
