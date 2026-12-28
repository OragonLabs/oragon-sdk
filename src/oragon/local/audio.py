"""Speech on the local engine: `client.audio`.

Two calls. `transcribe` turns a recording into a `Transcript`. `live` opens a
session that takes audio as it is captured and hands back transcripts as the
speaker talks (partial, eager and final) for captions, dictation and voice
agents.

The engine does the work (voice detection, batching, the model), so this
module only carries audio in and events out, over the same connection chat
uses. A missing speech model is fetched on first use, through the licence
server, where downloads are allowed.
"""

import base64
import concurrent.futures
import contextlib
import os
import queue
import threading
import time
import typing
import uuid
from pathlib import Path

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .._messages import warn
from ..schema.speech import LiveEvent, LiveSettings, Segment, Speech, SpeechUpdate, TranscribeProgress, Transcript
from ..types.local_models import SpeechModel, SpeechModels
from .engine import LocalEngine, _resolve_binary
from .errors import (
    CheckinRequiredError,
    EngineBusyError,
    EngineDiedError,
    EngineTimeoutError,
    LiveSessionEndedError,
    LocalEngineError,
    MalformedRequestError,
    SpeechOutUnavailableError,
    SpeechUnavailableError,
    TidyUnavailableError,
    TtsError,
    TtsUnavailableError,
    error_for,
)

log = _root_logger.getChild("audio")

#: What a caller may pass as audio: a path, an encoded file's bytes (or raw
#: PCM with `sample_rate`), or an open binary file.
AudioInput = typing.Union[str, "os.PathLike[str]", bytes, bytearray, memoryview, typing.BinaryIO]

#: How a live session decides an utterance is over: `"auto"` ends it on a
#: pause, `"dictation"` on a longer pause, `"manual"` only on `commit()`.
TurnDetection = typing.Literal["auto", "dictation", "manual"]

NO_SPEECH_SUPPORT = (
    "this engine cannot transcribe: its speech runtime is not installed. "
    "Reinstall or upgrade the SDK; contact support if this persists."
)


NO_SPEECH_OUT = (
    "this engine does not speak text: it is older than Oragon's text to speech, or was "
    "built without it. Upgrade the SDK; a client built with base_url= speaks through any "
    "server that has /v1/audio/speech"
)

#: What the engine speaks at: 16-bit mono PCM, 24,000 samples a second.
_SPEECH_RATE = 24000


def _b64(data: bytes) -> str:
    return base64.b64encode(bytes(data)).decode("ascii")


def _audio_payload(
    engine: LocalEngine,
    audio: AudioInput,
    sample_rate: typing.Optional[int],
    format: typing.Optional[str],
) -> typing.Dict[str, typing.Any]:
    """The `audio` object of a transcribe request.

    A path is passed as a path only to this process's own engine, which runs
    as the same user on the same machine; a shared or remote engine is sent
    the bytes, because a path names a file it may not be able to read.
    """
    if isinstance(audio, (str, os.PathLike)):
        path = Path(audio).expanduser().resolve()
        hint = format or path.suffix.lstrip(".") or None
        if _own_engine(engine):
            return {"path": str(path), "format": hint}
        return {"data": _b64(path.read_bytes()), "format": hint}
    data = audio.read() if hasattr(audio, "read") else audio
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("audio must be a path, bytes, or a binary file opened with 'rb'")
    if sample_rate is not None:
        return {"pcm16": _b64(data), "sample_rate": int(sample_rate)}
    return {"data": _b64(data), "format": format}


def _segments(event: typing.Dict[str, typing.Any]) -> typing.List[Segment]:
    return [
        Segment(float(s.get("start", 0.0)), float(s.get("end", 0.0)), str(s.get("text", "")))
        for s in event.get("segments") or ()
        if isinstance(s, dict)
    ]


class CancelToken:
    """Stops a transcription from any thread.

        stop = CancelToken()          # stop.cancel() from a Cancel button
        client.audio.transcribe("meeting.m4a", cancel=stop)

    The engine stops at once: nothing more is transcribed or counted toward
    the speech allowance, and `transcribe` raises
    `TranscriptionCancelledError`. Cancelling before it starts stops it before
    any audio is read; cancelling one that has finished does nothing.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._running: typing.Optional[typing.Tuple[LocalEngine, str]] = None

    def cancel(self) -> None:
        """Stop the transcription this token was given to."""
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            running = self._running
        if running is not None:
            _send_cancel(*running)

    @property
    def cancelled(self) -> bool:
        """Whether `cancel()` has been called."""
        return self._cancelled

    @contextlib.contextmanager
    def _attached(self, engine: LocalEngine, request_id: str) -> typing.Iterator[None]:
        """Point the token at request `request_id`, already sent, while it runs."""
        with self._lock:
            self._running = (engine, request_id)
            cancelled = self._cancelled
        if cancelled:
            _send_cancel(engine, request_id)
        try:
            yield
        finally:
            with self._lock:
                self._running = None


def _send_cancel(engine: LocalEngine, request_id: str) -> None:
    try:
        engine._send({"type": "transcribe_cancel", "id": request_id})
    except LocalEngineError:
        pass  # The engine is gone, and its work with it.


def _transcribe_request(
    engine: LocalEngine,
    payload: typing.Dict[str, typing.Any],
    on_progress: typing.Optional[typing.Callable[[TranscribeProgress], None]],
    cancel: typing.Optional[CancelToken],
) -> typing.Dict[str, typing.Any]:
    """One `transcribe` round trip, reporting progress and listening for a
    cancel. Without either it is `engine.control`."""
    if on_progress is None and cancel is None:
        return engine.control(payload)
    engine.start()
    request_id = uuid.uuid4().hex
    payload = {**payload, "id": request_id, **({"progress": True} if on_progress else {})}
    attached = cancel._attached(engine, request_id) if cancel else contextlib.nullcontext()
    with engine._waiting_on(request_id) as inbox:
        engine._send(payload)
        with attached:
            while True:
                # Each progress event is the engine alive and working, so the
                # timeout counts from the last one.
                event = engine._next_event(inbox, engine._deadline())
                if event.get("type") != "transcribe_progress":
                    break
                if on_progress is not None:
                    on_progress(TranscribeProgress(float(event.get("seconds", 0.0)), _segments(event)))
    if event.get("type") == "error":
        raise error_for(event.get("code"), event.get("message", "unknown local engine error"))
    return event


def _transcript(event: typing.Dict[str, typing.Any]) -> Transcript:
    segments = _segments(event)
    return Transcript(
        text=str(event.get("text", "")),
        segments=segments,
        duration=float(event.get("duration", 0.0)),
        speech_seconds=float(event.get("speech_seconds", 0.0)),
    )


# A long recording can need more than one check-in; past this many, the
# month's free speech is spent and the engine says so.
_MAX_CHECKINS = 4


def _with_model(
    engine: LocalEngine,
    model: typing.Optional[str],
    call: typing.Callable[[], typing.Any],
) -> typing.Any:
    """Run a speech call, fetching the speech model once if the engine lacks
    it, and checking in for free speech when the engine asks.

    Only for an engine on this machine: a remote engine's models are its
    operator's to install, and its budget is its own machine's.
    """
    if "speech" not in engine.features():
        raise SpeechUnavailableError(body=NO_SPEECH_SUPPORT)
    if engine._tcp is None and model is not None:
        from .download import refresh_speech_model

        refresh_speech_model(model)
    try:
        return _checking_in(engine, call)
    except SpeechUnavailableError:
        if engine._tcp is not None or model is None:
            raise
        from .download import maybe_download_speech

        if maybe_download_speech(model) is None:
            raise
        return _checking_in(engine, call)


#: The tidy model used when Oragon's catalogue names none (offline, before
#: it was ever read); otherwise the catalogue's default, as for speech.
TIDY_FALLBACK = "oragon-tidy-english"


def _speech_model(engine: LocalEngine, model: typing.Optional[SpeechModels]) -> typing.Optional[str]:
    """The speech model a call names: the one given, else this machine's
    default (`download.default_model`, which follows Oragon's catalogue and
    never swaps a model in use), under the name it is installed as. None for
    a remote engine asked for no model: its models are its operator's."""
    if model is None and engine._tcp is not None:
        return None
    from .download import default_model, installed_name

    return installed_name(str(model) if model is not None else default_model("speech", str(SpeechModel.ENGLISH_V2)))


#: The voice model used when Oragon's catalogue names none (offline, before
#: it was ever read); otherwise the catalogue's default `tts` model.
TTS_FALLBACK = "kokoro-82m"


def _tts_model(engine: LocalEngine) -> typing.Optional[str]:
    """The voice model a speak call names, chosen as `_speech_model` chooses:
    this machine's, else the catalogue's default. None for a remote engine,
    whose models are its operator's."""
    if engine._tcp is not None:
        return None
    from .download import default_model, installed_name

    return installed_name(default_model("tts", TTS_FALLBACK))


def _tidy_model(engine: LocalEngine) -> typing.Optional[str]:
    """The tidy model a call names, chosen as `_speech_model` chooses."""
    if engine._tcp is not None:
        return None
    from .download import default_model, installed_name

    return installed_name(default_model("tidy", TIDY_FALLBACK))


def _own_engine(engine: LocalEngine) -> bool:
    """This process's own engine: not a shared daemon, not on another machine."""
    return engine._socket_path is None and engine._tcp is None


def _wait_until_idle(engine: LocalEngine, wait: float) -> None:
    """Return once no request is running on `engine` (a live session counts
    until it closes); `EngineBusyError` after `wait` seconds."""
    deadline = time.monotonic() + wait
    while True:
        with engine._waiters_lock:
            busy = bool(engine._waiters)
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise EngineBusyError(
                body="speech is in use, so the update waits for it: try again once it has finished"
            )
        time.sleep(0.1)


def _breaks_speech(exc: BaseException) -> bool:
    """Whether a failure trying new speech files means they do not work (the
    model would not load or the engine would not run), rather than something
    the files cannot help (no speech hours left, a busy engine, no network)."""
    if isinstance(exc, (SpeechUnavailableError, EngineDiedError, OSError)):
        return True
    if isinstance(exc, LocalEngineError):
        return exc.error_code in (None, "speech_failed", "no_speech_model", "no_tidy_model", "engine_died")
    return False


def _with_tidy_model(engine: LocalEngine, call: typing.Callable[[typing.Optional[str]], typing.Any]) -> typing.Any:
    """Run a tidy call with the tidy model it names (`_tidy_model`), fetching
    that model once if the engine lacks it."""
    if "speech" not in engine.features():
        raise SpeechUnavailableError(body=NO_SPEECH_SUPPORT)
    model = _tidy_model(engine)
    if model is None:
        return call(None)
    from .download import maybe_download_speech, refresh_speech_model

    refresh_speech_model(model)
    try:
        return _checking_in(engine, lambda: call(model))
    except TidyUnavailableError:
        if maybe_download_speech(model) is None:
            raise
        return _checking_in(engine, lambda: call(model))


def _checking_in(engine: LocalEngine, call: typing.Callable[[], typing.Any]) -> typing.Any:
    """Run `call`, checking in and running it again while the engine asks for one.

    Through the running engine (`engine.control`): a free sealed model's key
    comes with the check-in, and only the engine that asked can open it."""
    from .. import _consent
    from .._checkin import check_in, tell_speech_trial_once

    for _ in range(_MAX_CHECKINS):
        try:
            return call()
        except CheckinRequiredError:
            if engine._tcp is not None:
                raise
            _consent.require_for_speech(engine._license_key)
            if not check_in(_resolve_binary(), reason="speech", control=engine.control,
                            key=engine._license_key):
                # The server could not be reached. The engine asks again about
                # a refusal it holds once an hour, and has now recorded this
                # ask, so running the call once more gives the caller the
                # refusal's own words (the month spent, a pause) rather than a
                # bare "check in"; with nothing held it is the same error.
                return call()
            tell_speech_trial_once(engine._license_key)
    return call()


class LocalAudioClient:
    """Speech to text on the engine: `client.audio`."""

    def __init__(self, engine: LocalEngine):
        self._engine = engine

    def transcribe(
        self,
        audio: AudioInput,
        *,
        model: typing.Optional[SpeechModels] = None,
        sample_rate: typing.Optional[int] = None,
        format: typing.Optional[str] = None,
        numbers: typing.Union[bool, typing.Dict[str, typing.Any], None] = None,
        on_progress: typing.Optional[typing.Callable[[TranscribeProgress], None]] = None,
        cancel: typing.Optional[CancelToken] = None,
        vocabulary: typing.Optional[typing.Sequence[str]] = None,
    ) -> Transcript:
        """Transcribe a recording.

        `audio` is a path, an encoded file's bytes (WAV, MP3, M4A, FLAC, Ogg,
        or Opus, such as a WhatsApp voice note), or an open binary file. Raw 16-bit
        mono PCM works too: pass its bytes with `sample_rate`. `format` names
        the encoding when nothing else does ("opus", "mp3").

            transcript = client.audio.transcribe("voice-note.opus")
            print(transcript.text)
            for segment in transcript.segments:
                print(f"{segment.start:.1f}s  {segment.text}")

        Raises `AudioError` for audio that cannot be read,
        `SpeechAllowanceError` once this month's free speech is used, and
        `CheckinRequiredError` when free speech needs a check-in this device
        could not make (it is offline).

        `numbers` decides how numbers are written: None (the default) leaves it
        to the engine, which writes them as digits ("twelve hundred naira" →
        "1,200 naira", "zero eight zero three …" → "0803…", "seven point five
        percent" → "7.5%"); False keeps the model's own words; a dict changes
        settings, e.g. `{"group_sep": ""}` for "1200", `{"scale_words": False}`
        for "1,500,000" instead of "1.5 million".

        For long recordings: `on_progress` is called, on this thread, each
        time the engine is further through, with a `TranscribeProgress` (the
        seconds done and the segments finished since), so text can show as it
        goes; `cancel` takes a `CancelToken` whose `cancel()` stops it from any
        thread, raising `TranscriptionCancelledError`.

            stop = CancelToken()
            transcript = client.audio.transcribe(
                "meeting.m4a", cancel=stop, on_progress=lambda p: print(f"{p.seconds:.0f}s done"))

        `vocabulary` lists names and terms to favour (up to 100 phrases of up
        to 64 characters), such as ["Adebayo", "Paystack"]: when the model
        hears something close to one, it writes that instead of the nearest
        common words. A word the model gave no real chance to is never put in.
        """
        model = _speech_model(self._engine, model)
        payload = {
            "type": "transcribe",
            "model": model,
            "audio": _audio_payload(self._engine, audio, sample_rate, format),
            **_numbers_option(numbers),
            **_vocabulary_option(vocabulary),
        }
        return _transcript(_with_model(
            self._engine, model, lambda: _transcribe_request(self._engine, payload, on_progress, cancel)))

    def speak(
        self,
        text: str,
        *,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        model: typing.Optional[str] = None,
        format: str = "pcm",
    ) -> Speech:
        """Speak `text` on the engine and return the audio as a `Speech`.

        With the default `format="pcm"` the audio is raw 16-bit mono samples
        at `speech.sample_rate` (24000); `"wav"` gives a WAV file, and
        `speech.save("hello.wav")` writes one either way. `voice` is one of
        the engine's voices (`voices()` lists them; the free trial has two),
        `speed` 1.0 is normal. Numbers, dates and amounts are read as people
        say them.

            speech = client.audio.speak("Your order ships on March 3rd.")
            speech.save("order.wav")

        Raises `TtsUnavailableError` when the engine has no voice model,
        `SpeechOutUnavailableError` on an engine older than text to speech,
        `TtsAllowanceError` once the month's text-to-speech minutes are used,
        and `PaidPlanRequiredError` for a voice the plan does not include.
        `model` is accepted for the same call on every client; this engine
        has one voice model.
        """
        for item in self.speak_stream(text, voice=voice, speed=speed, model=model, format=format):
            if isinstance(item, Speech):
                return item
        raise TtsError(body="the engine sent no audio")  # speak_stream ends with a Speech

    def speak_stream(
        self,
        text: str,
        *,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        model: typing.Optional[str] = None,
        format: str = "pcm",
    ) -> typing.Iterator[typing.Union[bytes, Speech]]:
        """`speak`, piece by piece: yields 16-bit PCM `bytes` as the engine
        makes them (the first clause first, then a sentence at a time), so
        playback can start before the whole text is said, then the whole
        `Speech` last.

            for piece in client.audio.speak_stream("Hello there. How can I help?"):
                if isinstance(piece, bytes):
                    speaker.write(piece)
        """
        if not isinstance(text, str) or not text.strip():
            raise MalformedRequestError(body="there is no text to speak")
        format = str(format or "pcm").lower()
        if format not in ("pcm", "wav"):
            raise MalformedRequestError(body=f"the engine speaks pcm or wav audio, not {format!r}")
        if "tts" not in self._engine.features():
            raise SpeechOutUnavailableError(body=NO_SPEECH_OUT)
        payload: typing.Dict[str, typing.Any] = {"type": "speak", "text": text}
        if voice is not None:
            payload["voice"] = str(voice)
        if speed is not None:
            payload["speed"] = float(speed)
        voice_model = model or _tts_model(self._engine)
        if voice_model:
            payload["model"] = str(voice_model)
        return self._speaking(payload, format, voice)

    def _speaking(
        self, payload: typing.Dict[str, typing.Any], format: str, voice: typing.Optional[str]
    ) -> typing.Iterator[typing.Union[bytes, Speech]]:
        engine = self._engine
        pieces: typing.List[bytes] = []
        rate = _SPEECH_RATE
        for attempt in range(_MAX_CHECKINS + 1):
            try:
                for pcm, piece_rate in _speak_events(engine, payload):
                    rate = piece_rate
                    pieces.append(pcm)
                    yield pcm
                break
            except CheckinRequiredError:
                # Free text to speech runs on minutes the engine collects when
                # it checks in, and a free voice model's key comes with it;
                # the refusal comes before any audio.
                if pieces or engine._tcp is not None or attempt == _MAX_CHECKINS:
                    raise
                from .. import _consent
                from .._checkin import check_in, tell_speech_trial_once

                _consent.require_for_speech(engine._license_key)
                if check_in(_resolve_binary(), reason="speech", control=engine.control, key=engine._license_key):
                    tell_speech_trial_once(engine._license_key, kind="tts")
            except TtsUnavailableError:
                # No voice model on this machine yet: fetched once, on first
                # use, where fetching is allowed, as the speech model is.
                model = payload.get("model")
                if pieces or engine._tcp is not None or not model or attempt == _MAX_CHECKINS:
                    raise
                from .download import maybe_download_speech

                if maybe_download_speech(str(model)) is None:
                    raise
        speech = Speech(b"".join(pieces), rate, "pcm", voice)
        if format == "wav":
            speech = Speech(speech.to_wav(), rate, "wav", voice)
        yield speech

    def voices(self) -> typing.List[str]:
        """The voices `speak` may use on this engine under its plan (the
        free trial has two), its default first."""
        if "tts" not in self._engine.features():
            raise SpeechOutUnavailableError(body=NO_SPEECH_OUT)
        event = self._engine.control({"type": "speak_voices"})
        default = event.get("default")
        names = [str(v) for v in event.get("voices") or [] if isinstance(v, str)]
        return sorted(names, key=lambda name: name != default)

    def tidy(
        self,
        text: str,
        *,
        fillers: bool = True,
        repeats: bool = True,
        sentences: bool = True,
        paragraphs: bool = True,
    ) -> str:
        """Make a transcript easier to read, without changing what was said.

        `fillers` removes sounds that carry no meaning ("um", "uh");
        `repeats` removes stutters, a word said again by stumbling; `sentences`
        ends sentences that run on; `paragraphs` breaks the text where the
        topic changes, with a blank line. Each is on unless turned off. Every
        other word comes back exactly as it was, in order: nothing is reworded
        or dropped, and repeats a speaker meant are kept.

            text = client.audio.transcribe("note.m4a").text
            print(client.audio.tidy(text))

        The tidy model is downloaded the first time it is needed, where
        downloads are allowed (`python -m oragon models` names it, and
        `python -m oragon download <name>` fetches it ahead of time).
        """
        payload = {"type": "tidy", "text": text, "fillers": fillers, "repeats": repeats,
                   "sentences": sentences, "paragraphs": paragraphs}
        event = _with_tidy_model(self._engine, lambda model: self._engine.control(
            {**payload, **({"model": model} if model else {})}))
        return str(event.get("text", text))

    def updates(self) -> typing.List[SpeechUpdate]:
        """Newer releases of the speech files on this machine (the default
        speech model and the tidy model the SDK fetched), for your application
        to offer as an update: their size, and the version and notes when
        Oragon gives them. Asks Oragon's download service; fetches nothing.
        Empty when they are current, or when the engine is shared or remote
        (its files are its operator's).

            for update in client.audio.updates():
                print(update.name, update.bytes // 1_000_000, "MB", update.notes)
        """
        if not _own_engine(self._engine):
            return []
        from .download import newer_speech_release

        found = (newer_speech_release(name) for name in (_speech_model(self._engine, None), _tidy_model(self._engine))
                 if name)
        return [update for update in found if update is not None]

    def update(
        self,
        progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
        *,
        wait: float = 60.0,
    ) -> typing.List[SpeechUpdate]:
        """Fetch what `updates()` offers and switch to it: call this when the
        user chooses to update, never on its own.

        Each file is fetched beside the copy in use, which keeps working
        meanwhile. Then, once no request is running on the engine (waiting up
        to `wait` seconds, else `EngineBusyError` and nothing switched), the
        new files are put in place, the engine is restarted on them and tried
        with a moment of silence. If they do not work, the previous files are
        put back and the error raised. The previous copy is kept as the
        fallback. Returns what was updated.
        """
        updates = self.updates()
        if not updates:
            return updates
        from . import download

        for update in updates:
            download.stage_speech(update.name, progress=progress)
        _wait_until_idle(self._engine, wait)
        swapped: typing.List[str] = []
        try:
            for update in updates:
                download.swap_in_speech(update.name)
                swapped.append(update.name)
            # Started again on the next call, on the new files.
            self._engine.close()
            self._try_speech_files(updates)
        except Exception as exc:
            if swapped and not _breaks_speech(exc):
                warn(log, "speech_update_untried", "could not try the new speech files now (%s); keeping them", exc)
                return updates
            for name in swapped:
                download.swap_back_speech(name)
            self._engine.close()
            raise LocalEngineError(
                body=f"the new speech files did not work, so the previous ones are in use again: {exc}",
                code=getattr(exc, "error_code", None) or "speech_failed",
            ) from exc
        log.info("now on the new speech files")
        return updates

    def _try_speech_files(self, updates: typing.Sequence[SpeechUpdate]) -> None:
        """A moment of silence through the speech model, and a short text
        through the tidy model, for whichever of them was updated."""
        names = {update.name for update in updates}
        if _speech_model(self._engine, None) in names:
            self.transcribe(bytes(16_000), sample_rate=16_000)
        if _tidy_model(self._engine) in names:
            self.tidy("Hello there.")

    def live(
        self,
        *,
        model: typing.Optional[SpeechModels] = None,
        sample_rate: int = 16000,
        partials: bool = False,
        eager: bool = True,
        turn_detection: typing.Optional[TurnDetection] = None,
        silence_ms: typing.Optional[int] = None,
        prefix_padding_ms: typing.Optional[int] = None,
        vad_threshold: typing.Optional[float] = None,
        max_utterance_ms: typing.Optional[int] = None,
        numbers: typing.Union[bool, typing.Dict[str, typing.Any], None] = None,
        vocabulary: typing.Optional[typing.Sequence[str]] = None,
    ) -> "LiveSession":
        """Open a live session: send audio as it is captured, read transcripts
        as the speaker talks.

        Audio is 16-bit mono PCM at `sample_rate`, sent in chunks of any size
        (100 ms is typical). `partials=True` adds live captions while each
        utterance is in progress; they cost a transcription each, so they are
        off unless asked for. `eager` transcripts arrive the moment the
        speaker pauses, so a reply can start before the pause is confirmed as
        the end.

            with client.audio.live(partials=True) as session:
                for chunk in microphone():
                    session.send(chunk)
                    for event in session.poll():
                        if event.type == "final":
                            print(event.text)

        `turn_detection` decides when an utterance is over: `"auto"` (the
        default) on a 500 ms pause, `"dictation"` on a 1000 ms one, and
        `"manual"` only when you call `commit()` or `close()`, as a
        push-to-talk button does. The rest tune it, and each is left to the
        engine's default unless set: `silence_ms` (100 to 5000), the pause that
        ends an utterance; `prefix_padding_ms` (0 to 1000), audio kept from
        before speech starts; `vad_threshold` (0.1 to 0.9), how sure the voice
        detector must be; `max_utterance_ms` (1000 to 30000), the longest one
        utterance runs before it is cut at its quietest moment. A value out of
        range is refused as the session opens (`LocalEngineError`, code
        `"malformed_request"`); `session.settings` says what the session runs
        with.

        A session holds one speech lane while it is open. Opening one when
        every lane is busy raises `EngineBusyError` at once rather than
        waiting: a live caller cannot be kept waiting for a lane.

        `numbers` decides how numbers are written in partials, eager transcripts and finals: None (the default) leaves it
        to the engine, which writes them as digits ("twelve hundred naira" →
        "1,200 naira", "zero eight zero three …" → "0803…", "seven point five
        percent" → "7.5%"); False keeps the model's own words; a dict changes
        settings, e.g. `{"group_sep": ""}` for "1200", `{"scale_words": False}`
        for "1,500,000" instead of "1.5 million".

        `vocabulary` lists names and terms to favour, as in `transcribe`.
        """
        options = _live_options(turn_detection, silence_ms, prefix_padding_ms, vad_threshold, max_utterance_ms)
        options.update(_numbers_option(numbers))
        options.update(_vocabulary_option(vocabulary))
        model = _speech_model(self._engine, model)
        return _with_model(
            self._engine,
            model,
            lambda: LiveSession(self._engine, model, sample_rate, partials, eager, options),
        )


def _speak_events(
    engine: LocalEngine, payload: typing.Dict[str, typing.Any]
) -> typing.Iterator[typing.Tuple[bytes, int]]:
    """One `speak` round trip: each piece of audio as it arrives, with its
    sample rate, until the engine says it is done. Errors arrive as the typed
    exception for their code."""
    engine.start()
    request_id = uuid.uuid4().hex
    with engine._waiting_on(request_id) as inbox:
        engine._send({**payload, "id": request_id})
        while True:
            event = engine._next_event(inbox, engine._deadline())
            kind = event.get("type")
            if kind == "speak_audio":
                yield base64.b64decode(event.get("pcm") or ""), int(event.get("rate") or _SPEECH_RATE)
            elif kind == "speak_done":
                return
            elif kind == "error":
                raise error_for(event.get("code"), event.get("message", "unknown local engine error"))


def _vocabulary_option(vocabulary: typing.Optional[typing.Sequence[str]]) -> typing.Dict[str, typing.Any]:
    """The `vocabulary` option as the engine takes it, or nothing when empty."""
    if isinstance(vocabulary, str):
        raise TypeError("vocabulary is a list of phrases, not one string")
    phrases = [str(p) for p in vocabulary or ()]
    return {"vocabulary": phrases} if phrases else {}


def _numbers_option(numbers: typing.Union[bool, typing.Dict[str, typing.Any], None]) -> typing.Dict[str, typing.Any]:
    """The `numbers` option as the engine takes it, or nothing when unset (the
    engine's own setting applies)."""
    if numbers is None:
        return {}
    if isinstance(numbers, bool):
        return {"numbers": numbers}
    if isinstance(numbers, dict):
        return {"numbers": dict(numbers)}
    raise TypeError("numbers must be None, True, False or a dict of number settings")


def _live_options(
    turn_detection: typing.Optional[str],
    silence_ms: typing.Optional[int],
    prefix_padding_ms: typing.Optional[int],
    vad_threshold: typing.Optional[float],
    max_utterance_ms: typing.Optional[int],
) -> typing.Dict[str, typing.Any]:
    """The turn detection options the caller set, and only those: an option
    left unset is not sent, so the engine's default applies. Ranges are the
    engine's to hold, so the SDK refuses exactly what it refuses."""
    options = {
        "turn_detection": None if turn_detection is None else str(turn_detection),
        "silence_ms": None if silence_ms is None else int(silence_ms),
        "prefix_padding_ms": None if prefix_padding_ms is None else int(prefix_padding_ms),
        "vad_threshold": None if vad_threshold is None else float(vad_threshold),
        "max_utterance_ms": None if max_utterance_ms is None else int(max_utterance_ms),
    }
    return {name: value for name, value in options.items() if value is not None}


# What an engine event carries, read tolerantly: a field missing, null or of
# the wrong type is None, never a failed session (bool is not a number here).
def _whole(value: typing.Any) -> typing.Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: typing.Any) -> typing.Optional[float]:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _string(value: typing.Any) -> typing.Optional[str]:
    return value if isinstance(value, str) else None


def _flag(value: typing.Any) -> typing.Optional[bool]:
    return value if isinstance(value, bool) else None


def _settings(raw: typing.Any) -> LiveSettings:
    """`live_opened`'s `settings`; an engine that reports none gives all None."""
    if not isinstance(raw, dict):
        return LiveSettings()
    return LiveSettings(
        turn_detection=_string(raw.get("turn_detection")),
        silence_ms=_whole(raw.get("silence_ms")),
        prefix_padding_ms=_whole(raw.get("prefix_padding_ms")),
        vad_threshold=_number(raw.get("vad_threshold")),
        max_utterance_ms=_whole(raw.get("max_utterance_ms")),
        sample_rate=_whole(raw.get("sample_rate")),
        partials=_flag(raw.get("partials")),
        eager=_flag(raw.get("eager")),
        numbers=raw.get("numbers") if isinstance(raw.get("numbers"), dict) else None,
    )


#: How long to wait for a closing session's last finals.
_CLOSE_TIMEOUT_S = 60.0

#: How long `send()` waits for the engine to take more audio.
_SEND_TIMEOUT_S = 60.0

# How often a send() waiting on another thread's reading looks again.
_FLOW_RECHECK_S = 0.05

_ENDED = "this live session is closed; open a new one"

# What a session keeps for its caller: events, and the errors the engine sent,
# raised when the caller reaches them.
_Kept = typing.Union[LiveEvent, LocalEngineError]

# Put in a session's inbox to wake a reader waiting on it (a send() waiting
# for "go", events()) when the session ends; read as nothing.
_WAKE: typing.Dict[str, typing.Any] = {}


class LiveSession:
    """A live speech session. Use it as a context manager, or call `close()`.

    `send(pcm)` takes audio; `poll()` returns what has arrived since the last
    call without waiting; `events()` waits for each event until the session
    closes. `commit()` ends the utterance in progress at once, as a
    push-to-talk button does when it comes up. `pause()` stops sending audio
    without closing, for the moments a voice agent is itself speaking, so it
    does not transcribe its own voice. `settings` is how the session runs:
    every option, with the engine's defaults for those not set.

    Leaving a `with` block closes the session and waits for the finals of
    what was said; they are kept, and `poll()` or `close()` afterwards
    returns them. Leaving it on an exception or a cancelled task aborts the
    session instead, and so does dropping one that was never closed: nobody
    is left to read its finals.

        with client.audio.live(turn_detection="manual") as session:
            while button_down():
                session.send(microphone_chunk())
            session.commit()
            for event in session.events():
                if event.type == "final":
                    print(event.text)
                    break
    """

    def __init__(
        self,
        engine: LocalEngine,
        model: str,
        sample_rate: int,
        partials: bool,
        eager: bool,
        options: typing.Optional[typing.Dict[str, typing.Any]] = None,
    ):
        # Closed until the open is sent, so a session that never reached the
        # engine is never aborted.
        self._closed = True
        self._claim: typing.Any = None
        engine.start()
        self._engine = engine
        self._id = f"live-{uuid.uuid4().hex[:12]}"
        self._paused = False
        # A close() is waiting on the last finals. An abort() meanwhile (from
        # another thread: a dictation cancelled after the key came up) only
        # tells the engine, and that close() reads on to `closed`.
        self._closing = False
        self._state = threading.Lock()
        # Events read but not yet handed to the caller, and the errors among
        # them; guarded by `_kept`. One thread reads the inbox at a time
        # (`_reading`), so they are kept in the order the engine sent them
        # whichever thread reads: a microphone thread waiting in send(), a
        # reader in events().
        self._backlog: typing.List[_Kept] = []
        self._kept = threading.Lock()
        self._reading = threading.Lock()
        # The engine holds as much of this session's audio as it will: send()
        # waits for its "go". Changed under `_flow`, which a send() that is
        # not itself reading waits on.
        self._flow_wait = False
        self._flow = threading.Condition()
        self.speech_seconds = 0.0
        #: The session's effective settings, as the engine reported them.
        self.settings = LiveSettings()
        self._claim = engine._waiting_on(self._id)
        self._inbox: "queue.Queue" = self._claim.__enter__()
        request = {
            "type": "live_open",
            "id": self._id,
            "model": model,
            "sample_rate": int(sample_rate),
            "partials": bool(partials),
            "eager": bool(eager),
            **(options or {}),
        }
        try:
            engine._send(request)
        except BaseException:
            self._release()
            raise
        self._closed = False
        try:
            opened = engine._next_event(self._inbox, engine._deadline())
        except BaseException:
            # The engine has the open and may yet act on it. Abort, or the
            # session it opens holds a lane until it is reaped as idle.
            self._abort_quietly()
            raise
        if opened.get("type") != "live_opened":
            self._closed = True
            self._release()
            raise error_for(
                _string(opened.get("code")), _string(opened.get("message")) or "the live session did not open"
            )
        self.settings = _settings(opened.get("settings"))

    @property
    def closed(self) -> bool:
        """Whether the session is over: closed by you, or by the engine."""
        return self._closed

    def send(self, pcm: typing.Union[bytes, bytearray, memoryview], timeout: typing.Optional[float] = None) -> None:
        """Send the next stretch of audio: 16-bit mono PCM at the session's rate.

        Send as fast as you like, a recording included: when the engine is
        holding as much of this session's audio as it will, `send` waits
        until it takes more, and the transcripts that arrive meanwhile are
        kept for `poll()` and `events()`. `timeout` bounds that wait (60
        seconds when None); past it, `EngineTimeoutError`. A microphone sending
        as it records only waits on a machine that is genuinely overloaded.
        For a file, `transcribe()` is still the simplest.
        """
        if self._closed:
            raise LiveSessionEndedError(body=_ENDED)
        if self._paused or not pcm:
            return
        self._pull_queued()
        if self._flow_wait:
            self._wait_for_go(_SEND_TIMEOUT_S if timeout is None else timeout)
        self._engine._send({"type": "live_audio", "id": self._id, "pcm16": _b64(pcm)})

    def _wait_for_go(self, timeout: float) -> None:
        """Wait until the engine says "go", keeping every event that arrives.
        Only waits: refused audio is never sent again, and nothing here opens
        or retries anything the engine declined."""
        deadline = time.monotonic() + timeout
        while self._flow_wait and not (self._closed or self._closing):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineTimeoutError(
                    body=f"the engine took no more audio for {timeout:g} seconds; it is overloaded",
                    code="timeout",
                )
            if self._reading.acquire(blocking=False):
                # Nobody else is reading: read until the "go" here.
                try:
                    self._pull(self._inbox.get(timeout=remaining))
                except queue.Empty:
                    pass
                finally:
                    self._reading.release()
            else:
                # Another thread is reading and will see the "go". Look again
                # now and then, in case it stops reading first.
                with self._flow:
                    if self._flow_wait:
                        self._flow.wait(min(remaining, _FLOW_RECHECK_S))
        if self._closed or self._closing:
            raise LiveSessionEndedError(body=_ENDED)

    def commit(self) -> None:
        """End the utterance in progress now; the session stays open.

        Its final follows with `end_reason` `"commit"`. Every commit brings
        exactly one final, with empty `text` when nothing was said. With
        `turn_detection="manual"` this is how an utterance ends: call it when
        a push-to-talk button comes up.
        """
        if self._closed or self._closing:
            raise LiveSessionEndedError(body=_ENDED)
        self._engine._send({"type": "live_commit", "id": self._id})

    def pause(self) -> None:
        """Stop sending audio until `resume()`; `send` drops it meanwhile."""
        self._paused = True

    def resume(self) -> None:
        """Start sending audio again after `pause()`."""
        self._paused = False

    def poll(self) -> typing.List[LiveEvent]:
        """Every event that has arrived since the last call, without waiting.

        An error the engine sends for the session (the allowance used up, the
        session gone quiet too long) is raised. The events before it are kept
        for the next call, and those after it wait there too: the session
        carries on unless the error ended it, and the finals for what was said
        still follow.
        """
        self._pull_queued()
        with self._kept:
            for at, kept in enumerate(self._backlog):
                if isinstance(kept, BaseException):
                    del self._backlog[at]
                    raise kept
            events, self._backlog = self._backlog, []
        return typing.cast(typing.List[LiveEvent], events)

    def events(self, timeout: typing.Optional[float] = None) -> typing.Iterator[LiveEvent]:
        """Each event as it arrives, until the session closes. `timeout` bounds
        the wait for any one event; None waits as long as the engine is alive.
        Events already kept come first, and an error the engine sends is
        raised when it is reached."""
        while True:
            with self._kept:
                kept = self._backlog.pop(0) if self._backlog else None
            if isinstance(kept, BaseException):
                raise kept
            if kept is not None:
                yield kept
                continue
            if self._closed or self._claim is None:
                return
            with self._reading:
                if self._backlog or self._closed:
                    continue  # another reader kept something meanwhile
                try:
                    raw = self._inbox.get(timeout=timeout) if timeout is not None else self._engine._next_event(
                        self._inbox
                    )
                except queue.Empty:
                    return
                self._pull(raw)

    def close(self, timeout: typing.Optional[float] = None) -> typing.List[LiveEvent]:
        """End the session: the finals for what was said, then `closed`.

        Returns every event not yet read, ending with the `closed` event.
        Never raises, and nothing that arrived is lost to an error: an error
        while closing (an utterance that could not be transcribed, the
        allowance running out) is an `"error"` event among the finals, and the
        rest still follow. If the engine says nothing for `timeout` seconds
        (60 when None), stops, or is no longer connected, what arrived comes
        back ending with an `"error"` event instead of `closed`. Safe to call
        more than once; a later call returns only what is new.
        """
        self._finish(_CLOSE_TIMEOUT_S if timeout is None else timeout)
        return self.poll()

    def abort(self) -> None:
        """Throw the session away, as for a cancelled dictation: the engine
        transcribes nothing more for it, delivers nothing more, and counts
        nothing more toward the allowance. Returns at once.

        Safe from another thread, including while `close()` is waiting on the
        last finals: that `close()` then returns what had arrived, ending
        with `closed`."""
        with self._state:
            if self._closed:
                return
            closing = self._closing
            self._closed = not closing
        if closing:
            self._engine._send({"type": "live_abort", "id": self._id})
            return
        try:
            self._engine._send({"type": "live_abort", "id": self._id})
        finally:
            with self._kept:
                self._backlog = []
            self._wake()
            self._release()

    def _abort_quietly(self) -> None:
        """`abort()` where nobody can act on its failure. A send fails only
        when the connection is gone, and the engine aborts every session of a
        connection that drops."""
        try:
            self.abort()
        except ApiError:
            pass

    def _finish(self, timeout: float = _CLOSE_TIMEOUT_S) -> None:
        """Close and wait for the last finals, keeping them for the caller.
        Nothing raises: what goes wrong becomes an `"error"` event, kept with
        everything that arrived."""
        with self._state:
            start = not self._closed and not self._closing
            self._closing = self._closing or start
        try:
            if start:
                try:
                    self._engine._send({"type": "live_close", "id": self._id})
                except ApiError as error:
                    # The connection is gone (the client was closed, the
                    # engine stopped): said like any other close failure,
                    # after what had already arrived, unless that already
                    # ends in the engine's death.
                    self._keep_queued()
                    if not self._closed:
                        self._keep(_error_event(error))
                else:
                    self._collect(timeout)
        finally:
            self._closed = True
            # What is still queued is the caller's, and the session's events
            # are let go. Close never raises: a kept error is an event now.
            self._wake()
            self._keep_queued()
            with self._kept:
                self._backlog = [
                    _error_event(kept) if isinstance(kept, BaseException) else kept for kept in self._backlog
                ]
            self._release()

    def _wake(self) -> None:
        """Tell a send() waiting for "go", and a reader waiting on the inbox,
        that the session is over."""
        self._inbox.put(_WAKE)
        with self._flow:
            self._flow.notify_all()

    def _keep_queued(self) -> None:
        """Move what the engine sent and nobody has read into the backlog,
        errors as `"error"` events."""
        with self._reading:
            if self._claim is not None:
                self._keep(*filter(None, map(self._event, self._drain())))

    def _keep(self, *kept: _Kept) -> None:
        with self._kept:
            self._backlog.extend(kept)

    def _pull(self, raw: typing.Optional[typing.Dict[str, typing.Any]]) -> None:
        """Keep one engine event for the caller; an error the engine sent is
        kept to be raised when the caller reaches it. Called holding
        `_reading`."""
        if raw is None:
            self._closed = True
            self._keep(self._engine._died())
        elif raw.get("type") == "error":
            # When the engine ends a session (the allowance is used, it went
            # quiet too long) the finals for what was said still follow, then
            # `closed`: `close()` collects them. A refusal of one message
            # leaves the session running.
            self._keep(error_for(_string(raw.get("code")), _string(raw.get("message")) or "live session failed"))
        else:
            event = self._event(raw)
            if event is not None:
                self._keep(event)

    def _pull_queued(self) -> None:
        """Keep what has arrived, without waiting. Skipped while another
        thread is reading: it keeps what arrives."""
        if self._claim is None or not self._reading.acquire(blocking=False):
            return
        try:
            for raw in self._drain():
                self._pull(raw)
        finally:
            self._reading.release()

    def _collect(self, timeout: float) -> None:
        """Read until `closed`, keeping every event and every error."""
        while not self._closed:
            try:
                with self._reading:
                    if self._closed:
                        return  # a send() waiting for "go" read `closed`
                    raw = self._inbox.get(timeout=timeout)
            except queue.Empty:
                self._keep(
                    LiveEvent(
                        type="error",
                        code="timeout",
                        text=f"the engine sent nothing for {timeout:g} seconds while the session was closing",
                    )
                )
                return
            event = self._event(raw)
            if event is None:
                continue
            self._keep(event)
            # The engine says what went wrong and carries on (the finals, then
            # `closed`) unless the session is already gone or it stopped.
            if event.type == "error" and event.code in ("no_such_session", "engine_died"):
                return

    def _drain(self) -> typing.List[typing.Dict[str, typing.Any]]:
        raws = []
        while True:
            try:
                raws.append(self._inbox.get_nowait())
            except queue.Empty:
                return raws

    def _event(self, raw: typing.Optional[typing.Dict[str, typing.Any]]) -> typing.Optional[LiveEvent]:
        """One engine event as a `LiveEvent`, an error event included; None
        for an event that is not the caller's. Read tolerantly: a field that
        is missing or of the wrong type is None, never a failed session."""
        if raw is None:
            self._closed = True
            return _error_event(self._engine._died())
        kind = _string(raw.get("type")) or ""
        if kind == "live_flow":
            # Flow control is the SDK's business: send() waits on it.
            state = _string(raw.get("state"))
            if state in ("wait", "go"):
                with self._flow:
                    self._flow_wait = state == "wait"
                    self._flow.notify_all()
            return None
        seq = _whole(raw.get("seq"))
        if kind == "error":
            return LiveEvent(
                type="error",
                code=_string(raw.get("code")),
                text=_string(raw.get("message")) or "live session failed",
                seq=seq,
            )
        if not kind.startswith("live_") or kind == "live_opened":
            return None
        event = LiveEvent(
            type=kind[len("live_"):],
            utterance=_whole(raw.get("utterance")),
            text=_string(raw.get("text")) or "",
            start=_number(raw.get("start")),
            end=_number(raw.get("end")),
            speech_seconds=_number(raw.get("speech_seconds")),
            seq=seq,
            end_reason=_string(raw.get("end_reason")),
            latency_ms=_number(raw.get("latency_ms")),
        )
        if event.type == "closed":
            self._closed = True
            self.speech_seconds = float(event.speech_seconds or 0.0)
        return event

    def _release(self) -> None:
        if self._claim is not None:
            self._claim.__exit__(None, None, None)
            self._claim = None

    def __enter__(self) -> "LiveSession":
        return self

    def __exit__(self, kind: typing.Optional[type], *exc: typing.Any) -> None:
        # Leaving normally, or with Ctrl-C (how many a microphone loop ends),
        # closes and keeps the finals. Anything else (an error, a cancelled
        # task, the program exiting) throws the session away: nobody will read
        # its finals, so they are neither transcribed nor counted, and nothing
        # waits up to a minute on them.
        if kind is None or issubclass(kind, KeyboardInterrupt):
            self._finish()
        else:
            self._abort_quietly()

    def __del__(self) -> None:
        # A session dropped unclosed is aborted, so its lane comes back now
        # rather than at the engine's idle timeout.
        # Never raises; this can run at interpreter shutdown, with modules
        # half torn down.
        try:
            if self._closed:
                self._release()
            elif _locked(self._engine):
                # Collected mid-send, perhaps on this very thread: waiting
                # here on the engine's lock could wait forever.
                threading.Thread(target=self._abort_quietly, daemon=True).start()
            else:
                self._abort_quietly()
        except BaseException:  # noqa: BLE001 - a finaliser must never raise
            pass


def _locked(engine: typing.Any) -> bool:
    """Whether the engine is mid-send or mid-routing: a lock a finaliser must
    not wait on, since it may hold it itself."""
    return any(
        getattr(lock, "locked", bool)()
        for lock in (getattr(engine, "_write_lock", None), getattr(engine, "_waiters_lock", None))
    )


def _error_event(error: ApiError) -> LiveEvent:
    """An exception, as the `"error"` event `close()` reports it with. One
    with no code of its own is the connection gone."""
    return LiveEvent(
        type="error",
        code=getattr(error, "error_code", None) or "engine_died",
        text=str(error.body if error.body is not None else error),
    )


class AsyncLocalAudioClient:
    """`LocalAudioClient` for asyncio: the same calls, awaitable."""

    def __init__(self, sync: LocalAudioClient, executor: "concurrent.futures.Executor"):
        self._sync = sync
        self._executor = executor

    async def transcribe(
        self,
        audio: AudioInput,
        *,
        model: typing.Optional[SpeechModels] = None,
        sample_rate: typing.Optional[int] = None,
        format: typing.Optional[str] = None,
        numbers: typing.Union[bool, typing.Dict[str, typing.Any], None] = None,
        on_progress: typing.Optional[typing.Callable[[TranscribeProgress], None]] = None,
        cancel: typing.Optional[CancelToken] = None,
        vocabulary: typing.Optional[typing.Sequence[str]] = None,
    ) -> Transcript:
        """`LocalAudioClient.transcribe`, off the event loop. `on_progress` is
        called on the worker thread; cancelling the awaiting task does not stop
        the engine, `cancel` does."""
        from .aio import _in_thread

        return await _in_thread(
            lambda: self._sync.transcribe(audio, model=model, sample_rate=sample_rate, format=format,
                                          numbers=numbers, on_progress=on_progress, cancel=cancel,
                                          vocabulary=vocabulary),
            self._executor,
        )

    async def speak(
        self,
        text: str,
        *,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        model: typing.Optional[str] = None,
        format: str = "pcm",
    ) -> Speech:
        """`client.audio.speak`, off the event loop."""
        from .aio import _in_thread

        return await _in_thread(
            lambda: self._sync.speak(text, voice=voice, speed=speed, model=model, format=format), self._executor
        )

    async def speak_stream(
        self,
        text: str,
        *,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        model: typing.Optional[str] = None,
        format: str = "pcm",
    ) -> typing.AsyncIterator[typing.Union[bytes, Speech]]:
        """`client.audio.speak_stream`, for asyncio: await it, then iterate.

            stream = await client.audio.speak_stream("Hello there")
            async for piece in stream:
                ...
        """
        from .aio import _aiter, _in_thread

        # speak_stream() checks the request and returns its generator without
        # sending anything, so this hop is quick; the reads run on one pump
        # thread for the stream's whole life.
        stream = await _in_thread(
            lambda: self._sync.speak_stream(text, voice=voice, speed=speed, model=model, format=format),
            self._executor,
        )
        return _aiter(stream, self._executor)

    async def voices(self) -> typing.List[str]:
        """`client.audio.voices`, off the event loop."""
        from .aio import _in_thread

        return await _in_thread(self._sync.voices, self._executor)

    async def updates(self) -> typing.List[SpeechUpdate]:
        """`LocalAudioClient.updates`, off the event loop."""
        from .aio import _in_thread

        return await _in_thread(self._sync.updates, self._executor)

    async def update(
        self,
        progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
        *,
        wait: float = 60.0,
    ) -> typing.List[SpeechUpdate]:
        """`LocalAudioClient.update`, off the event loop."""
        from .aio import _in_thread

        return await _in_thread(lambda: self._sync.update(progress, wait=wait), self._executor)

    async def tidy(
        self,
        text: str,
        *,
        fillers: bool = True,
        repeats: bool = True,
        sentences: bool = True,
        paragraphs: bool = True,
    ) -> str:
        """`LocalAudioClient.tidy`, off the event loop."""
        from .aio import _in_thread

        return await _in_thread(
            lambda: self._sync.tidy(
                text, fillers=fillers, repeats=repeats, sentences=sentences, paragraphs=paragraphs
            ),
            self._executor,
        )

    def live(
        self,
        *,
        model: typing.Optional[SpeechModels] = None,
        sample_rate: int = 16000,
        partials: bool = False,
        eager: bool = True,
        turn_detection: typing.Optional[TurnDetection] = None,
        silence_ms: typing.Optional[int] = None,
        prefix_padding_ms: typing.Optional[int] = None,
        vad_threshold: typing.Optional[float] = None,
        max_utterance_ms: typing.Optional[int] = None,
        numbers: typing.Union[bool, typing.Dict[str, typing.Any], None] = None,
        vocabulary: typing.Optional[typing.Sequence[str]] = None,
    ) -> "AsyncLiveSession":
        """`LocalAudioClient.live`, for asyncio: the same options. The session
        opens when entered or awaited:

            async with client.audio.live() as session:
                await session.send(chunk)
                async for event in session:
                    ...
        """
        return AsyncLiveSession(
            lambda: self._sync.live(
                model=model,
                sample_rate=sample_rate,
                partials=partials,
                eager=eager,
                turn_detection=turn_detection,
                silence_ms=silence_ms,
                prefix_padding_ms=prefix_padding_ms,
                vad_threshold=vad_threshold,
                max_utterance_ms=max_utterance_ms,
                numbers=numbers,
                vocabulary=vocabulary,
            ),
            self._executor,
        )


class AsyncLiveSession:
    """`LiveSession` for asyncio. Iterate it for events until it closes."""

    def __init__(
        self,
        open_session: typing.Callable[[], LiveSession],
        executor: "concurrent.futures.Executor",
    ):
        self._open = open_session
        self._session: typing.Optional[LiveSession] = None
        self._executor = executor

    async def _opened(self) -> "AsyncLiveSession":
        if self._session is None:
            from .aio import _in_thread

            self._session = await _in_thread(self._open, self._executor)
        return self

    def __await__(self) -> typing.Generator[typing.Any, None, "AsyncLiveSession"]:
        return self._opened().__await__()

    @property
    def _live(self) -> LiveSession:
        if self._session is None:
            raise LiveSessionEndedError(body="this live session has not been opened; enter or await it first")
        return self._session

    @property
    def closed(self) -> bool:
        return self._session is not None and self._session.closed

    @property
    def settings(self) -> LiveSettings:
        """`LiveSession.settings`: how the session runs."""
        return self._live.settings

    async def send(
        self, pcm: typing.Union[bytes, bytearray, memoryview], timeout: typing.Optional[float] = None
    ) -> None:
        """`LiveSession.send`: waits, off the event loop, while the engine is busy."""
        from .aio import _in_thread

        session = self._live
        await _in_thread(lambda: session.send(pcm, timeout), self._executor)

    async def commit(self) -> None:
        """`LiveSession.commit`: end the utterance in progress now."""
        from .aio import _in_thread

        await _in_thread(self._live.commit, self._executor)

    def pause(self) -> None:
        self._live.pause()

    def resume(self) -> None:
        self._live.resume()

    def poll(self) -> typing.List[LiveEvent]:
        return self._live.poll()

    async def close(self, timeout: typing.Optional[float] = None) -> typing.List[LiveEvent]:
        if self._session is None:
            return []
        from .aio import _in_thread

        session = self._session
        return await _in_thread(lambda: session.close(timeout), self._executor)

    async def abort(self) -> None:
        if self._session is None:
            return
        from .aio import _in_thread

        await _in_thread(self._session.abort, self._executor)

    def __aiter__(self) -> typing.AsyncIterator[LiveEvent]:
        from .aio import _aiter

        return _aiter(self._live.events(), self._executor)

    async def __aenter__(self) -> "AsyncLiveSession":
        return await self._opened()

    async def __aexit__(self, kind: typing.Optional[type], *exc: typing.Any) -> None:
        # Kept, not returned: `poll()` or `close()` afterwards hands them over.
        # Leaving on an error throws the session away, as `LiveSession` does.
        if self._session is not None:
            from .aio import _in_thread

            session = self._session
            await _in_thread(lambda: session.__exit__(kind), self._executor)
