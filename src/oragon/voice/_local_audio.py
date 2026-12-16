"""`LocalAudio`: a voice call through this computer's microphone and speaker."""

import collections
import queue
import threading
import typing

from .._logging import logger as _root_logger
from ..schema.voice import VoiceEvent
from ._call import AsyncVoiceCall, VoiceCall, _sync_call

log = _root_logger.getChild("voice")

INSTALL = 'pip install "oragon[voice]"'

# Pieces of audio waiting to be sent: a few seconds, so a stalled connection
# costs bounded memory and the newest audio wins.
_PENDING_PIECES = 300

# Put in the sending queue: send a playout mark now.
_NUDGE = object()


def _sounddevice() -> typing.Any:
    try:
        import sounddevice
    except ImportError as missing:
        raise ImportError(f"LocalAudio needs the sounddevice package: {INSTALL}") from missing
    except OSError as missing:
        # Installed, but the system's audio library is not there.
        raise ImportError(f"LocalAudio could not reach this computer's audio: {missing}") from missing
    return sounddevice


class _Played:
    """The agent's audio waiting to be played, and how far into its reply
    playing has reached. Shared by the audio callback (taking) and the
    call's reader (adding, flushing), so every step is short."""

    def __init__(self, rate: int):
        self._lock = threading.Lock()
        self._pieces: typing.Deque[typing.List[typing.Any]] = collections.deque()
        self._every = max(1, rate // 10)  # samples in 100 ms
        self._rate = rate
        self._next_offset: typing.Tuple[typing.Optional[int], int] = (None, 0)
        self._reply: typing.Optional[int] = None
        self._position = 0
        self._marked: typing.Tuple[typing.Optional[int], int] = (None, 0)
        self._due = False
        self._wrong_rate = False

    def add(self, event: VoiceEvent) -> None:
        if not event.pcm:
            return
        if event.rate is not None and event.rate != self._rate:
            if not self._wrong_rate:
                self._wrong_rate = True
                log.error("the agent's voice came at %d Hz and this speaker plays %d Hz; it is not played",
                          event.rate, self._rate)
            return
        with self._lock:
            reply, following = self._next_offset
            offset = event.sample_offset if event.sample_offset is not None else (
                following if reply == event.reply else 0)
            self._next_offset = (event.reply, offset + len(event.pcm) // 2)
            # [reply, first sample's offset in the reply, audio, bytes played]
            self._pieces.append([event.reply, offset, event.pcm, 0])

    def flush(self, event: VoiceEvent) -> None:
        """Drop what is waiting of the flushed reply (all of it when the
        event names none), and have where playing stopped reported."""
        with self._lock:
            if event.reply is None:
                self._pieces.clear()
            else:
                self._pieces = collections.deque(p for p in self._pieces if p[0] != event.reply)
            self._due = self._reply is not None

    def take(self, size: int) -> bytes:
        """`size` bytes to play now: the agent's audio, then silence."""
        out = bytearray()
        with self._lock:
            while len(out) < size and self._pieces:
                piece = self._pieces[0]
                reply, offset, pcm, at = piece
                chunk = pcm[at:at + size - len(out)]
                out += chunk
                piece[3] = at + len(chunk)
                if piece[3] >= len(pcm):
                    self._pieces.popleft()
                self._reply, self._position = reply, offset + piece[3] // 2
            if out:
                marked_reply, marked_at = self._marked
                if (marked_reply != self._reply or self._position - marked_at >= self._every
                        or not self._pieces):
                    self._due = True
        if len(out) < size:
            out += bytes(size - len(out))
        return bytes(out)

    def due(self) -> typing.Optional[typing.Tuple[int, int]]:
        """(reply, sample reached) when a playout mark is due, once."""
        with self._lock:
            if not self._due or self._reply is None:
                return None
            self._due = False
            self._marked = (self._reply, self._position)
            return self._marked  # type: ignore[return-value]


class LocalAudio:
    """A voice call through this computer's microphone and speaker.

        from oragon.voice import LocalAudio

        with client.voice.open(instructions="You are a helpful receptionist.") as call:
            with LocalAudio(call):
                for event in call.events():
                    ...

    While it runs, what the microphone hears goes to the call and the
    agent's voice plays from the speaker; no headset needed. `device` picks
    the microphone and speaker (a name or number, or a pair of them) as
    `sounddevice` lists them; unset, the computer's defaults.

    Needs the `sounddevice` package: `pip install "oragon[voice]"`.
    """

    def __init__(
        self,
        call: typing.Union[VoiceCall, AsyncVoiceCall],
        *,
        device: typing.Any = None,
    ):
        self._call = _sync_call(call)
        self._device = device
        self._stream: typing.Any = None
        self._sender: typing.Optional[threading.Thread] = None
        self._pending: "queue.Queue[typing.Any]" = queue.Queue(maxsize=_PENDING_PIECES)
        self._played = _Played(self._call.sample_rate)

    def start(self) -> "LocalAudio":
        """Start the microphone and speaker."""
        if self._stream is not None:
            return self
        rate = self._call.sample_rate
        if self._call._rate_in != rate:
            raise ValueError(
                f"this call takes audio at {self._call._rate_in} Hz and speaks at {rate} Hz; LocalAudio "
                f"runs the microphone and speaker at one rate, so open the call with sample_rate={rate}"
            )
        sounddevice = _sounddevice()
        stream = sounddevice.RawStream(
            samplerate=rate,
            blocksize=max(1, rate // 100),  # 10 ms a piece
            device=self._device,
            channels=1,
            dtype="int16",
            callback=self._tick,
        )
        self._call._listen(self._on_event)
        self._sender = threading.Thread(target=self._send, name="oragon-voice-audio", daemon=True)
        self._sender.start()
        self._stream = stream
        try:
            stream.start()
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self) -> None:
        """Stop the microphone and speaker. Safe to call more than once."""
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        self._call._unlisten(self._on_event)
        sender, self._sender = self._sender, None
        if sender is not None:
            self._put(None)
            sender.join(timeout=2)

    def _tick(self, indata: typing.Any, outdata: typing.Any, frames: int, _time: typing.Any,
              _status: typing.Any) -> None:
        """One piece of audio, on the audio device's own thread: play the
        agent's next samples, and queue the microphone's piece with exactly
        those samples for sending."""
        played = self._played.take(len(outdata))
        outdata[:] = played
        self._put((bytes(indata), played))

    def _put(self, item: typing.Any) -> None:
        """Queue for the sender; when it is behind, the oldest piece goes."""
        while True:
            try:
                self._pending.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._pending.get_nowait()
                except queue.Empty:
                    pass

    def _send(self) -> None:
        """Send each piece, and the playout marks, until stopped or the call ends."""
        call = self._call
        while True:
            item = self._pending.get()
            if item is None:
                return
            try:
                if item is not _NUDGE:
                    call.send(*item)
                mark = self._played.due()
                if mark is not None:
                    call.mark(*mark)
            except Exception as error:  # noqa: BLE001 - the call is over or the engine gone
                log.debug("stopped sending audio: %s", error)
                return

    def _on_event(self, event: VoiceEvent) -> None:
        if event.type == "audio_out":
            self._played.add(event)
        elif event.type == "flush":
            self._played.flush(event)
            self._put(_NUDGE)

    def __enter__(self) -> "LocalAudio":
        return self.start()

    def __exit__(self, *exc: typing.Any) -> None:
        self.stop()
