"""What speech returns: a transcript, its timed segments and the events of a
live session (speech to text), and spoken audio (text to speech)."""

import io
import os
import typing
import wave
from pathlib import Path


class Segment:
    """One timed stretch of a transcript.

    `start` and `end` are seconds from the beginning of the audio, so a
    segment can be played back, captioned or cited.
    """

    __slots__ = ("start", "end", "text")

    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.text = text

    def __repr__(self) -> str:
        return f"Segment(start={self.start}, end={self.end}, text={self.text!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Segment) and (self.start, self.end, self.text) == (
            other.start,
            other.end,
            other.text,
        )


class TranscribeProgress:
    """How far `client.audio.transcribe()` is, while it runs (`on_progress`).

    `seconds` is how much of the recording is done, from its start;
    `segments` are the ones finished since the last progress, in order. The
    `Transcript` at the end has all of them again.
    """

    __slots__ = ("seconds", "segments")

    def __init__(self, seconds: float, segments: typing.List[Segment]):
        self.seconds = seconds
        self.segments = segments

    def __repr__(self) -> str:
        return f"TranscribeProgress(seconds={self.seconds}, segments={len(self.segments)})"


class SpeechUpdate:
    """A newer release of a speech file than the copy on this machine: what
    `client.audio.updates()` offers and `client.audio.update()` fetches when
    the user chooses.

    `name` is the model (the speech model or the tidy model), `bytes` how much
    it downloads, and `version` and `notes` its readable version and what
    changed, when Oragon gives them (else None).
    """

    __slots__ = ("name", "bytes", "version", "notes")

    def __init__(
        self,
        name: str,
        bytes: int,
        version: typing.Optional[str] = None,
        notes: typing.Optional[str] = None,
    ):
        self.name = name
        self.bytes = bytes
        self.version = version
        self.notes = notes

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeechUpdate):
            return NotImplemented
        return (self.name, self.bytes, self.version, self.notes) == (
            other.name, other.bytes, other.version, other.notes)

    def __repr__(self) -> str:
        return (
            f"SpeechUpdate(name={self.name!r}, bytes={self.bytes}, "
            f"version={self.version!r}, notes={self.notes!r})"
        )


class Transcript:
    """What `client.audio.transcribe()` returns.

    `text` is the whole transcript; `segments` are its timed pieces, in order.
    `duration` is the length of the audio in seconds, and `speech_seconds` the
    speech in it that was transcribed, which is what counts toward your
    speech allowance. Silence is never counted.
    """

    __slots__ = ("text", "segments", "duration", "speech_seconds")

    def __init__(
        self,
        text: str,
        segments: typing.List[Segment],
        duration: float,
        speech_seconds: float,
    ):
        self.text = text
        self.segments = segments
        self.duration = duration
        self.speech_seconds = speech_seconds

    def __repr__(self) -> str:
        return (
            f"Transcript(text={self.text!r}, segments={len(self.segments)}, "
            f"duration={self.duration}, speech_seconds={self.speech_seconds})"
        )


class LiveEvent:
    """Something a live session has to say.

    `type` is one of:

    - `"partial"`: what has been said so far in the utterance in progress.
      Each partial supersedes the last, and the final supersedes them all.
      Only sent when the session was opened with `partials=True`.
    - `"eager"`: the speaker paused: this is what the utterance says if the
      pause is its end, ready before the end is confirmed so a reply can start
      at once. Withdrawn by a `"resumed"` for the same utterance.
    - `"resumed"`: the speaker carried on after an eager transcript: drop it,
      and anything started on it.
    - `"final"`: the utterance is over. Finals arrive in the order spoken,
      with `start` and `end` in seconds from the start of the session, and
      `speech_seconds` is what this utterance counts toward the allowance.
    - `"closed"`: the session is over and every final has been delivered;
      `speech_seconds` is the session's total.
    - `"error"`: something went wrong while the session was closing (an
      utterance could not be transcribed, the allowance ran out, the engine
      stopped answering). `close()` reports it among the finals that did
      arrive instead of throwing them away; `code` names it and `text` says
      what happened.

    `utterance` numbers the utterances of a session from 0, so a partial, an
    eager transcript and a final for the same stretch of speech can be matched.
    `seq` numbers every event of a session from 0, in the order the engine
    sent them; events always arrive in that order.

    A final also says why its utterance ended, in `end_reason`:

    - `"silence"`: the speaker stopped (automatic turn detection).
    - `"commit"`: `commit()` ended it. A commit always brings exactly one
      final, with empty `text` when nothing was said.
    - `"max_length"`: it reached the session's longest utterance; it was cut
      at its quietest moment and the rest carries on as the next one.
    - `"close"`: the session was closed while it was in progress.
    - `"token_limit"`: the transcript is cut short, as more was said than
      one utterance can hold. Commit more often, or lower `max_utterance_ms`.

    `latency_ms` is how long the final took to arrive after its end was known.
    A field the engine did not send is None.
    """

    __slots__ = (
        "type",
        "utterance",
        "text",
        "start",
        "end",
        "speech_seconds",
        "code",
        "seq",
        "end_reason",
        "latency_ms",
    )

    def __init__(
        self,
        type: str,
        utterance: typing.Optional[int] = None,
        text: str = "",
        start: typing.Optional[float] = None,
        end: typing.Optional[float] = None,
        speech_seconds: typing.Optional[float] = None,
        code: typing.Optional[str] = None,
        seq: typing.Optional[int] = None,
        end_reason: typing.Optional[str] = None,
        latency_ms: typing.Optional[float] = None,
    ):
        self.type = type
        self.utterance = utterance
        self.text = text
        self.start = start
        self.end = end
        self.speech_seconds = speech_seconds
        self.code = code
        self.seq = seq
        self.end_reason = end_reason
        self.latency_ms = latency_ms

    def __repr__(self) -> str:
        return f"LiveEvent({_set_fields(self)})"


class LiveSettings:
    """How a live session is running: what the engine applied, the defaults
    filled in for every option you did not set. `session.settings`.

    `turn_detection` is `"auto"`, `"dictation"` or `"manual"`; `silence_ms`
    is the pause that ends an utterance in the first two; `prefix_padding_ms`
    the audio kept from before speech starts; `vad_threshold` how sure the
    voice detector must be that it hears speech; `max_utterance_ms` the
    longest one utterance may run. `sample_rate`, `partials` and `eager` are
    as the session was opened; `numbers` is how numbers are written (a dict of
    the engine's number settings), None when the model's own words are kept.
    A setting the engine did not report is None.
    """

    __slots__ = (
        "turn_detection",
        "silence_ms",
        "prefix_padding_ms",
        "vad_threshold",
        "max_utterance_ms",
        "sample_rate",
        "partials",
        "eager",
        "numbers",
    )

    def __init__(
        self,
        turn_detection: typing.Optional[str] = None,
        silence_ms: typing.Optional[int] = None,
        prefix_padding_ms: typing.Optional[int] = None,
        vad_threshold: typing.Optional[float] = None,
        max_utterance_ms: typing.Optional[int] = None,
        sample_rate: typing.Optional[int] = None,
        partials: typing.Optional[bool] = None,
        eager: typing.Optional[bool] = None,
        numbers: typing.Optional[typing.Dict[str, typing.Any]] = None,
    ):
        self.turn_detection = turn_detection
        self.silence_ms = silence_ms
        self.prefix_padding_ms = prefix_padding_ms
        self.vad_threshold = vad_threshold
        self.max_utterance_ms = max_utterance_ms
        self.sample_rate = sample_rate
        self.partials = partials
        self.eager = eager
        self.numbers = numbers

    def __repr__(self) -> str:
        return f"LiveSettings({_set_fields(self)})"


class Speech:
    """What `client.audio.speak()` returns: the spoken audio.

    `audio` is the sound itself, in `format`. With the default `"pcm"` it is
    raw 16-bit mono samples (little-endian) at `sample_rate` per second,
    ready for a speaker or a phone line; `"wav"` is a WAV file, and other
    formats (`"mp3"`, `"opus"`, `"flac"`, ...) are the file as the server
    made it, with `sample_rate` None when it is not known. `voice` is the
    voice asked for, or None when the server chose its own.

    `save(path)` writes it to a file (PCM is saved as WAV) and `to_wav()`
    gives it as WAV bytes.
    """

    __slots__ = ("audio", "sample_rate", "format", "voice")

    def __init__(
        self,
        audio: bytes,
        sample_rate: typing.Optional[int],
        format: str = "pcm",
        voice: typing.Optional[str] = None,
    ):
        self.audio = audio
        self.sample_rate = sample_rate
        self.format = format
        self.voice = voice

    @property
    def duration(self) -> typing.Optional[float]:
        """Seconds of sound, for PCM; None for other formats."""
        if self.format != "pcm" or not self.sample_rate:
            return None
        return len(self.audio) / 2 / self.sample_rate

    def to_wav(self) -> bytes:
        """The audio as a WAV file's bytes. PCM is given a WAV header; WAV is
        returned as it is. Other formats cannot be turned into WAV here."""
        if self.format == "wav":
            return self.audio
        if self.format != "pcm" or not self.sample_rate:
            raise ValueError(f"{self.format} audio cannot be turned into WAV here; save it as {self.format}")
        out = io.BytesIO()
        with wave.open(out, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(int(self.sample_rate))
            writer.writeframes(self.audio)
        return out.getvalue()

    def save(self, path: typing.Union[str, "os.PathLike[str]"]) -> Path:
        """Write the audio to `path` and return it. PCM is written as WAV, so
        any player opens it; other formats are written as they are."""
        target = Path(path).expanduser()
        target.write_bytes(self.to_wav() if self.format == "pcm" else self.audio)
        return target

    def __repr__(self) -> str:
        return (
            f"Speech(format={self.format!r}, sample_rate={self.sample_rate}, "
            f"bytes={len(self.audio)}, voice={self.voice!r})"
        )


def _set_fields(value: typing.Any) -> str:
    """`name=value` for each field that is set, for a `__repr__`."""
    return ", ".join(
        f"{name}={getattr(value, name)!r}"
        for name in value.__slots__
        if getattr(value, name) not in (None, "")
    )


__all__ = ["LiveEvent", "LiveSettings", "Segment", "Speech", "Transcript"]
