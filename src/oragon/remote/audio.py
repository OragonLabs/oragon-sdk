"""Speech to text on any server with `/v1/audio/transcriptions`.

Ollama, vLLM, LocalAI, speech servers built on Whisper, and cloud APIs share
this route. `transcribe()` sends the recording and returns the same
`Transcript` the engine does: the text and its timed segments.

Live speech (`client.audio.live()`) needs Oragon's engine: the shared route
takes a whole file and answers once.

Text to speech goes the other way, on any server with `/v1/audio/speech`
(OpenAI, LocalAI, Kokoro servers such as Kokoro-FastAPI, speaches):
`speak()` returns the audio as a `Speech`, and `speak_stream()` hands it over
piece by piece as the server makes it. The SDK only carries the audio: the
server speaks.
"""

from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
import typing

from ..local.errors import (
    AudioError,
    FeatureUnsupportedError,
    LocalEngineError,
    MalformedRequestError,
    ModelNotFoundError,
)
from ..schema.speech import Segment, Speech, Transcript
from ._transport import Transport

AudioInput = typing.Union[str, os.PathLike, bytes, typing.BinaryIO]

#: Words that mark a speech-to-text model in a server's model list.
_SPEECH_HINTS = ("whisper", "speech", "parakeet", "transcribe", "asr", "stt")

#: Words that mark a text-to-speech model, best first.
_TTS_HINTS = ("kokoro", "tts", "speech", "voice")
_STT_ONLY = ("whisper", "transcri", "parakeet", "asr", "stt")

#: Raw PCM from `/v1/audio/speech` is 24 kHz, 16-bit, mono (OpenAI's
#: convention, which the servers that send PCM follow).
_PCM_RATE = 24000

#: Formats nearly every speech server reads. Anything else is converted to
#: 16 kHz mono WAV first when `ffmpeg` is installed.
_SAFE_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4", ".mpeg", ".mpga")


def _read(audio: AudioInput, format: typing.Optional[str]) -> typing.Tuple[bytes, str]:
    if isinstance(audio, (bytes, bytearray)):
        return bytes(audio), f"audio.{format or 'wav'}"
    if hasattr(audio, "read"):
        data = audio.read()
        name = os.path.basename(getattr(audio, "name", "") or f"audio.{format or 'wav'}")
        return data, name
    path = os.fspath(audio)
    try:
        with open(path, "rb") as fh:
            return fh.read(), os.path.basename(path)
    except OSError as exc:
        raise AudioError(body=f"could not read {path}: {exc}") from exc


def to_wav(data: bytes) -> typing.Optional[bytes]:
    """`data` as 16 kHz mono WAV, or None when `ffmpeg` is not installed."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    try:
        done = subprocess.run(
            [ffmpeg, "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
            input=data, capture_output=True, timeout=300, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 and done.stdout else None


class RemoteAudioClient:
    """`client.audio` for a client built with `base_url=`."""

    def __init__(self, transport: Transport, model: typing.Optional[str] = None):
        self._transport = transport
        self._model = model

    def _speech_model(self, model: typing.Optional[str]) -> str:
        if model or self._model:
            return str(model or self._model)
        server = self._transport.server
        for name in server.models:
            if any(hint in name.lower() for hint in _SPEECH_HINTS):
                return name
        raise ModelNotFoundError(
            body=f"{server.name} lists no speech-to-text model; pass model= with the one to use"
        )

    def transcribe(
        self,
        audio: AudioInput,
        *,
        model: typing.Optional[str] = None,
        language: typing.Optional[str] = None,
        prompt: typing.Optional[str] = None,
        format: typing.Optional[str] = None,
        convert: bool = True,
        **_ignored: typing.Any,
    ) -> Transcript:
        """Transcribe a recording on the server.

        `audio` is a path, a file's bytes or an open binary file. Formats the
        server may not read are converted to 16 kHz mono WAV first when
        `ffmpeg` is installed (`convert=False` sends the file as it is).
        Engine-only options (`numbers`, `vocabulary`, progress callbacks) are
        accepted and ignored.
        """
        server = self._transport.server
        if server.profile.supports("transcription") is False:
            raise FeatureUnsupportedError(
                body=f"{server.name} has no speech-to-text route; use a server that does, "
                "or Oragon's engine"
            )
        data, name = _read(audio, format)
        if convert and not name.lower().endswith(_SAFE_SUFFIXES):
            wav = to_wav(data)
            if wav is not None:
                data, name = wav, os.path.splitext(name)[0] + ".wav"
        fields: typing.Dict[str, typing.Any] = {"model": self._speech_model(model), "response_format": "verbose_json"}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        try:
            reply = self._transport.post_files(
                "/audio/transcriptions", fields, {"file": (name, io.BytesIO(data))}, fields["model"]
            )
        except LocalEngineError:
            if not convert or name.lower().endswith(".wav"):
                raise
            # A server that would not read the file: one more try as WAV.
            wav = to_wav(data)
            if wav is None:
                raise
            reply = self._transport.post_files(
                "/audio/transcriptions", fields, {"file": (os.path.splitext(name)[0] + ".wav", io.BytesIO(wav))},
                fields["model"],
            )
        return _transcript(reply)


    # -- text to speech ----------------------------------------------------

    def _tts_model(self, model: typing.Optional[str]) -> str:
        if model:
            return str(model)
        server = self._transport.server
        names = [n for n in server.models if not any(w in n.lower() for w in _STT_ONLY)]
        for hint in _TTS_HINTS:
            for name in names:
                if hint in name.lower():
                    return name
        raise ModelNotFoundError(
            body=f"{server.name} lists no text-to-speech model; pass model= with the one to use"
        )

    def speak(
        self,
        text: str,
        *,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        model: typing.Optional[str] = None,
        format: str = "pcm",
    ) -> Speech:
        """Speak `text` on the server and return the audio.

        With the default `format="pcm"` the result is raw 16-bit mono samples
        at `speech.sample_rate` (24000 on the servers known today);
        `speech.save("hello.wav")` writes a WAV file. `"wav"`, `"mp3"`,
        `"opus"`, `"flac"` and `"aac"` return the server's file as it is.
        `voice` and `speed` are the server's (`speed` 1.0 is normal); left
        out, the server uses its own default voice. `model` is picked from the
        server's list when not given.

            speech = client.audio.speak("Your order is on its way.", voice="af_heart")
            speech.save("order.wav")
        """
        for item in self.speak_stream(text, voice=voice, speed=speed, model=model, format=format):
            if isinstance(item, Speech):
                return item
        raise AudioError(body="the server sent no audio")  # speak_stream always ends with a Speech

    def speak_stream(
        self,
        text: str,
        *,
        voice: typing.Optional[str] = None,
        speed: typing.Optional[float] = None,
        model: typing.Optional[str] = None,
        format: str = "pcm",
    ) -> typing.Iterator[typing.Union[bytes, Speech]]:
        """`speak`, piece by piece: yields the audio as `bytes` while the
        server makes it, so playback can start before the whole text is
        spoken, then the whole `Speech` last. PCM pieces always hold whole
        samples.

            for piece in client.audio.speak_stream("Hello there"):
                if isinstance(piece, bytes):
                    speaker.write(piece)
        """
        if not isinstance(text, str) or not text.strip():
            raise MalformedRequestError(body="there is no text to speak")
        format = str(format or "pcm").lower()
        server = self._transport.server
        if server.profile.supports("speech_out") is False:
            raise FeatureUnsupportedError(
                body=f"{server.name} has no text-to-speech route; use a server that has "
                "/v1/audio/speech, such as a Kokoro server"
            )
        name = self._tts_model(model)
        asked = format
        if format == "pcm" and server.profile.speech_format != "pcm":
            asked = "wav"  # every server sends WAV; its header gives the rate
        payload: typing.Dict[str, typing.Any] = {"model": name, "input": text, "response_format": asked}
        if voice:
            payload["voice"] = voice
        if speed is not None:
            payload["speed"] = float(speed)
        return self._speak(payload, format, asked, voice)

    def _speak(
        self, payload: typing.Dict[str, typing.Any], format: str, asked: str, voice: typing.Optional[str]
    ) -> typing.Iterator[typing.Union[bytes, Speech]]:
        pieces: typing.List[bytes] = []
        rate: typing.Optional[int] = None
        stream = self._transport.stream_bytes("/audio/speech", payload, payload["model"])
        try:
            if format == "pcm":
                rate = _PCM_RATE
                reader = _WavReader() if asked == "wav" else None
                carry = b""
                for piece in stream:
                    if reader is not None:
                        piece = reader.feed(piece)
                        rate = reader.sample_rate or rate
                    piece = carry + piece
                    cut = len(piece) - (len(piece) % 2)
                    piece, carry = piece[:cut], piece[cut:]
                    if piece:
                        pieces.append(piece)
                        yield piece
                if reader is not None and reader.sample_rate is None:
                    raise AudioError(body="the server's answer was not a WAV file")
            else:
                for piece in stream:
                    pieces.append(piece)
                    yield piece
                if format == "wav" and pieces:
                    rate = _WavReader.rate_of(b"".join(pieces[:8])[:4096])
        except ModelNotFoundError as exc:
            server = self._transport.server
            if exc.status_code == 404 and payload["model"] in server.models:
                # The model is listed, so what is missing is the route.
                raise FeatureUnsupportedError(
                    body=f"{server.name} has no text-to-speech route (/audio/speech)"
                ) from exc
            raise
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        yield Speech(b"".join(pieces), rate, format, voice)

    def voices(self) -> typing.List[str]:
        """The voices the server offers, where it lists them (Kokoro-FastAPI
        does; OpenAI's API does not)."""
        server = self._transport.server
        if server.profile.supports("speech_out") is False:
            raise FeatureUnsupportedError(body=f"{server.name} has no text to speech")
        try:
            body = self._transport.get_json("/audio/voices")
        except (ModelNotFoundError, MalformedRequestError) as exc:
            raise FeatureUnsupportedError(
                body=f"{server.name} does not list its voices; see its documentation for the names"
            ) from exc
        raw = body.get("voices", body.get("data")) if isinstance(body, dict) else body
        found: typing.List[str] = []
        for entry in raw if isinstance(raw, list) else []:
            if isinstance(entry, str):
                found.append(entry)
            elif isinstance(entry, dict):
                name = entry.get("id", entry.get("name", entry.get("voice_id")))
                if isinstance(name, str):
                    found.append(name)
        return found


class _WavReader:
    """The samples of a WAV file arriving in pieces: `feed()` returns the
    sample bytes in each piece once the header has gone by."""

    def __init__(self, strict: bool = True) -> None:
        #: Strict: only 16-bit mono is accepted, as PCM is given out as that.
        self._strict = strict
        self._head = b""
        self._left: typing.Optional[int] = None  # data bytes still to come, if the size is real
        self._in_data = False
        self.sample_rate: typing.Optional[int] = None

    @staticmethod
    def rate_of(head: bytes) -> typing.Optional[int]:
        """The sample rate in a WAV header, or None."""
        reader = _WavReader(strict=False)
        try:
            reader.feed(head)
        except AudioError:
            return None
        return reader.sample_rate

    def feed(self, data: bytes) -> bytes:
        if self._in_data:
            return self._take(data)
        self._head += data
        head = self._head
        if len(head) < 12:
            return b""
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise AudioError(body="the server's answer was not a WAV file; ask for format='wav' to keep it as sent")
        at = 12
        while len(head) >= at + 8:
            kind, size = head[at:at + 4], struct.unpack("<I", head[at + 4:at + 8])[0]
            if kind == b"data":
                self._in_data = True
                self._head = b""
                # A streamed WAV states no size (0 or the largest number):
                # then everything after the header is samples.
                self._left = size if 0 < size < 0x7FFFFFFF else None
                return self._take(head[at + 8:])
            if len(head) < at + 8 + size:
                return b""
            if kind == b"fmt ":
                if size < 16:
                    raise AudioError(body="the server's WAV header is damaged")
                tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", head[at + 8:at + 24])
                self.sample_rate = rate
                if self._strict and (tag not in (1, 0xFFFE) or bits != 16 or channels != 1):
                    raise AudioError(
                        body=f"the server sent {bits}-bit audio on {channels} channel(s), not 16-bit mono; "
                        "ask for format='wav' to keep its file as it is"
                    )
            at += 8 + size + (size & 1)
        return b""

    def _take(self, data: bytes) -> bytes:
        if self._left is None:
            return data
        data = data[: self._left]
        self._left -= len(data)
        return data


def _transcript(reply: typing.Any) -> Transcript:
    try:
        body = reply.json()
    except ValueError:
        text = reply.text.strip()
        return Transcript(text=text, segments=[], duration=0.0, speech_seconds=0.0)
    if not isinstance(body, dict):
        raise LocalEngineError(body="the server's transcription answer was not an object")
    text = body.get("text") if isinstance(body.get("text"), str) else ""
    segments = []
    for raw in body.get("segments") or []:
        if isinstance(raw, dict) and isinstance(raw.get("text"), str):
            try:
                segments.append(Segment(float(raw.get("start", 0.0)), float(raw.get("end", 0.0)), raw["text"].strip()))
            except (TypeError, ValueError):
                continue
    duration = body.get("duration")
    duration = float(duration) if isinstance(duration, (int, float)) else (segments[-1].end if segments else 0.0)
    return Transcript(text=text.strip(), segments=segments, duration=duration, speech_seconds=duration)
