"""Speech to text on any server with `/v1/audio/transcriptions`.

Ollama, vLLM, LocalAI, speech servers built on Whisper, and cloud APIs share
this route. `transcribe()` sends the recording and returns the same
`Transcript` the engine does: the text and its timed segments.

Live speech (`client.audio.live()`) needs Oragon's engine: the shared route
takes a whole file and answers once.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import typing

from ..local.errors import AudioError, FeatureUnsupportedError, LocalEngineError, ModelNotFoundError
from ..schema.speech import Segment, Transcript
from ._transport import Transport

AudioInput = typing.Union[str, os.PathLike, bytes, typing.BinaryIO]

#: Words that mark a speech-to-text model in a server's model list.
_SPEECH_HINTS = ("whisper", "speech", "parakeet", "transcribe", "asr", "stt")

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
