"""Transcribe a recording three ways: a path, bytes, and raw audio.

    pip install oragon
    python examples/06-speech/transcribe.py recording.wav

Any WAV, MP3, M4A, FLAC, Ogg or Opus file works, a voice note included. The
speech model is downloaded the first time it is used. No chat model is named,
so none is loaded: speech runs on its own.
"""

import sys
import time
import wave
from pathlib import Path

from oragon import AudioError, Oragon


def show(label: str, transcript, seconds: float) -> None:
    print(f"--- {label} ({seconds:.2f}s)")
    print(transcript.text)
    for segment in transcript.segments:
        print(f"   [{segment.start:6.2f} - {segment.end:6.2f}] {segment.text}")
    print(f"   audio {transcript.duration:.2f}s, speech counted {transcript.speech_seconds:.2f}s\n")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python transcribe.py <recording>")
    recording = Path(sys.argv[1])
    with Oragon(engine="embedded") as client:
        # 1. A path: the engine reads the file itself.
        started = time.perf_counter()
        show(f"path: {recording.name}", client.audio.transcribe(recording), time.perf_counter() - started)

        # 2. Bytes, as an upload hands them over. `format` names the encoding.
        started = time.perf_counter()
        transcript = client.audio.transcribe(recording.read_bytes(),
                                             format=recording.suffix.lstrip(".") or None)
        show("bytes", transcript, time.perf_counter() - started)

        # 3. Raw 16-bit mono audio, as a microphone or a phone line gives it.
        if recording.suffix.lower() == ".wav":
            with wave.open(str(recording)) as clip:
                if clip.getnchannels() == 1 and clip.getsampwidth() == 2:
                    pcm, rate = clip.readframes(clip.getnframes()), clip.getframerate()
                    started = time.perf_counter()
                    show(f"raw audio at {rate} Hz", client.audio.transcribe(pcm, sample_rate=rate),
                         time.perf_counter() - started)

        # Audio the engine cannot read is a typed error, not a crash.
        try:
            client.audio.transcribe(b"this is not audio")
        except AudioError as error:
            print(f"--- unreadable audio -> {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
