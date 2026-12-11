"""Live transcription: transcripts while the speaker talks.

    pip install oragon
    python examples/06-speech/live.py recording.wav        # plays a WAV in real time
    python examples/06-speech/live.py recording.wav --fast # the same, as fast as it can send
    python examples/06-speech/live.py --mic                # your microphone (pip install sounddevice)
    python examples/06-speech/live.py --mic --partials     # add live captions mid-utterance

The WAV must be 16-bit mono at any sample rate. With --mic, talk, pause and
talk again, then press Ctrl-C to finish.
"""

import argparse
import time
import wave
from pathlib import Path

from oragon import Oragon

CHUNK_SECONDS = 0.1


def show(events) -> None:
    for event in events:
        if event.type == "partial":
            print(f"  ... #{event.utterance}: {event.text}")
        elif event.type == "eager":
            print(f"  ?   #{event.utterance} (if the pause is the end): {event.text}")
        elif event.type == "resumed":
            print(f"  <-  #{event.utterance} kept going; the early text above is withdrawn")
        elif event.type == "final":
            print(f"  ==  #{event.utterance} [{event.start:.2f}-{event.end:.2f}s] {event.text}")
        elif event.type == "closed":
            print(f"  closed: {event.speech_seconds:.2f}s of speech counted")


def from_file(session, path: Path, fast: bool) -> None:
    with wave.open(str(path)) as clip:
        if clip.getnchannels() != 1 or clip.getsampwidth() != 2:
            raise SystemExit(f"{path} must be 16-bit mono")
        frames = int(clip.getframerate() * CHUNK_SECONDS)
        # A second of silence at the end, so the last utterance ends the way
        # a speaker stopping does.
        audio = clip.readframes(clip.getnframes()) + b"\x00\x00" * clip.getframerate()
    step = frames * 2
    for start in range(0, len(audio), step):
        session.send(audio[start:start + step])
        show(session.poll())
        if not fast:
            time.sleep(CHUNK_SECONDS)


def from_microphone(session, rate: int) -> None:
    try:
        import sounddevice
    except ImportError:
        raise SystemExit("--mic needs sounddevice: pip install sounddevice") from None
    print("listening; Ctrl-C to finish")
    with sounddevice.RawInputStream(samplerate=rate, channels=1, dtype="int16",
                                    blocksize=int(rate * CHUNK_SECONDS)) as microphone:
        try:
            while True:
                pcm, _overflowed = microphone.read(int(rate * CHUNK_SECONDS))
                session.send(bytes(pcm))
                show(session.poll())
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recording", nargs="?", type=Path)
    parser.add_argument("--mic", action="store_true", help="transcribe the microphone instead of a file")
    parser.add_argument("--fast", action="store_true", help="send the file as fast as possible")
    parser.add_argument("--partials", action="store_true", help="live captions while each utterance is spoken")
    args = parser.parse_args()
    if not args.mic and args.recording is None:
        parser.error("give a 16-bit mono WAV, or --mic")

    if args.mic:
        rate = 16000
    else:
        with wave.open(str(args.recording)) as clip:
            rate = clip.getframerate()

    with Oragon(engine="embedded") as client:
        session = client.audio.live(sample_rate=rate, partials=args.partials)
        try:
            if args.mic:
                from_microphone(session, rate)
            else:
                from_file(session, args.recording, args.fast)
        finally:
            # The finals for whatever is still being transcribed, then "closed".
            show(session.close())


if __name__ == "__main__":
    main()
