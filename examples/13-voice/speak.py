"""Text to speech on the engine: a WAV file, then audio as it is made.

    python examples/13-voice/speak.py

The voice model downloads the first time. The free tier has two voices and
a monthly allowance of minutes.
"""

from oragon import Oragon


def main() -> None:
    with Oragon(engine="embedded") as client:
        print("voices:", ", ".join(client.audio.voices()))
        speech = client.audio.speak("Your order ships on March 3rd, for $1,250.50.", format="wav")
        speech.save("order.wav")
        print(f"order.wav: {speech.duration:.1f} seconds")

        played = 0
        for piece in client.audio.speak_stream("Hello. How can I help you today?"):
            if isinstance(piece, bytes):
                played += len(piece)  # send each piece to a speaker as it arrives
        print(f"streamed {played} bytes of 24 kHz audio")


if __name__ == "__main__":
    main()
