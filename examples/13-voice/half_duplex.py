"""Half-duplex voice assistant: you talk, it answers out loud, you talk again.

    pip install "oragon[voice]"
    python examples/13-voice/half_duplex.py

Talk, then pause: it answers once you have finished. It does not listen while
it speaks, so it works with any speaker and uses no voice call minutes: it is
speech to text, chat and text to speech, one after the other. To talk over the
agent and have it stop, see full_duplex.py. Press Ctrl-C to stop.
"""

import queue

try:
    import sounddevice
except ImportError:
    raise SystemExit('this example needs sounddevice: pip install "oragon[voice]"') from None

from oragon import LocalModel, Oragon, assistant, system, user

LISTEN_RATE = 16000
PIECE = LISTEN_RATE // 10  # 100 ms of microphone audio a piece


def say(client: Oragon, text: str) -> None:
    """Speak `text` and return once it has been heard."""
    with sounddevice.RawOutputStream(samplerate=24000, channels=1, dtype="int16") as speaker:
        for piece in client.audio.speak_stream(text):
            if isinstance(piece, bytes):
                speaker.write(piece)


def main() -> None:
    heard: "queue.Queue[bytes]" = queue.Queue()
    history = [system("You are a friendly assistant. Answer in one or two short sentences.")]

    def capture(indata, _frames, _time, _status) -> None:
        heard.put(bytes(indata))

    with Oragon(model=LocalModel.QWEN2_5_1_5B) as client, client.audio.live(sample_rate=LISTEN_RATE) as session:
        microphone = sounddevice.RawInputStream(samplerate=LISTEN_RATE, channels=1, dtype="int16",
                                                blocksize=PIECE, callback=capture)
        print("Talk, then pause. Ctrl-C to stop.")
        with microphone:
            try:
                while True:
                    session.send(heard.get())
                    for event in session.poll():
                        if event.type != "final" or not event.text.strip():
                            continue
                        print(f"you:   {event.text}")
                        history.append(user(event.text))
                        reply = client.chat.generate(messages=history).choices[0].message.content
                        history.append(assistant(reply))
                        print(f"agent: {reply}")
                        session.pause()  # its own voice is not the user talking
                        say(client, reply)
                        session.resume()
                        while not heard.empty():  # what the microphone heard meanwhile
                            heard.get_nowait()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
