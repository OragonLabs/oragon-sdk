"""Speech to text over HTTP, with OpenAI's own client.

    pip install oragon openai
    oragon download oragon-speech-english-v2      # once
    oragon serve                           # in another terminal
    python examples/06-speech/over_http.py recording.wav

`oragon serve` answers OpenAI's /v1/audio/transcriptions, so code written for
OpenAI's speech API runs against your own machine by changing the address.
The same call from curl:

    curl http://127.0.0.1:8080/v1/audio/transcriptions \\
      -F file=@recording.wav -F model=oragon-speech-english-v2

Add `-F response_format=srt` (or `vtt`) for captions.
"""

import sys

from openai import OpenAI


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python over_http.py <recording>")
    client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
    with open(sys.argv[1], "rb") as recording:
        transcript = client.audio.transcriptions.create(model="oragon-speech-english-v2", file=recording)
    print(transcript.text)

    with open(sys.argv[1], "rb") as recording:
        captions = client.audio.transcriptions.create(
            model="oragon-speech-english-v2", file=recording, response_format="srt")
    print(captions)


if __name__ == "__main__":
    main()
