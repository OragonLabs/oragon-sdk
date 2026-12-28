# Speech to text

English speech to text, from recordings or a live microphone, on the same
engine. The audio never leaves the machine. It runs on the CPU, no GPU needed:
[measured speeds](../benchmarks/README.md#speech-and-voice-on-the-cpu).

**Before you build on it:** speech is free to try, 5 hours on each computer
with no account, then 10 hours a month with a free account. The first use
needs the internet; after that, speech works offline for about 10 days
between check-ins. See
[Free speech](#free-speech).

```python
from oragon import Oragon

with Oragon(engine="embedded") as client:      # no chat model needed for speech
    transcript = client.audio.transcribe("voice-note.opus")
    print(transcript.text)
    for segment in transcript.segments:
        print(segment.start, segment.end, segment.text)
```

Recordings in WAV, MP3, M4A, FLAC, Ogg or Opus, or raw 16-bit audio. Every
transcript has timed segments for captions, and says how much speech it
counted (`speech_seconds`).

## Live

```python
with client.audio.live(sample_rate=16000) as session:
    for chunk in microphone_chunks():       # raw 16-bit mono audio
        session.send(chunk)
        for event in session.poll():
            if event.type == "final":
                print(event.text)
```

Live sessions give partial captions (`partials=True`), an early transcript the
moment the speaker pauses, and each final in the order spoken. For voice
agents, `session.pause()` and `session.resume()` stop listening while your
agent speaks. `AsyncOragon` has the same calls with `await`.

## Over HTTP

Once the speech model is on disk (`oragon download oragon-speech-english-v2`),
`oragon serve` answers OpenAI's `/v1/audio/transcriptions`, so code written for
OpenAI's speech API works by changing the address:

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=oragon-speech-english-v2
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=oragon-speech-english-v2 -F response_format=srt   # or vtt
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
with open("meeting.wav", "rb") as audio:
    print(client.audio.transcriptions.create(model="oragon-speech-english-v2", file=audio).text)
```

Live sessions run over a WebSocket at `/v1/audio/live`.

## Free speech

- **Every computer gets a 5-hour free trial**, with no account (50 hours on
  0.1.15 and earlier).
- After that, a free account gives your connected computers 10 hours a month,
  shared between them.
- Up to 4 speech lanes free; more than 4 needs a paid plan. Paid plans add
  more hours.
- The first use needs the internet; after that, speech works offline for
  about 10 days between check-ins.
- Only speech is counted, never silence.

`oragon status` shows how much free speech is left on this computer.

Text to speech and voice calls are in [voice.md](voice.md).

See [examples/06-speech](../examples/06-speech/): a recording, live transcription from a file or
microphone, and speech over HTTP.
