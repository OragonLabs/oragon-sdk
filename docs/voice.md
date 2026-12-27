# Text to speech and voice calls

Both run on the engine, on your machine, through the same client as chat and
speech to text. Speech runs on the CPU, no GPU needed:
[measured speeds](../benchmarks/README.md#speech-and-voice-on-the-cpu).

## Text to speech

```python
from oragon import Oragon

with Oragon(engine="embedded") as client:
    speech = client.audio.speak("Your order ships on March 3rd.", voice="af_heart")
    speech.save("order.wav")

    for piece in client.audio.speak_stream("Hello. How can I help you today?"):
        if isinstance(piece, bytes):
            speaker.write(piece)   # the first words play while the rest is made
```

- English, in a natural voice: 16-bit mono PCM at 24 kHz (`speech.audio`,
  `speech.sample_rate`), or WAV with `format="wav"`.
- Numbers, years, ordinals and amounts are read as people say them ("1999",
  "21st", "$1,250.50").
- Every word is said. Give a pronunciation inline:
  `"[Oragon](/ˈɔɹəɡɑn/) is here"`.
- `client.audio.voices()` lists the voices; `speed=1.0` is normal.
- The voice model downloads the first time you use it.
- Beside a chat model, the voice model loads on the first
  spoken request or call, so the engine starts with less memory; that first
  reply takes about half a second longer, once.

Over HTTP it is OpenAI's speech API: `POST /v1/audio/speech` with `input`,
`voice`, `speed` and `response_format` (`wav`, the default, or `pcm`).

The free tier includes two voices and an hour of audio a month, per account
(or per computer without one), counted apart from speech-to-text hours; a plan
has more. Once they are used, `speak` raises `TtsAllowanceError` with the date
they start again. Up to 4 text-to-speech lanes free; more than 4 needs a
paid plan.

## Voice calls

`client.voice.open()` starts a call with an agent that listens and answers
out loud. Talk over it and it stops to listen; a short "mm-hm" does not stop
it. It answers once you have finished, not at the first pause, and what it
remembers saying is what you actually heard. No headset needed.

```python
from oragon import Oragon, LocalModel
from oragon.voice import LocalAudio   # pip install "oragon[voice]"


def find_table(people: int, time: str) -> str:
    """Find a free table."""
    return f"a table for {people} at {time}"


client = Oragon(model=LocalModel.QWEN2_5_1_5B)
with client.voice.open(instructions="You book tables at Mama's Kitchen.", tools=[find_table]) as call:
    call.say("Hello, Mama's Kitchen. How can I help?")
    with LocalAudio(call):
        for event in call.events():
            if event.type == "user_final":
                print("caller:", event.text)
            elif event.type == "reply_text":
                print("agent:", event.text)
```

`LocalAudio` is this computer's microphone and speaker. To use your own
audio, send it with `call.send()` and play the `"audio_out"` events. Leaving
the `with` block hangs up.

| Setting | What it does |
|---|---|
| `instructions` | Who the agent is and what it does |
| `history` | The conversation so far, as messages |
| `tools` | Functions the agent can call: it says something while yours runs |
| `voice`, `speed` | How it sounds (`client.audio.voices()` lists the voices) |
| `interruptions` | `False` lets it finish whatever is said over it |
| `turn` | `"smart"`: you can pause to think; `"silence"`: it answers after a pause; `"manual"`: it answers when you call `call.commit()` (push-to-talk) |

`call.say(text)` has it say a fixed line, and `call.interrupt()` stops it.
`call.commit()` ends your turn at once. On `AsyncOragon`,
`client.voice.open()` is the same call for asyncio (`async with`,
`async for event in call`), and async tool functions run on your event loop.

The free tier includes a monthly trial of call minutes, one call at a time,
on this computer. Once they are used, a new call raises
`VoiceTrialEndedError` with the date they start again; calls already running
finish. A plan has more minutes and more calls at once
(`VoiceAllowanceError` once a plan's minutes are used, `VoiceCallLimitError`
when every call is in use).

## Phone and browser calls (paid engine)

With a plan that includes voice calls, the paid engine also:

- answers phone numbers through Twilio, Telnyx, Vonage or a SIP trunk, with
  the keypad, a webhook for each call's events and tools, and placed calls
  (`client.voice.dial()`): [phone-calls.md](phone-calls.md);
- holds calls with a web page: [browser-calls.md](browser-calls.md).

```python
sid = client.voice.dial("+15550100", "+15550199", greeting="Hello, this is the clinic.")
```

The guides start the engine itself, `oragon-serve`; on a machine with a paid
plan, `python -m oragon download engine` fetches it and prints its path. The
free engine answers these routes with `voice_door_unavailable`
(`PaidPlanRequiredError` in the SDK).

See [examples/13-voice](../examples/13-voice/).
