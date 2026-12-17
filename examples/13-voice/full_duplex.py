"""A voice agent you can talk over, through this computer's microphone and speaker.

    pip install "oragon[voice]"
    python examples/13-voice/full_duplex.py

Talk to it like a person: it answers once you have finished, and if you talk
while it speaks it stops to listen. No headset needed. It runs on the free
trial's voice call minutes; a plan has more. Press Ctrl-C to hang up.
"""

import datetime

from oragon import LocalModel, Oragon
from oragon.voice import LocalAudio

INSTRUCTIONS = (
    "You are the receptionist at Mama's Kitchen, a restaurant in Lagos. "
    "Help callers book a table. Keep answers short: this is a phone call."
)


def todays_date() -> str:
    """Today's date, for questions like "are you open tomorrow?"."""
    return datetime.date.today().strftime("%A %d %B %Y")


def find_table(people: int, time: str) -> str:
    """Find a free table for `people` at `time` (for example "8pm")."""
    return f"a table for {people} at {time}, by the window"


def main() -> None:
    with Oragon(model=LocalModel.QWEN2_5_1_5B) as client:
        with client.voice.open(instructions=INSTRUCTIONS, tools=[todays_date, find_table]) as call:
            call.say("Hello, Mama's Kitchen. How can I help?")
            with LocalAudio(call):
                print("Talk to the agent. Ctrl-C to hang up.")
                try:
                    for event in call.events():
                        if event.type == "user_final":
                            print(f"you:   {event.text}")
                        elif event.type == "reply_text":
                            print(f"agent: {event.text}")
                        elif event.type == "interrupt" and event.reason == "words":
                            print("       (you talked over it, so it stopped)")
                        elif event.type == "tool_call":
                            print(f"       (looking up {event.name})")
                except KeyboardInterrupt:
                    pass
        print(f"call over: {call.voice_seconds or 0:.0f} seconds")


if __name__ == "__main__":
    main()
