"""Make meeting.wav for the speech-to-text demo, unless one is already there."""

from pathlib import Path

from oragon import Oragon

if not Path("meeting.wav").exists():
    with Oragon() as client:
        client.audio.speak("Thanks for joining. The launch moves to Friday, and Ada will send the "
                           "final numbers tomorrow morning.").save("meeting.wav")
