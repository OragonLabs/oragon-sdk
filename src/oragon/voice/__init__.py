"""Voice agents: talk with an agent that listens and answers out loud.

    from oragon import Oragon
    from oragon.voice import LocalAudio

    client = Oragon()
    with client.voice.open(instructions="You book tables at Mama's Kitchen.") as call:
        with LocalAudio(call):
            for event in call.events():
                if event.type == "user_final":
                    print("caller:", event.text)
                elif event.type == "reply_text":
                    print("agent:", event.text)

The agent runs on Oragon's engine on this computer. Talk over it and it stops
to listen; it answers once you have finished. `client.voice.open()` opens a
call (`VoiceCall`); `LocalAudio` connects it to this computer's microphone and
speaker (`pip install "oragon[voice]"`), or send audio yourself with
`call.send()` and play the `"audio_out"` events.
"""

from ..schema.voice import VoiceEvent
from ._call import AsyncVoiceCall, VoiceCall
from ._local_audio import LocalAudio

__all__ = ["AsyncVoiceCall", "LocalAudio", "VoiceCall", "VoiceEvent"]
