from oragon import Oragon

with Oragon(model="qwen2.5-0.5b") as client:
    # the caller's voice, made with text to speech
    caller = client.audio.speak("Hi, do you have a table for two at eight tonight?")
    with client.voice.open(instructions="You book tables at Mama's Kitchen. Answer in one sentence.",
                           turn="manual", echo="none") as call:
        for start in range(0, len(caller.audio), 9600):   # 0.2 s at a time, as a microphone sends it
            call.send(caller.audio[start:start + 9600])
        call.commit()
        for event in call.events():
            if event.type in ("user_final", "turn_end", "reply_started", "reply_text", "reply_done"):
                print(f"{event.type:14} {event.text or ''}")
            if event.type == "reply_done":
                break
