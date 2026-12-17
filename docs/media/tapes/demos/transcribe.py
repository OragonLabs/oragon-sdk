from oragon import Oragon

with Oragon() as client:
    transcript = client.audio.transcribe("meeting.wav")
print(transcript.text)
for segment in transcript.segments:
    print(f"[{segment.start:4.1f}s - {segment.end:4.1f}s] {segment.text}")
