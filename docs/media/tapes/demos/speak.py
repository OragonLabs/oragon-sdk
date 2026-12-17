from oragon import Oragon

with Oragon() as client:
    print("voices:", ", ".join(client.audio.voices()))
    speech = client.audio.speak("Your order ships on March 3rd, for $1,250.50.")
speech.save("order.wav")
print(f"order.wav: {speech.duration:.1f} seconds of speech")
