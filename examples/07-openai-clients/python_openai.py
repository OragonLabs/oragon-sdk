"""Use Oragon from the official OpenAI Python library.

    pip install oragon openai
    oragon serve qwen2.5-1.5b          # in another terminal
    python examples/07-openai-clients/python_openai.py
"""

import os

from openai import OpenAI

# On this machine no token is needed and any key works. For a server started
# with --expose or --auth-token, set ORAGON_AUTH_TOKEN to that token.
client = OpenAI(
    base_url=os.environ.get("ORAGON_URL", "http://127.0.0.1:8080/v1"),
    api_key=os.environ.get("ORAGON_AUTH_TOKEN", "local"),
)

reply = client.chat.completions.create(
    model="qwen2.5-1.5b",
    messages=[{"role": "user", "content": "Write a haiku about a quiet server room."}],
)
print(reply.choices[0].message.content)

print("\nstreaming: ", end="")
for chunk in client.chat.completions.create(
    model="qwen2.5-1.5b",
    messages=[{"role": "user", "content": "Count from one to five."}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
