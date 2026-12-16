# Examples

Each folder holds one runnable file. Install Oragon first:

```sh
pip install oragon
python examples/01-chat/chat.py
```

The first run of each model downloads it; later runs find it on disk.

| Folder | What it shows |
|---|---|
| [01-chat](01-chat/) | A reply, a stream, and many requests with async |
| [02-structured-output](02-structured-output/) | An invoice turned into validated JSON |
| [03-decisions](03-decisions/) | Route messages to your teams, the rest to a person |
| [04-tools](04-tools/) | Plain Python functions, the tool loop run for you |
| [05-documents](05-documents/) | Cited answers from a document, and a refusal when it doesn't say |
| [06-speech](06-speech/) | A recording, live transcription from a file or microphone, and speech over HTTP |
| [07-openai-clients](07-openai-clients/) | Python, JavaScript and curl against `oragon serve` |
| [08-concurrency](08-concurrency/) | 16 requests at once, and what the engine reports |
| [09-langchain](09-langchain/) | Oragon behind LangChain's OpenAI chat model |
| [10-any-model](10-any-model/) | Llama from Hugging Face, a file on disk, and your own fine-tune |
| [12-any-server-invoice](12-any-server-invoice/) | A small invoice app on Ollama, vLLM or any server, with offline tests (uses `uv`) |
| [13-voice](13-voice/) | Text to speech, a voice call you can talk over, and a take-turns assistant |
