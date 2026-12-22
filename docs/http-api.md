# Serving over HTTP

```sh
oragon serve qwen2.5-1.5b                    # this machine only: 127.0.0.1:8080
oragon serve qwen2.5-1.5b --expose           # other machines on your network
oragon serve qwen2.5-1.5b --tunnel           # a public HTTPS link
ORAGON_AUTH_TOKEN="$TOKEN" oragon serve qwen2.5-1.5b --host 0.0.0.0 --port 9000
```

`--expose` and `--tunnel` create an access token for the run unless you set
`ORAGON_AUTH_TOKEN`. Set the token in the environment rather than with
`--auth-token`: other users on the machine can read command lines. Binding to
a network address without a token is refused at startup, and `--tunnel`
always needs one.

Over a network the API is plain HTTP, so the token and prompts travel as
they are. Keep it on a private network, or put a TLS proxy (Caddy, nginx) in
front. `--tunnel` is HTTPS already.

Send the token as a bearer token:

```python
from openai import OpenAI

client = OpenAI(base_url="http://my-server:8080/v1", api_key=TOKEN)
client.chat.completions.create(model="qwen2.5-1.5b", messages=[...])
```

## One key per app

Several apps sharing one server each get their own key, from a JSON file:

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

Each app sends its own key as a bearer token, exactly as above.

| Field | What it does |
|---|---|
| `key` | The secret the app sends |
| `tenant` | The app's name, shown in errors and, on a paid plan, in usage on the Deployment page |
| `max_inflight` | Optional. How many of this app's requests run at once; more wait their turn |
| `requests_per_minute` | Optional. How many this app may start a minute; past it, a request is refused (`rate_limited`) with how long to wait, and nothing was generated |

- A request with no key or an unlisted one is refused (401).
- With `--auth-keys`, `--expose` creates no extra token. `ORAGON_AUTH_TOKEN`
  can be set as well, for one more caller with no limits.
- To revoke a key, delete its line and restart the server.
- Keep the file readable only by the user the server runs as. A file that
  does not parse stops the server from starting.

## Routes

| Route | What it is |
|---|---|
| `/` | the browser playground |
| `/v1/chat/completions` | chat, with streaming, tools and `response_format` |
| `/v1/embeddings` | vectors, for a vector database you already run |
| `/v1/audio/transcriptions` | speech to text from a recording; `srt` and `vtt` captions too |
| `/v1/audio/live` | a live speech session over a WebSocket |
| `/v1/audio/speech` | text to speech, as OpenAI's speech API takes it (`wav` or `pcm`) |
| `/v1/voice/live` | a voice call over a WebSocket (from this computer only, on the free engine) |
| `/v1/models` | what is loaded |
| `/health` | liveness |
| `/v1/status`, `/metrics` | load, queue and cache figures (behind the token, when one is set) |

When the engine cannot do something, it says so instead of improvising:
asking for a model it has not loaded is a `404`, not a quiet swap. When it is
full it answers `429` at once, which OpenAI clients retry.

## The playground

Open `http://127.0.0.1:8080/` for a chat pane, a structured-output demo, code
ready to copy, and a live console: tokens per second, lanes in use, requests
waiting, time to first word and cache reuse. It uses nothing from the
internet, so it works on an air-gapped machine.

## Repeated questions

`oragon serve --cache auto` answers a request it has already answered, word
for word, without generating it again. Only exact matches are served. Run
`--cache measure` first to see what it would save on your traffic.
