# Oragon for JavaScript and TypeScript

One client for any model server that speaks the OpenAI API: Oragon's engine,
Ollama, LM Studio, vLLM, SGLang, LocalAI, Jan, Docker Model Runner or a cloud
API. Every server gets the same contract:

- the model's reasoning in one `reasoning` field, wherever the server put it;
- tool calls recovered when a model writes them as text;
- JSON checked against your schema, with one corrective round;
- a `Decision` when you ask the model to pick a label;
- typed errors that say whether a retry can help.

ESM with types. Node 18 or newer, and browsers. No dependencies.

> Not on npm yet. To try it, build it from this folder: `npm install && npm run build`.

## Start

```ts
import { Oragon, user } from "@oragonlabs/oragon";

const client = new Oragon({ baseUrl: "http://localhost:11434/v1" });
const reply = await client.chat.generate({ messages: [user("Name one primary colour.")] });
console.log(reply.choices[0].message.content);
```

`baseUrl: "auto"` (Node only) uses the first server on this machine's usual
ports that lists a model.

| Option | What it does |
| --- | --- |
| `baseUrl` | The server's address, or `"auto"`. Required. |
| `model` | The model to use when a call names none. Default: the first one the server lists. |
| `apiKey` | Sent as `Authorization: Bearer ...`. |
| `timeoutMs` | How long a request may take, or a stream may stay quiet. Default 600000. |
| `maxConcurrency` | The most requests this client runs at once. The rest wait their turn. |
| `retries` | Retries for a busy (503) or failed (5xx) server. Default 3. |
| `runtime` | Skip identifying the server, for example `"ollama"`. Useful in a browser. |
| `fetch` | A fetch to use instead of the global one. |
| `onWarning` | Where warnings go. Default: `console.warn`. |

## Chat

```ts
const reply = await client.chat.generate({
  messages: [system("Answer in one sentence."), user("Why is the sky blue?")],
  context: "The reader is ten years old.",
  settings: { temperature: 0.3, maxTokens: 200, thinking: false },
});
reply.choices[0].message.content;   // the answer
reply.choices[0].message.reasoning; // the reasoning, if the model gave any
```

`settings` takes `temperature`, `topP`, `topK`, `seed`, `stop`, `maxTokens`
and `thinking`. `thinking: false` asks a model that reasons to answer
directly, on servers that have a switch for it.

### Streaming

```ts
for await (const item of client.chat.generate({ messages, stream: true })) {
  if (typeof item === "string") process.stdout.write(item);
  else console.log("\n", item.usage); // the last item is the full response
}
```

Text comes in pieces, with reasoning and tool-call text held back. The last
item is the full response, with tool calls put together from their pieces.

## Tools

```ts
const weather = {
  type: "function",
  function: {
    name: "get_weather",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
};
const reply = await client.chat.generate({ messages, tools: [weather] });
for (const call of reply.choices[0].message.tool_calls ?? []) {
  const args = JSON.parse(call.function.arguments);
  // run the tool, then send its result back with toolResult(call.id, text)
}
```

Calls come back in `tool_calls` even when the model wrote them as text
(`<tool_call>` tags, `[TOOL_CALLS]`, plain or fenced JSON naming one of your
tools). Repeated calls are removed. `toolChoice` takes `"auto"`, `"none"`,
`"required"` or a tool's name. On a server that ignores a forced choice, the
SDK asks for the call in words and checks the reply.

## Checked JSON

```ts
const person = await client.chat.generate<{ name: string; age: number }>({
  messages: [user("Ada Lovelace was 36.")],
  responseSchema: {
    type: "object",
    properties: { name: { type: "string" }, age: { type: "integer" } },
    required: ["name", "age"],
  },
});
```

The result is the JSON value, checked against the schema (`type`,
`properties`, `required`, `items` and `enum`). If the reply does not match,
the model is told what was wrong and asked once more. If it still does not
match, `ExtractionError` is thrown with `errors` and the reply's `text`, so
half-valid data never reaches your code. With `tools`, a tool call is
returned as the response instead.

`responseFormat: { type: "json_object" }` returns any JSON object. With
`stream: true`, the stream shows only the JSON and its last item is the
checked value.

## Choices

```ts
const decision = await client.chat.generate({
  messages: [user("Thanks, the refund arrived!")],
  responseFormat: { type: "choice", choices: ["positive", "negative", "neutral"] },
});
if (decision.matched) console.log(decision.choice, decision.reason);
```

`choices` can also map each label to when it applies:
`{ refund: "asks for money back", other: "anything else" }`. If the model
answers without a label, it is asked once for the label alone. If there is
still none, `matched` is false and `choice` is null: the SDK never guesses.
`settings: { thinking: true }` adds a round where the model checks its own
answer.

## Errors

Every error is an `OragonError` with `code`, `retryable`, `retryAfter`
(seconds, when the server said) and `status`.

| Error | `code` | When |
| --- | --- | --- |
| `ServerNotRunningError` | `not_running` | Nothing answers at the address. |
| `EngineBusyError` | `overloaded` | The server is full. Retried with backoff first, honouring `Retry-After`. |
| `RateLimitedError` | `rate_limited` | Your key sent too many requests. Never retried for you. |
| `ContextOverflowError` | `context_overflow` | The input does not fit the model's context. |
| `ModelNotFoundError` | `model_not_found` | The server has no such model. On Ollama the message gives the `ollama pull` line. |
| `FeatureUnsupportedError` | `unsupported` | The server cannot do this, for example tools on a model without them. |
| `ServerError` | `server_error` | The server failed. Retryable for a 5xx. |
| `EngineTimeoutError` | `timeout` | No answer within `timeoutMs`. |
| `EngineUnauthorizedError` | `unauthorized` | The server refused the key. |
| `MalformedRequestError` | `malformed_request` | The request was wrong. |
| `TruncatedError` | `truncated` | JSON stopped at `maxTokens`. Raise it. |
| `ExtractionError` | `extraction_failed` | The reply never matched the schema. |

Input longer than a context size the server reports is refused before it is
sent. `overflow: "slide"` drops the oldest turns instead. Where the size is
only assumed, you get a warning.

Pass `signal` to any call to cancel it.

## What the server can do

```ts
const caps = await client.capabilities();
caps.tools;          // true, false, or null when unknown
caps.contextLength;  // and caps.contextSource: "server" or "assumed"
caps.lacks();        // what it is known not to do, in plain words
```

This reads the runtime's profile and, where it is cheap, the server's own
model details. `capabilities(model, { deep: true })` also sends two
one-token test requests. `await client.server()` gives the runtime, address
and model list.

## Embeddings

```ts
const vectors = await client.embeddings.create(["first text", "second text"]);
```

## Speech to text

```ts
const transcript = await client.audio.transcribe("note.m4a", { language: "en" });
transcript.text;
transcript.segments; // [{ start, end, text }]
```

Takes a file path (Node only), a `Blob` or `File`, or the bytes. Sent as
multipart form data to `/audio/transcriptions`.

## Voice calls in a browser

Oragon's paid engine can hold a voice call with a web page: the visitor
talks, the agent answers out loud, and the visitor can talk over it at any
time to stop it. Speakers work; headphones are not needed.

```ts
import { connectVoice } from "@oragonlabs/oragon";

// Your backend asks the engine for a call token and hands it to the page.
const { token, ice_servers } = await (await fetch("/my-backend/voice-token")).json();

const call = await connectVoice({
  url: "https://voice.example.com",
  token,
  iceServers: ice_servers,
  settings: { voice: "af_heart", greeting: "Hello, how can I help?" },
  on: {
    turn_end: (event) => console.log("you said:", event.text),
    reply_text: (event) => console.log("agent:", event.text),
  },
  tools: { weather: async ({ city }) => ({ city, sky: "clear" }) },
});

stopButton.onclick = () => call.interrupt();
hangUpButton.onclick = () => call.close();
```

`connectVoice` asks for the microphone, connects, and resolves once the call
is open. The agent's voice plays in an audio element it makes, or in
`audio` if you pass one.

| Option | What it does |
| --- | --- |
| `url` | The engine's address. |
| `token` | A call token from your backend. The page never needs the engine's own token. |
| `iceServers` | STUN and TURN servers; pass the `ice_servers` that came with the token. |
| `settings` | `voice`, `speed`, `turn` (`"smart"`, `"silence"` or `"manual"`), `interruptions` (`"on"` or `"off"`), `instructions`, `greeting`, `history`, `tools` (definitions). A token that fixed these wins. |
| `on`, `onEvent` | Functions for the call's events, by type, or all of them. |
| `tools` | Your functions, by name. The agent's tool calls run them and the result goes back. |
| `audio`, `microphone` | Your own audio element or microphone stream. |
| `onError` | The call failed after it opened. |

| Call | What it does |
| --- | --- |
| `say(text)` | The agent says a line now. |
| `interrupt()` | Stops the agent, like a stop button. |
| `commit()` | Ends the visitor's turn now (push to talk, `turn: "manual"`). |
| `toolResult(callId, result)` | Answers a `tool_call` event yourself. |
| `close()` | Ends the call after the turn in progress. `hangUp()` ends it at once. |

Events: `voice_ready`, `user_started`, `user_partial`, `user_final`,
`turn_end`, `reply_started`, `reply_text`, `agent_paused`, `agent_resumed`,
`interrupt`, `history_truncated`, `tool_call`, `reply_done`, `metrics`,
`voice_notice`, `voice_closed`, `error`.

A refusal is a typed error: `PaidPlanRequiredError` (the engine has no
browser calls), `VoiceCallLimitError` (as many calls are open as the plan
takes; retry later), `EngineUnauthorizedError` (the token was not taken).
A visitor behind a strict firewall needs a TURN server in `iceServers`.

## Runtime profiles

What each server is known to do lives in JSON files in `profiles/`, the same
files the Python SDK uses. `registerProfile({...})` adds or replaces one at
run time.

## Develop

```sh
npm install
npm test               # builds, checks the types, runs the tests against a fake server
npm run sync-profiles  # copies the profiles from ../src/oragon/runtimes/profiles
```

Apache 2.0.
