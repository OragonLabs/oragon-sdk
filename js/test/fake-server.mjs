// A small fake model server for the tests: node:http, no dependencies.
// `handler(request)` returns a reply, or nothing for a 404.
//
// A reply is { status, json, text, headers, delayMs } or, for a stream,
// { sse: [event, ...] } where an event is an object (sent as `data: <json>`)
// or a raw string written as it is.
import http from "node:http";

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export async function startServer(handler) {
  const requests = [];
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const raw = Buffer.concat(chunks);
    const url = new URL(req.url, "http://localhost");
    let json = null;
    try {
      json = JSON.parse(raw.toString("utf8"));
    } catch {}
    const request = { method: req.method, path: url.pathname, headers: req.headers, raw, json };
    requests.push(request);
    let reply;
    try {
      reply = (await handler(request, requests)) ?? { status: 404, json: { error: { message: "not found" } } };
    } catch (error) {
      reply = { status: 500, json: { error: { message: String(error) } } };
    }
    if (reply.delayMs) await pause(reply.delayMs);
    if (reply.sse) {
      res.writeHead(200, { "content-type": "text/event-stream" });
      for (const event of reply.sse) {
        res.write(typeof event === "string" ? event : `data: ${JSON.stringify(event)}\n\n`);
        await pause(1);
      }
      res.end("data: [DONE]\n\n");
      return;
    }
    const text = reply.text ?? JSON.stringify(reply.json ?? {});
    res.writeHead(reply.status ?? 200, {
      "content-type": reply.text != null ? "text/plain" : "application/json",
      ...reply.headers,
    });
    res.end(text);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}`,
    port,
    requests,
    /** The chat requests the server received, parsed. */
    chats: () => requests.filter((r) => r.path.endsWith("/chat/completions")).map((r) => r.json),
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections?.();
        server.close(resolve);
      }),
  };
}

/** An OpenAI chat completion body. */
export function completion(content, extra = {}) {
  const { message = {}, finish_reason = "stop", usage, ...rest } = extra;
  return {
    id: "chatcmpl-1",
    object: "chat.completion",
    created: 1700000000,
    model: "m",
    choices: [{ index: 0, message: { role: "assistant", content, ...message }, finish_reason }],
    usage: usage ?? { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
    ...rest,
  };
}

/** One streamed chunk carrying `delta`. */
export function chunk(delta, finish_reason = null) {
  return { id: "chatcmpl-1", object: "chat.completion.chunk", model: "m", choices: [{ index: 0, delta, finish_reason }] };
}

/** Routes of a generic OpenAI-compatible server listing `models`. */
export function generic(models = ["m"]) {
  return (request) => {
    if (request.method === "GET" && request.path === "/v1/models") {
      return { json: { object: "list", data: models.map((id) => ({ id, object: "model", owned_by: "someone" })) } };
    }
    return undefined;
  };
}

/** Routes of a fake Ollama: version, model list, /api/show and /api/ps. */
export function ollama({ models = ["chat-model"], capabilities = ["completion", "tools"], loaded = {} } = {}) {
  const base = generic(models);
  return (request) => {
    if (request.path === "/api/version") return { json: { version: "0.12.0" } };
    if (request.path === "/api/show") return { json: { capabilities } };
    if (request.path === "/api/ps") {
      return { json: { models: Object.entries(loaded).map(([name, context_length]) => ({ name, model: name, context_length })) } };
    }
    return base(request);
  };
}

/** Collect everything an async iterator yields. */
export async function collect(iterable) {
  const items = [];
  for await (const item of iterable) items.push(item);
  return items;
}

/** A warning handler that keeps the warnings. */
export function warnings() {
  const seen = [];
  const handler = (warning) => seen.push(warning);
  handler.seen = seen;
  return handler;
}
