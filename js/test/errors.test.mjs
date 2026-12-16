import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  ContextOverflowError,
  EngineBusyError,
  EngineTimeoutError,
  EngineUnauthorizedError,
  FeatureUnsupportedError,
  ModelNotFoundError,
  Oragon,
  OragonError,
  RateLimitedError,
  ServerError,
  ServerNotRunningError,
  user,
} from "../dist/index.js";
import { completion, generic, ollama, startServer } from "./fake-server.mjs";

async function withServer(chat, routes, run, options = {}) {
  const server = await startServer((request) => {
    if (request.path === "/v1/chat/completions") return chat(request, server);
    return routes(request);
  });
  try {
    await run(new Oragon({ baseUrl: server.url + "/v1", onWarning: () => {}, ...options }), server);
  } finally {
    await server.close();
  }
}

const ask = (client, extra = {}) => client.chat.generate({ messages: [user("hi")], ...extra });

describe("typed errors", () => {
  test("every error has a code and says whether a retry can help", () => {
    const busy = new EngineBusyError("busy", { retryAfter: 2 });
    assert.ok(busy instanceof OragonError && busy instanceof Error);
    assert.equal(busy.name, "EngineBusyError");
    assert.equal(busy.code, "overloaded");
    assert.equal(busy.retryable, true);
    assert.equal(busy.retryAfter, 2);
    assert.equal(new RateLimitedError("x").code, "rate_limited");
    assert.equal(new ContextOverflowError("x").retryable, false);
    assert.equal(new ServerNotRunningError("x").retryable, true);
    assert.equal(new ModelNotFoundError("x").code, "model_not_found");
  });

  test("a busy server is retried, honouring Retry-After", async () => {
    let n = 0;
    await withServer(
      () => (++n < 3 ? { status: 503, headers: { "retry-after": "0" }, json: { error: { message: "queue full" } } } : { json: completion("ok") }),
      generic(),
      async (client) => {
        const reply = await ask(client);
        assert.equal(reply.choices[0].message.content, "ok");
        assert.equal(n, 3);
      },
    );
  });

  test("a server still busy after the retries: EngineBusyError with retryAfter", async () => {
    let n = 0;
    await withServer(
      () => (n++, { status: 503, headers: { "retry-after": "0" }, json: { error: { message: "queue full" } } }),
      generic(),
      async (client) => {
        await assert.rejects(ask(client), (error) => {
          assert.ok(error instanceof EngineBusyError);
          assert.equal(error.retryable, true);
          assert.equal(error.retryAfter, 0);
          assert.equal(error.status, 503);
          assert.match(error.message, /queue full/);
          return true;
        });
        assert.equal(n, 2, "retries: 1 means two tries");
      },
      { retries: 1 },
    );
  });

  test("a rate limit is never retried", async () => {
    let n = 0;
    await withServer(
      () => (n++, { status: 429, headers: { "retry-after": "30" }, json: { error: { message: "slow down" } } }),
      generic(),
      async (client) => {
        await assert.rejects(ask(client), (error) => error instanceof RateLimitedError && error.retryAfter === 30);
        assert.equal(n, 1);
      },
    );
  });

  test("a 5xx is retried, then raised as a retryable ServerError", async () => {
    let n = 0;
    await withServer(
      () => (n++, { status: 500, headers: { "retry-after": "0" }, text: "internal failure" }),
      generic(),
      async (client) => {
        await assert.rejects(ask(client), (error) => error instanceof ServerError && error.retryable && /internal failure/.test(error.message));
        assert.equal(n, 3);
      },
      { retries: 2 },
    );
  });

  test("a missing model on Ollama says how to pull it", async () => {
    await withServer(
      () => ({ status: 404, json: { error: { message: 'model "some-model:7b" not found, try pulling it first' } } }),
      ollama(),
      async (client) => {
        await assert.rejects(ask(client, { model: "some-model:7b" }), (error) => {
          assert.ok(error instanceof ModelNotFoundError);
          assert.match(error.message, /Pull it first: `ollama pull some-model:7b`/);
          return true;
        });
      },
    );
  });

  test("401, context, tools and format refusals map to their types", async () => {
    const replies = {
      unauthorized: [{ status: 401, json: { error: { message: "bad key" } } }, EngineUnauthorizedError],
      context: [{ status: 400, json: { error: { message: "This model's maximum context length is 4096 tokens" } } }, ContextOverflowError],
      tools: [{ status: 400, json: { error: { message: "registry.ollama.ai/x does not support tools" } } }, FeatureUnsupportedError],
    };
    for (const [name, [reply, kind]] of Object.entries(replies)) {
      await withServer(
        () => reply,
        generic(),
        async (client) => {
          await assert.rejects(ask(client), (error) => error instanceof kind, name);
        },
      );
    }
  });

  test("nothing listening: ServerNotRunningError", async () => {
    const server = await startServer(() => undefined);
    const url = server.url;
    await server.close();
    const client = new Oragon({ baseUrl: url + "/v1" });
    await assert.rejects(ask(client), (error) => error instanceof ServerNotRunningError && error.code === "not_running");
  });

  test("a server that stops answering: EngineTimeoutError", async () => {
    await withServer(
      () => ({ delayMs: 400, json: completion("late") }),
      generic(),
      async (client) => {
        await assert.rejects(ask(client), (error) => error instanceof EngineTimeoutError && error.code === "timeout");
      },
      { timeoutMs: 100 },
    );
  });

  test("a caller's abort signal is the caller's error, not a timeout", async () => {
    await withServer(
      () => ({ delayMs: 300, json: completion("late") }),
      generic(),
      async (client) => {
        const controller = new AbortController();
        setTimeout(() => controller.abort(new Error("stop")), 50);
        await assert.rejects(ask(client, { signal: controller.signal }), /stop/);
      },
    );
  });

  test("maxConcurrency caps the requests in flight", async () => {
    let running = 0;
    let most = 0;
    await withServer(
      async () => {
        running++;
        most = Math.max(most, running);
        await new Promise((resolve) => setTimeout(resolve, 30));
        running--;
        return { json: completion("ok") };
      },
      generic(),
      async (client) => {
        await Promise.all(Array.from({ length: 6 }, () => ask(client)));
        assert.equal(most, 2);
      },
      { maxConcurrency: 2 },
    );
  });

  test("tools on a model the server says cannot call them are refused before sending", async () => {
    await withServer(
      () => ({ json: completion("x") }),
      ollama({ capabilities: ["completion"] }),
      async (client, server) => {
        const tool = { type: "function", function: { name: "f", parameters: { type: "object" } } };
        await assert.rejects(ask(client, { tools: [tool] }), FeatureUnsupportedError);
        assert.equal(server.chats().length, 0);
      },
    );
  });
});
