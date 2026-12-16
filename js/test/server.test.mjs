import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Capabilities, Oragon, discover, identify, profile, profiles, registerProfile } from "../dist/index.js";
import { generic, ollama, startServer } from "./fake-server.mjs";

describe("finding the server", () => {
  test("every profile the Python SDK ships is here", () => {
    const ids = [...profiles().keys()].sort();
    for (const id of ["generic", "lmstudio", "ollama", "openai", "oragon", "vllm"]) assert.ok(ids.includes(id), id);
    assert.equal(profile("ollama").supports("tool_choice"), false);
    assert.equal(profile("nothing-like-it").id, "generic");
  });

  test("identifies Ollama by its version route", async () => {
    const server = await startServer(ollama({ models: ["chat-model", "nomic-embed-text"] }));
    try {
      const found = await identify(server.url);
      assert.equal(found.runtime, "ollama");
      assert.equal(found.name, "Ollama");
      assert.equal(found.baseUrl, server.url + "/v1");
      assert.deepEqual(found.models, ["chat-model", "nomic-embed-text"]);
      assert.equal(found.version, "0.12.0");
      assert.equal(found.local, true);
    } finally {
      await server.close();
    }
  });

  test("identifies vLLM and Oragon's engine by who owns the models", async () => {
    for (const [owner, runtime] of [["vllm", "vllm"], ["oragon", "oragon"]]) {
      const server = await startServer((request) =>
        request.path === "/v1/models" ? { json: { data: [{ id: "m", owned_by: owner }] } } : undefined,
      );
      try {
        assert.equal((await identify(server.url + "/v1")).runtime, runtime);
      } finally {
        await server.close();
      }
    }
  });

  test("anything else that lists models is a generic server", async () => {
    const server = await startServer(generic(["a", "b"]));
    try {
      const client = new Oragon({ baseUrl: server.url + "/v1" });
      const found = await client.server();
      assert.equal(found.runtime, "generic");
      assert.deepEqual(found.models, ["a", "b"]);
    } finally {
      await server.close();
    }
  });

  test("runtime skips identification", async () => {
    const server = await startServer(generic(["a"]));
    try {
      const found = await new Oragon({ baseUrl: server.url + "/v1", runtime: "ollama" }).server();
      assert.equal(found.runtime, "ollama");
      assert.ok(server.requests.every((r) => r.path === "/v1/models"));
    } finally {
      await server.close();
    }
  });

  test('"auto" finds a local server on the ports it checks', async () => {
    const server = await startServer(ollama());
    try {
      const all = await discover({ ports: [server.port] });
      assert.equal(all.length, 1);
      assert.equal(all[0].runtime, "ollama");
      const client = new Oragon({ baseUrl: "auto", discover: { ports: [server.port] } });
      assert.equal((await client.server()).baseUrl, server.url + "/v1");
    } finally {
      await server.close();
    }
  });

  test('"auto" with nothing running names what it checked', async () => {
    const server = await startServer(() => undefined);
    const port = server.port;
    await server.close();
    const client = new Oragon({ baseUrl: "auto", discover: { ports: [port] } });
    await assert.rejects(client.server(), (error) => error.code === "not_running" && error.message.includes(`127.0.0.1:${port}`));
  });

  test("a registered profile is used", async () => {
    registerProfile({ id: "myserver", name: "My server", fingerprint: [{ path: "/whoami", has_key: "mine" }] });
    const server = await startServer((request) =>
      request.path === "/whoami" ? { json: { mine: true } } : generic()(request),
    );
    try {
      assert.equal((await identify(server.url)).name, "My server");
    } finally {
      await server.close();
    }
  });
});

describe("capabilities", () => {
  test("profile plus Ollama's own metadata", async () => {
    const server = await startServer(ollama({ models: ["chat-model"], capabilities: ["completion", "tools", "thinking"], loaded: { "chat-model": 8192 } }));
    try {
      const caps = await new Oragon({ baseUrl: server.url + "/v1" }).capabilities();
      assert.ok(caps instanceof Capabilities);
      assert.equal(caps.runtime, "ollama");
      assert.equal(caps.model, "chat-model");
      assert.equal(caps.tools, true);
      assert.equal(caps.reasoning, true);
      assert.equal(caps.toolChoice, false);
      assert.equal(caps.contextLength, 8192);
      assert.equal(caps.contextSource, "server");
      assert.equal(caps.enforcedSchema, false);
      assert.ok(caps.lacks().includes("forced tool choice (the SDK asks and checks instead)"));
    } finally {
      await server.close();
    }
  });

  test("deep asks the server with one-token requests", async () => {
    const server = await startServer((request) => {
      if (request.path === "/v1/chat/completions") {
        return request.json.tools ? { json: { choices: [{ message: { content: "" } }] } } : { status: 400, json: { error: "no" } };
      }
      return generic()(request);
    });
    try {
      const caps = await new Oragon({ baseUrl: server.url + "/v1" }).capabilities(undefined, { deep: true });
      assert.equal(caps.tools, true);
      assert.equal(caps.jsonSchema, false);
      assert.ok(server.chats().every((c) => c.max_tokens === 1));
    } finally {
      await server.close();
    }
  });
});

describe("embeddings and audio", () => {
  test("embeddings come back in input order, with the embedding model picked from the list", async () => {
    const server = await startServer((request) => {
      if (request.path === "/v1/embeddings") {
        return {
          json: {
            data: [
              { index: 1, embedding: [0, 1] },
              { index: 0, embedding: [1, 0] },
            ],
          },
        };
      }
      return generic(["chat-model", "nomic-embed-text"])(request);
    });
    try {
      const client = new Oragon({ baseUrl: server.url + "/v1" });
      assert.deepEqual(await client.embeddings.create(["a", "b"]), [
        [1, 0],
        [0, 1],
      ]);
      assert.equal(server.requests.at(-1).json.model, "nomic-embed-text");
      assert.deepEqual(await client.embeddings.create([]), []);
    } finally {
      await server.close();
    }
  });

  test("transcribe sends multipart form data and reads the segments", async () => {
    const server = await startServer((request) => {
      if (request.path === "/v1/audio/transcriptions") {
        return {
          json: {
            text: " Hello there. ",
            duration: 2.5,
            segments: [{ start: 0, end: 2.5, text: " Hello there." }],
          },
        };
      }
      return generic(["whisper-1"])(request);
    });
    try {
      const client = new Oragon({ baseUrl: server.url + "/v1" });
      const audio = new Uint8Array([82, 73, 70, 70, 0, 0, 0, 0]);
      const result = await client.audio.transcribe(audio, { language: "en", filename: "note.wav" });
      assert.deepEqual(result, {
        text: "Hello there.",
        segments: [{ start: 0, end: 2.5, text: "Hello there." }],
        duration: 2.5,
        speechSeconds: 2.5,
      });
      const sent = server.requests.at(-1);
      assert.match(sent.headers["content-type"], /^multipart\/form-data; boundary=/);
      const body = sent.raw.toString("latin1");
      assert.match(body, /name="file"; filename="note.wav"/);
      assert.match(body, /name="model"\r\n\r\nwhisper-1/);
      assert.match(body, /name="language"\r\n\r\nen/);
      assert.match(body, /RIFF/);
    } finally {
      await server.close();
    }
  });

  test("a server without a speech route says so", async () => {
    const server = await startServer((request) =>
      request.path === "/api/v0/models" ? { json: { data: [] } } : generic(["m"])(request),
    );
    try {
      const client = new Oragon({ baseUrl: server.url + "/v1" });
      assert.equal((await client.server()).runtime, "lmstudio");
      await assert.rejects(client.audio.transcribe(new Uint8Array([1])), (error) => error.code === "unsupported");
    } finally {
      await server.close();
    }
  });
});
