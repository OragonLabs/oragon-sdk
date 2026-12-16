import assert from "node:assert/strict";
import { after, before, describe, test } from "node:test";

import {
  ContextOverflowError,
  Decision,
  ExtractionError,
  MalformedRequestError,
  Oragon,
  TruncatedError,
  user,
} from "../dist/index.js";
import { chunk, collect, completion, generic, ollama, startServer, warnings } from "./fake-server.mjs";

const WEATHER = {
  type: "function",
  function: {
    name: "get_weather",
    description: "Weather for a city.",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
};

/** A server whose chat route answers from `replies` in turn (the last one repeats). */
async function serve(replies, routes = generic()) {
  let turn = 0;
  const server = await startServer((request) => {
    if (request.path === "/v1/chat/completions") {
      const reply = replies[Math.min(turn++, replies.length - 1)];
      return typeof reply === "function" ? reply(request) : reply;
    }
    return routes(request);
  });
  const client = new Oragon({ baseUrl: server.url + "/v1", onWarning: warnings() });
  return { server, client };
}

describe("plain chat", () => {
  test("returns a completion with the server's model and usage", async () => {
    const { server, client } = await serve([{ json: completion("Blue.") }]);
    try {
      const reply = await client.chat.generate({ messages: [user("Name a colour.")] });
      assert.equal(reply.choices[0].message.content, "Blue.");
      assert.equal(reply.choices[0].finish_reason, "stop");
      assert.equal(reply.usage.total_tokens, 15);
      const [sent] = server.chats();
      assert.equal(sent.model, "m", "the first listed model is used when none is named");
      assert.deepEqual(sent.messages, [{ role: "user", content: "Name a colour." }]);
    } finally {
      await server.close();
    }
  });

  test("reasoning lands in one field, from a server field or inline tags", async () => {
    const { server, client } = await serve([
      { json: completion("Paris.", { message: { reasoning_content: "The capital is Paris." } }) },
      { json: completion("<think>Count the letters.</think>Five.") },
    ]);
    try {
      const a = await client.chat.generate({ messages: [user("Capital of France?")] });
      assert.equal(a.choices[0].message.content, "Paris.");
      assert.equal(a.choices[0].message.reasoning, "The capital is Paris.");
      const b = await client.chat.generate({ messages: [user("Letters in 'apple'?")] });
      assert.equal(b.choices[0].message.content, "Five.");
      assert.equal(b.choices[0].message.reasoning, "Count the letters.");
    } finally {
      await server.close();
    }
  });

  test("settings map to the wire, and context joins the system turn", async () => {
    const { server, client } = await serve([{ json: completion("ok") }]);
    try {
      await client.chat.generate({
        messages: [{ role: "system", content: "Be brief." }, user("hi")],
        context: "The user is in Lagos.",
        settings: { temperature: 0.2, topP: 0.9, topK: 20, seed: 7, stop: ["\n\n"], maxTokens: 64 },
      });
      const [sent] = server.chats();
      assert.equal(sent.temperature, 0.2);
      assert.equal(sent.top_p, 0.9);
      assert.equal(sent.top_k, 20, "top_k is sent to a server on this machine");
      assert.equal(sent.seed, 7);
      assert.deepEqual(sent.stop, ["\n\n"]);
      assert.equal(sent.max_tokens, 64);
      assert.equal(sent.messages[0].content, "Be brief.\n\nThe user is in Lagos.");
    } finally {
      await server.close();
    }
  });
});

describe("tool calls", () => {
  const cases = {
    "tool_calls field": completion(null, {
      message: {
        tool_calls: [{ id: "c1", type: "function", function: { name: "get_weather", arguments: '{"city": "Lagos",}' } }],
      },
    }),
    "<tool_call> tags": completion('<tool_call>{"name": "get_weather", "arguments": {"city": "Lagos"}}</tool_call>'),
    "bare JSON naming the tool": completion('{"name": "get_weather", "arguments": {"city": "Lagos"}}'),
    "[TOOL_CALLS] marker": completion('[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Lagos"}}]'),
    "fenced JSON": completion('```json\n{"name": "get_weather", "parameters": {"city": "Lagos"}}\n```'),
  };
  for (const [name, body] of Object.entries(cases)) {
    test(`recovered from ${name}`, async () => {
      const { server, client } = await serve([{ json: body }]);
      try {
        const reply = await client.chat.generate({ messages: [user("Weather in Lagos?")], tools: [WEATHER] });
        const message = reply.choices[0].message;
        assert.equal(reply.choices[0].finish_reason, "tool_calls");
        assert.equal(message.content, null);
        assert.equal(message.tool_calls.length, 1);
        assert.equal(message.tool_calls[0].function.name, "get_weather");
        assert.equal(message.tool_calls[0].function.arguments, '{"city":"Lagos"}');
        assert.match(message.tool_calls[0].id, /\S/);
        assert.deepEqual(server.chats()[0].tools, [WEATHER]);
      } finally {
        await server.close();
      }
    });
  }

  test("duplicates and empty tool_calls are removed", async () => {
    const call = { type: "function", function: { name: "get_weather", arguments: '{"city":"Lagos"}' } };
    const { server, client } = await serve([
      { json: completion(null, { message: { tool_calls: [call, { ...call, id: "x" }] } }) },
      { json: completion("Sunny.", { message: { tool_calls: [] } }) },
    ]);
    try {
      const a = await client.chat.generate({ messages: [user("?")], tools: [WEATHER] });
      assert.equal(a.choices[0].message.tool_calls.length, 1);
      const b = await client.chat.generate({ messages: [user("?")], tools: [WEATHER] });
      assert.equal(b.choices[0].message.content, "Sunny.");
      assert.equal("tool_calls" in b.choices[0].message, false);
      assert.equal(b.choices[0].finish_reason, "stop");
    } finally {
      await server.close();
    }
  });

  test("JSON naming an undeclared tool stays text", async () => {
    const text = '{"name": "delete_everything", "arguments": {}}';
    const { server, client } = await serve([{ json: completion(text) }]);
    try {
      const reply = await client.chat.generate({ messages: [user("?")], tools: [WEATHER] });
      assert.equal(reply.choices[0].message.content, text);
      assert.equal(reply.choices[0].message.tool_calls, undefined);
    } finally {
      await server.close();
    }
  });

  test("an unreadable tag gets one corrective round", async () => {
    const { server, client } = await serve([
      { json: completion("<tool_call>{name: get_weather}</tool_call>") },
      { json: completion('<tool_call>{"name": "get_weather", "arguments": {"city": "Lagos"}}</tool_call>') },
    ]);
    try {
      const reply = await client.chat.generate({ messages: [user("?")], tools: [WEATHER] });
      assert.equal(reply.choices[0].message.tool_calls[0].function.name, "get_weather");
      const second = server.chats()[1].messages.at(-1);
      assert.match(second.content, /could not be read/);
    } finally {
      await server.close();
    }
  });

  test("a forced tool on a server that ignores tool_choice is asked for in words", async () => {
    const { server, client } = await serve(
      [
        { json: completion("I think it is sunny.") },
        { json: completion('{"name": "get_weather", "arguments": {"city": "Lagos"}}') },
      ],
      ollama({ models: ["chat-model"] }),
    );
    try {
      const reply = await client.chat.generate({ messages: [user("?")], tools: [WEATHER], toolChoice: "get_weather" });
      assert.equal(reply.choices[0].message.tool_calls[0].function.name, "get_weather");
      const [first, second] = server.chats();
      assert.equal(first.tool_choice, undefined, "Ollama ignores tool_choice, so it is not sent");
      assert.match(second.messages.at(-1).content, /You must call the get_weather tool now/);
    } finally {
      await server.close();
    }
  });

  test("toolChoice none sends no tools", async () => {
    const { server, client } = await serve([{ json: completion("ok") }]);
    try {
      await client.chat.generate({ messages: [user("?")], tools: [WEATHER], toolChoice: "none" });
      assert.equal(server.chats()[0].tools, undefined);
    } finally {
      await server.close();
    }
  });
});

describe("checked JSON", () => {
  const SCHEMA = {
    type: "object",
    properties: {
      name: { type: "string" },
      age: { type: "integer" },
      mood: { type: "string", enum: ["happy", "sad"] },
      tags: { type: "array", items: { type: "string" } },
    },
    required: ["name", "age"],
  };

  test("returns the checked value, with the schema and instruction sent", async () => {
    const { server, client } = await serve([
      { json: completion('Here you go:\n```json\n{"name": "Ada", "age": 36, "mood": "happy", "tags": ["x"]}\n```') },
    ]);
    try {
      const data = await client.chat.generate({ messages: [user("Extract.")], responseSchema: SCHEMA });
      assert.deepEqual(data, { name: "Ada", age: 36, mood: "happy", tags: ["x"] });
      const [sent] = server.chats();
      assert.equal(sent.response_format.type, "json_schema");
      assert.deepEqual(sent.response_format.json_schema.schema, SCHEMA);
      assert.equal(sent.temperature, 0);
      assert.match(sent.messages[0].content, /Reply with one JSON value and nothing else/);
    } finally {
      await server.close();
    }
  });

  test("one corrective round quotes the errors", async () => {
    const { server, client } = await serve([
      { json: completion('{"name": "Ada", "age": "36", "mood": "angry"}') },
      { json: completion('{"name": "Ada", "age": 36, "mood": "sad"}') },
    ]);
    try {
      const data = await client.chat.generate({ messages: [user("Extract.")], responseSchema: SCHEMA });
      assert.deepEqual(data, { name: "Ada", age: 36, mood: "sad" });
      const retry = server.chats()[1].messages.at(-1);
      assert.equal(retry.role, "user");
      assert.match(retry.content, /age is not of type 'integer'/);
      assert.match(retry.content, /mood is not one of \["happy","sad"\]/);
    } finally {
      await server.close();
    }
  });

  test("still wrong after the retry: ExtractionError", async () => {
    const { server, client } = await serve([{ json: completion('{"name": "Ada"}') }]);
    try {
      await assert.rejects(
        client.chat.generate({ messages: [user("Extract.")], responseSchema: SCHEMA }),
        (error) => {
          assert.ok(error instanceof ExtractionError);
          assert.equal(error.code, "extraction_failed");
          assert.deepEqual(error.errors, ["missing required key age"]);
          assert.equal(error.text, '{"name": "Ada"}');
          return true;
        },
      );
      assert.equal(server.chats().length, 2);
    } finally {
      await server.close();
    }
  });

  test("a server that refuses json_schema is asked with json_object, and remembered", async () => {
    let calls = 0;
    const { server, client } = await serve([
      (request) => {
        calls++;
        if (request.json.response_format?.type === "json_schema") {
          return { status: 400, json: { error: { message: "response_format json_schema is not supported" } } };
        }
        return { json: completion('{"name": "Ada", "age": 36}') };
      },
    ]);
    try {
      await client.chat.generate({ messages: [user("a")], responseSchema: SCHEMA });
      await client.chat.generate({ messages: [user("b")], responseSchema: SCHEMA });
      const formats = server.chats().map((c) => c.response_format?.type);
      assert.deepEqual(formats, ["json_schema", "json_object", "json_object"]);
      assert.equal(calls, 3);
    } finally {
      await server.close();
    }
  });

  test("json_object format returns any object; a cut-off answer is TruncatedError", async () => {
    const { server, client } = await serve([
      { json: completion('{"a": 1}') },
      { json: completion('{"a": ', { finish_reason: "length" }) },
    ]);
    try {
      assert.deepEqual(await client.chat.generate({ messages: [user("x")], responseFormat: { type: "json_object" } }), { a: 1 });
      await assert.rejects(
        client.chat.generate({ messages: [user("x")], responseFormat: { type: "json_object" } }),
        TruncatedError,
      );
    } finally {
      await server.close();
    }
  });

  test("with tools, a tool call is returned as the response", async () => {
    const { server, client } = await serve([
      { json: completion('<tool_call>{"name": "get_weather", "arguments": {"city": "Lagos"}}</tool_call>') },
    ]);
    try {
      const result = await client.chat.generate({ messages: [user("x")], responseSchema: SCHEMA, tools: [WEATHER] });
      assert.equal(result.choices[0].message.tool_calls[0].function.name, "get_weather");
    } finally {
      await server.close();
    }
  });

  test("responseSchema and responseFormat together are refused", async () => {
    const client = new Oragon({ baseUrl: "http://127.0.0.1:9/v1" });
    await assert.rejects(
      client.chat.generate({ messages: [user("x")], responseSchema: {}, responseFormat: { type: "json_object" } }),
      MalformedRequestError,
    );
  });
});

describe("choice", () => {
  const FORMAT = { type: "choice", choices: ["positive", "negative"] };

  test("returns a Decision with the label and reason", async () => {
    const { server, client } = await serve([{ json: completion("Positive - the customer thanks the team.") }]);
    try {
      const decision = await client.chat.generate({ messages: [user("Thanks so much!")], responseFormat: FORMAT });
      assert.ok(decision instanceof Decision);
      assert.equal(decision.choice, "positive");
      assert.equal(decision.matched, true);
      assert.equal(decision.reason, "the customer thanks the team.");
      const [sent] = server.chats();
      assert.equal(sent.max_tokens, 24, "a decision round is capped short");
      assert.equal(sent.temperature, 0);
      assert.match(sent.messages[0].content, /Answer with one of these labels: positive, negative\./);
    } finally {
      await server.close();
    }
  });

  test("prose without a label gets one strict round", async () => {
    const { server, client } = await serve([
      { json: completion("They seem pleased overall.") },
      { json: completion("positive") },
    ]);
    try {
      const decision = await client.chat.generate({ messages: [user("Thanks!")], responseFormat: FORMAT });
      assert.equal(decision.choice, "positive");
      assert.equal(decision.reason, "They seem pleased overall.");
      const strict = server.chats()[1];
      assert.equal(strict.max_tokens, 8);
      assert.match(strict.messages.at(-1).content, /Reply with only one of these labels and nothing else: positive, negative\./);
    } finally {
      await server.close();
    }
  });

  test("no label at all: matched is false, never a guess", async () => {
    const { server, client } = await serve([{ json: completion("Hard to say.") }]);
    try {
      const decision = await client.chat.generate({ messages: [user("Hmm")], responseFormat: FORMAT });
      assert.equal(decision.matched, false);
      assert.equal(decision.choice, null);
    } finally {
      await server.close();
    }
  });

  test("thinking adds a check round that may change the answer", async () => {
    const { server, client } = await serve([
      { json: completion("positive") },
      { json: completion("On reflection the message is sarcastic.\nVERDICT: negative") },
    ]);
    try {
      const decision = await client.chat.generate({
        messages: [user("Great, another delay.")],
        responseFormat: { type: "choice", choices: { positive: "pleased", negative: "unhappy or sarcastic" } },
        settings: { thinking: true },
      });
      assert.equal(decision.choice, "negative");
      assert.equal(decision.reason, "On reflection the message is sarcastic.");
      assert.match(server.chats()[0].messages[0].content, /- negative: unhappy or sarcastic/);
    } finally {
      await server.close();
    }
  });

  test("choice with stream or tools is refused", async () => {
    const client = new Oragon({ baseUrl: "http://127.0.0.1:9/v1" });
    await assert.rejects(collect(client.chat.generate({ messages: [user("x")], responseFormat: FORMAT, stream: true })), MalformedRequestError);
    await assert.rejects(client.chat.generate({ messages: [user("x")], responseFormat: FORMAT, tools: [WEATHER] }), MalformedRequestError);
    await assert.rejects(
      client.chat.generate({ messages: [user("x")], responseFormat: { type: "choice", choices: ["yes", "YES"] } }),
      MalformedRequestError,
    );
  });
});

describe("streaming", () => {
  test("yields text pieces, then the final response with reasoning", async () => {
    const { server, client } = await serve([
      {
        sse: [
          chunk({ role: "assistant", content: "<thi" }),
          chunk({ content: "nk>Plan it.</th" }),
          chunk({ content: "ink>Hello" }),
          chunk({ content: ", world" }),
          "data: not json\n\n",
          chunk({ content: "." }, "stop"),
          { id: "chatcmpl-1", choices: [], usage: { prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 } },
        ],
      },
    ]);
    try {
      const items = await collect(client.chat.generate({ messages: [user("hi")], stream: true }));
      const final = items.pop();
      assert.equal(items.join(""), "Hello, world.");
      assert.ok(items.every((piece) => typeof piece === "string"));
      assert.equal(final.choices[0].message.content, "Hello, world.");
      assert.equal(final.choices[0].message.reasoning, "Plan it.");
      assert.equal(final.choices[0].finish_reason, "stop");
      assert.equal(final.usage.completion_tokens, 3);
      assert.equal(server.chats()[0].stream, true);
    } finally {
      await server.close();
    }
  });

  test("streamed tool-call pieces are assembled", async () => {
    const { server, client } = await serve([
      {
        sse: [
          chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: "" } }] }),
          chunk({ tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] }),
          chunk({ tool_calls: [{ index: 0, function: { arguments: ' "Lagos"}' } }] }),
          chunk({ tool_calls: [{ index: 1, id: "call_b", function: { name: "get_weather", arguments: '{"city": "Abuja"}' } }] }),
          chunk({}, "tool_calls"),
        ],
      },
    ]);
    try {
      const items = await collect(client.chat.generate({ messages: [user("?")], tools: [WEATHER], stream: true }));
      assert.equal(items.length, 1);
      const calls = items[0].choices[0].message.tool_calls;
      assert.deepEqual(
        calls.map((c) => [c.id, c.function.arguments]),
        [
          ["call_a", '{"city":"Lagos"}'],
          ["call_b", '{"city":"Abuja"}'],
        ],
      );
    } finally {
      await server.close();
    }
  });

  test("tool-call tags are held back from the text and parsed at the end", async () => {
    const { server, client } = await serve([
      {
        sse: [
          chunk({ content: "Checking. <tool_" }),
          chunk({ content: 'call>{"name": "get_weather", "arguments": {"city": "Lagos"}}</tool_call>' }),
          chunk({}, "stop"),
        ],
      },
    ]);
    try {
      const items = await collect(client.chat.generate({ messages: [user("?")], tools: [WEATHER], stream: true }));
      const final = items.pop();
      assert.equal(items.join(""), "Checking. ");
      assert.equal(final.choices[0].message.content, "Checking.");
      assert.equal(final.choices[0].message.tool_calls[0].function.arguments, '{"city":"Lagos"}');
    } finally {
      await server.close();
    }
  });

  test("with a schema, the stream shows the document and ends with the checked value", async () => {
    const { server, client } = await serve([
      { sse: [chunk({ content: 'Sure: {"name": ' }), chunk({ content: '"Ada", "age": 36} hope that helps' }), chunk({}, "stop")] },
      { sse: [chunk({ content: '{"name": "Ada"}' }), chunk({}, "stop")] },
    ]);
    const schema = { type: "object", properties: { name: { type: "string" }, age: { type: "integer" } }, required: ["age"] };
    try {
      const items = await collect(client.chat.generate({ messages: [user("x")], responseSchema: schema, stream: true }));
      const value = items.pop();
      assert.equal(items.join(""), '{"name": "Ada", "age": 36}');
      assert.deepEqual(value, { name: "Ada", age: 36 });
      await assert.rejects(
        collect(client.chat.generate({ messages: [user("x")], responseSchema: schema, stream: true })),
        ExtractionError,
      );
    } finally {
      await server.close();
    }
  });

  test("breaking out of a stream early releases it", async () => {
    const { server, client } = await serve([{ sse: [chunk({ content: "a" }), chunk({ content: "b" }), chunk({ content: "c" })] }]);
    try {
      for await (const piece of client.chat.generate({ messages: [user("x")], stream: true })) {
        assert.equal(piece, "a");
        break;
      }
      const again = await collect(client.chat.generate({ messages: [user("x")], stream: true }));
      assert.equal(again.length, 4);
    } finally {
      await server.close();
    }
  });
});

describe("context length", () => {
  let server;
  before(async () => {
    server = await startServer((request) => {
      if (request.path === "/v1/chat/completions") return { json: completion("ok") };
      return ollama({ models: ["small"], loaded: { small: 600 } })(request);
    });
  });
  after(() => server.close());

  const long = "word ".repeat(400); // about 500 tokens

  test("input that cannot fit a context the server reports is refused before sending", async () => {
    const client = new Oragon({ baseUrl: server.url + "/v1", onWarning: warnings() });
    await assert.rejects(
      client.chat.generate({ messages: [user(long), user(long)] }),
      (error) => error instanceof ContextOverflowError && /600-token context/.test(error.message),
    );
    assert.equal(server.chats().length, 0);
  });

  test('overflow: "slide" drops the oldest turns', async () => {
    const client = new Oragon({ baseUrl: server.url + "/v1", onWarning: warnings() });
    await client.chat.generate({
      messages: [{ role: "system", content: "sys" }, user(long), user("latest")],
      settings: { maxTokens: 200 },
      overflow: "slide",
    });
    const sent = server.chats().at(-1).messages;
    assert.deepEqual(
      sent.map((m) => m.content),
      ["sys", "latest"],
    );
  });

  test("an assumed context only warns", async () => {
    const quiet = await startServer((request) => {
      if (request.path === "/v1/chat/completions") return { json: completion("ok") };
      return ollama({ models: ["small"] })(request);
    });
    try {
      const seen = warnings();
      const client = new Oragon({ baseUrl: quiet.url + "/v1", onWarning: seen });
      await client.chat.generate({ messages: [user("word ".repeat(5000))] });
      await client.chat.generate({ messages: [user("word ".repeat(5000))] });
      const cut = seen.seen.filter((w) => w.code === "input_may_be_cut");
      assert.equal(cut.length, 1, "warned once");
      assert.match(cut[0].message, /may read only 4096/);
    } finally {
      await quiet.close();
    }
  });
});
