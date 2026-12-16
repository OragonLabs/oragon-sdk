/**
 * What one server and model can really do.
 *
 * The runtime's profile says what the runtime supports in general; this asks
 * the server about the model in hand, from native metadata where it is cheap
 * (Ollama's /api/show and /api/ps, LM Studio's model list, vLLM's
 * max_model_len, a server's /props). `deep: true` adds one-token
 * test requests for what metadata cannot say.
 */

import { authHeaders, getJson, type Server } from "./discover.js";
import { defaultFetch, withoutTrailingSlashes, type FetchLike } from "./env.js";
import { isObject } from "./profiles.js";

type Tri = boolean | null;

/** What a server and model support. Each feature is true, false, or null when unknown. */
export class Capabilities {
  runtime = "generic";
  model: string | null = null;
  /** Tokens the server reads for this model, where known. */
  contextLength: number | null = null;
  /** Where `contextLength` came from: "server", "assumed" or null. */
  contextSource: "server" | "assumed" | null = null;
  tools: Tri = null;
  toolChoice: Tri = null;
  jsonSchema: Tri = null;
  jsonObject: Tri = null;
  reasoning: Tri = null;
  vision: Tri = null;
  embeddings: Tri = null;
  transcription: Tri = null;
  rerank: Tri = null;
  responses: Tri = null;
  /** Whether the server enforces a JSON schema while the model writes (Oragon's engine). */
  enforcedSchema = false;
  /** Whether the server answers "busy" from a bounded queue (Oragon's engine). */
  boundedQueue = false;
  /** The runtime profile's notes, in plain words. */
  notes = "";

  constructor(fields: Partial<Capabilities> = {}) {
    Object.assign(this, fields);
  }

  /** What this server is known not to do, in plain words. */
  lacks(): string[] {
    const missing: string[] = [];
    if (this.tools === false) missing.push("tool calling with this model");
    if (this.toolChoice === false) missing.push("forced tool choice (the SDK asks and checks instead)");
    if (this.jsonSchema === false) missing.push("JSON schemas (the SDK checks the output and retries)");
    if (this.transcription === false) missing.push("speech to text");
    if (this.embeddings === false) missing.push("embeddings");
    if (this.contextSource !== "server") missing.push("reporting its context size (input may be cut without warning)");
    if (!this.enforcedSchema) missing.push("output enforced while the model writes");
    if (!this.boundedQueue) missing.push("a bounded queue that answers busy");
    return missing;
  }

  toJSON(): Record<string, unknown> {
    const { ...fields } = this;
    return fields;
  }
}

type Found = Partial<Capabilities>;

async function postJson(fetcher: FetchLike, url: string, body: unknown, apiKey: string | undefined, timeoutMs: number) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const reply = await fetcher(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders(apiKey) },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const text = await reply.text();
    let parsed: unknown = null;
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
    return { status: reply.status as number | null, body: parsed };
  } catch {
    return { status: null, body: null };
  } finally {
    clearTimeout(timer);
  }
}

type Native = (f: FetchLike, s: Server, model: string, found: Found, key: string | undefined, t: number) => Promise<void>;

const ollama: Native = async (fetcher, server, model, found, key, t) => {
  const [show, ps] = await Promise.all([
    postJson(fetcher, server.root + "/api/show", { model }, key, t),
    getJson(fetcher, server.root + "/api/ps", key, t),
  ]);
  if (show.status !== null && show.status < 400 && isObject(show.body) && Array.isArray(show.body.capabilities)) {
    const caps: unknown[] = show.body.capabilities;
    found.tools = caps.includes("tools");
    found.reasoning = caps.includes("thinking");
    found.vision = caps.includes("vision");
    found.embeddings = caps.includes("embedding") || null;
  }
  // The size a loaded model is actually served with; the model's own maximum
  // in /api/show is not what the server reads.
  const running = isObject(ps.body) && Array.isArray(ps.body.models) ? ps.body.models : [];
  for (const entry of running) {
    if (isObject(entry) && ([model, `${model}:latest`].includes(entry.name) || entry.model === model)) {
      if (Number.isInteger(entry.context_length) && entry.context_length > 0) {
        found.contextLength = entry.context_length;
        found.contextSource = "server";
      }
    }
  }
  if (found.contextLength == null) {
    // Not loaded: the size is the server's default, which depends on its GPU
    // memory. The smallest default is the honest assumption.
    found.contextLength = 4096;
    found.contextSource = "assumed";
  }
};

const lmstudio: Native = async (fetcher, server, model, found, key, t) => {
  const { body } = await getJson(fetcher, `${server.root}/api/v0/models/${encodeURIComponent(model)}`, key, t);
  if (!isObject(body)) return;
  for (const field of ["loaded_context_length", "max_context_length"]) {
    if (Number.isInteger(body[field]) && body[field] > 0) {
      found.contextLength = body[field];
      found.contextSource = "server";
      break;
    }
  }
  if (body.type === "vlm") found.vision = true;
  if (body.type === "embeddings") found.embeddings = true;
  if (Array.isArray(body.capabilities)) found.tools = body.capabilities.includes("tool_use");
};

const vllm: Native = async (fetcher, server, model, found, key, t) => {
  const { body } = await getJson(fetcher, withoutTrailingSlashes(server.baseUrl) + "/models", key, t);
  for (const entry of isObject(body) && Array.isArray(body.data) ? body.data : []) {
    if (isObject(entry) && entry.id === model && Number.isInteger(entry.max_model_len) && entry.max_model_len > 0) {
      found.contextLength = entry.max_model_len;
      found.contextSource = "server";
    }
  }
};

const llamacpp: Native = async (fetcher, server, _model, found, key, t) => {
  const { body } = await getJson(fetcher, server.root + "/props", key, t);
  if (!isObject(body)) return;
  const settings = body.default_generation_settings;
  let size = isObject(settings) ? settings.n_ctx : undefined;
  if (!Number.isInteger(size)) size = body.n_ctx;
  if (Number.isInteger(size) && size > 0) {
    found.contextLength = size;
    found.contextSource = "server";
  }
};

const NATIVE: Record<string, Native> = { ollama, lmstudio, vllm, llamacpp };

const ECHO_TOOL = {
  type: "function",
  function: {
    name: "echo",
    description: "Repeat a word.",
    parameters: { type: "object", properties: { word: { type: "string" } }, required: ["word"] },
  },
};
const TINY_SCHEMA = {
  type: "json_schema",
  json_schema: { name: "probe", schema: { type: "object", properties: { ok: { type: "boolean" } } } },
};

async function testRequest(
  fetcher: FetchLike,
  server: Server,
  apiKey: string | undefined,
  model: string,
  extra: Record<string, unknown>,
  timeoutMs: number,
): Promise<Tri> {
  const payload = { model, messages: [{ role: "user", content: "Say OK." }], max_tokens: 1, ...extra };
  const { status } = await postJson(fetcher, withoutTrailingSlashes(server.baseUrl) + "/chat/completions", payload, apiKey, timeoutMs);
  if (status === null) return null;
  if (status < 300) return true;
  if ([400, 422, 501].includes(status)) return false;
  return null;
}

export interface ProbeOptions {
  apiKey?: string;
  /** Also send one-token test requests for what metadata cannot say. */
  deep?: boolean;
  timeoutMs?: number;
  fetch?: FetchLike;
}

/** What `server` can do with `model` (its first listed model by default). */
export async function probe(server: Server, model?: string | null, options: ProbeOptions = {}): Promise<Capabilities> {
  const fetcher = options.fetch ?? defaultFetch();
  const timeoutMs = options.timeoutMs ?? 10_000;
  const name = model || server.models[0] || null;
  const prof = server.profile;
  const found: Found = {
    jsonSchema: prof.supports("json_schema"),
    jsonObject: prof.supports("json_object"),
    toolChoice: prof.supports("tool_choice"),
    transcription: prof.supports("transcription"),
    embeddings: prof.supports("embeddings"),
    rerank: prof.supports("rerank"),
    responses: prof.supports("responses"),
  };
  const native = NATIVE[server.runtime];
  if (native && name) {
    try {
      await native(fetcher, server, name, found, options.apiKey, timeoutMs);
    } catch {
      // Metadata is a bonus, never a failure.
    }
  }
  if (options.deep && name) {
    const [schema, tools] = await Promise.all([
      found.jsonSchema == null
        ? testRequest(fetcher, server, options.apiKey, name, { response_format: TINY_SCHEMA }, timeoutMs)
        : Promise.resolve(found.jsonSchema),
      found.tools == null
        ? testRequest(fetcher, server, options.apiKey, name, { tools: [ECHO_TOOL] }, timeoutMs)
        : Promise.resolve(found.tools),
    ]);
    found.jsonSchema = schema;
    found.tools = tools;
  }
  const oragon = server.runtime === "oragon";
  return new Capabilities({
    ...found,
    runtime: server.runtime,
    model: name,
    enforcedSchema: oragon,
    boundedQueue: oragon,
    notes: prof.notes,
  });
}
