/** Embeddings on any server with `/v1/embeddings`. */

import { ModelNotFoundError, ServerError } from "./errors.js";
import { isObject } from "./profiles.js";
import type { Transport } from "./transport.js";

/** Words that mark an embedding model in a server's model list. */
const EMBED_HINTS = ["embed", "bge", "e5-", "gte", "nomic", "minilm", "mxbai"];

export interface EmbeddingOptions {
  model?: string;
  signal?: AbortSignal;
}

/** `client.embeddings`. */
export class EmbeddingsClient {
  constructor(private readonly transport: Transport) {}

  private async pick(model?: string): Promise<string> {
    if (model) return model;
    const server = await this.transport.server();
    const found = server.models.find((name) => EMBED_HINTS.some((hint) => name.toLowerCase().includes(hint)));
    if (found) return found;
    throw new ModelNotFoundError(`${server.name} lists no embedding model; pass model with the one to use`);
  }

  /** One vector per input text, in input order. */
  async create(input: string | readonly string[], options: EmbeddingOptions = {}): Promise<number[][]> {
    const texts = typeof input === "string" ? [input] : [...input];
    if (!texts.length) return [];
    const model = await this.pick(options.model);
    const body = await this.transport.postJson("/embeddings", { model, input: texts }, model, options.signal);
    const data = isObject(body) ? body.data : null;
    const server = await this.transport.server();
    if (!Array.isArray(data) || data.length !== texts.length) throw new ServerError(`${server.name} returned no embeddings`);
    const ordered = data
      .filter(isObject)
      .map((d, i) => ({ d, i: Number.isInteger(d.index) ? d.index : i }))
      .sort((a, b) => a.i - b.i);
    return ordered.map(({ d }) => {
      if (!Array.isArray(d.embedding)) throw new ServerError("an embedding in the server's answer was not a list of numbers");
      return d.embedding.map(Number);
    });
  }
}
