/**
 * `new Oragon({ baseUrl })`: one client for any server that speaks the
 * OpenAI API (Oragon's engine, Ollama, LM Studio, vLLM, SGLang, LocalAI,
 * Jan, cloud APIs), with the same contract on each.
 */

import { AudioClient } from "./audio.js";
import { ChatClient, type WarningHandler } from "./chat.js";
import type { DiscoverOptions, Server } from "./discover.js";
import { EmbeddingsClient } from "./embeddings.js";
import type { FetchLike } from "./env.js";
import type { Capabilities } from "./probe.js";
import { Transport } from "./transport.js";

export interface OragonOptions {
  /**
   * The server's OpenAI-compatible address, such as
   * "http://localhost:11434/v1", or "auto" (Node only) to use the first
   * server on this machine's usual ports that lists a model.
   */
  baseUrl: string;
  /** The model to use when a call names none. Default: the first one the server lists. */
  model?: string;
  /** Sent as `Authorization: Bearer <apiKey>`. */
  apiKey?: string;
  /** How long a request may take, or a stream may go quiet, in ms. Default 600000. */
  timeoutMs?: number;
  /** The most requests this client runs at once; the rest wait their turn. Default: no cap. */
  maxConcurrency?: number;
  /** How many times a busy server (503) or a failed one (5xx) is retried. Default 3. */
  retries?: number;
  /**
   * The runtime's profile id ("ollama", "vllm", ...), to skip identifying the
   * server: useful in a browser, where a server's native routes may refuse
   * cross-origin calls.
   */
  runtime?: string;
  /** A fetch to use instead of the global one. */
  fetch?: FetchLike;
  /** Where warnings go (input that may be cut, a budget spent reasoning). Default: console.warn. */
  onWarning?: WarningHandler;
  /** Where "auto" looks: other ports or hosts than the usual ones. */
  discover?: DiscoverOptions;
}

const consoleWarning: WarningHandler = ({ code, message }) => {
  (globalThis as any).console?.warn?.(`oragon [${code}]: ${message}`);
};

export class Oragon {
  readonly chat: ChatClient;
  readonly embeddings: EmbeddingsClient;
  readonly audio: AudioClient;
  private readonly transport: Transport;

  constructor(options: OragonOptions) {
    this.transport = new Transport(options);
    this.chat = new ChatClient(this.transport, options.model, options.onWarning ?? consoleWarning);
    this.embeddings = new EmbeddingsClient(this.transport);
    this.audio = new AudioClient(this.transport);
  }

  /** The server this client talks to: its runtime, address and models. Found on first use. */
  server(): Promise<Server> {
    return this.transport.server();
  }

  /**
   * What the server can do with `model` (the client's model by default):
   * the runtime profile plus the server's own metadata where it is cheap to
   * read. `deep: true` also sends one-token test requests.
   */
  capabilities(model?: string, options: { deep?: boolean } = {}): Promise<Capabilities> {
    return this.chat.capabilities(model, options);
  }
}
