/**
 * One HTTP connection to a model server, shared by chat, audio and
 * embeddings. Finds the server on first use (so constructing a client never
 * waits), caps how many calls run at once, retries a busy server with
 * backoff, and turns every server's way of failing into a typed error.
 */

import {
  ContextOverflowError,
  EngineBusyError,
  EngineTimeoutError,
  EngineUnauthorizedError,
  FeatureUnsupportedError,
  MalformedRequestError,
  ModelNotFoundError,
  OragonError,
  RateLimitedError,
  ServerError,
  ServerNotRunningError,
} from "./errors.js";
import { authHeaders, resolve, type DiscoverOptions, type Server } from "./discover.js";
import { defaultFetch, sleep, withoutTrailingSlashes, type FetchLike } from "./env.js";
import { isObject } from "./profiles.js";

const RETRIES = 3;
const BACKOFF_CAP_S = 10;
const DEFAULT_TIMEOUT_MS = 600_000;

const CONTEXT =
  /context (?:length|window|size)|maximum context|too many tokens|prompt is too long|input is too long|exceeds the (?:model|maximum)|max_model_len|longer than the maximum/i;
const NO_MODEL = /model ['"]?[^'"]*['"]? (?:not found|does not exist)|no such model|model not found/i;
const NO_TOOLS = /does not support tools|tool(?:s| calling| choice)? (?:is |are )?not supported|auto-tool-choice/i;
const NO_FORMAT = /response_format|json_schema|guided|structured output/i;

function messageOf(text: string, status: number): string {
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return text.trim().slice(0, 500) || `HTTP ${status}`;
  }
  if (isObject(body)) {
    const err = body.error;
    if (isObject(err) && typeof err.message === "string") return err.message;
    for (const key of ["error", "detail", "message"]) if (typeof body[key] === "string") return body[key];
  }
  return JSON.stringify(body).slice(0, 500);
}

/** Seconds from a Retry-After header: a number of seconds or an HTTP date. */
export function retryAfterOf(value: string | null): number | null {
  if (value == null || value.trim() === "") return null;
  const seconds = Number(value);
  if (Number.isFinite(seconds)) return Math.max(0, seconds);
  const at = Date.parse(value);
  return Number.isNaN(at) ? null : Math.max(0, (at - Date.now()) / 1000);
}

/** The typed error for a failed HTTP answer. */
export function errorForReply(
  status: number,
  bodyText: string,
  retryAfter: string | null,
  server: Server | null,
  model: string | null | undefined,
): OragonError {
  const text = messageOf(bodyText, status);
  const where = server ? server.name : "the server";
  const options = { status, retryAfter: retryAfterOf(retryAfter) };
  if (status === 503) return new EngineBusyError(`${where} is busy: ${text}`, options);
  if (status === 429) return new RateLimitedError(`${where} is limiting requests: ${text}`, options);
  if (status === 401 || status === 403) {
    return new EngineUnauthorizedError(`${where} refused the request (${status}): ${text}. Check apiKey`, options);
  }
  if (CONTEXT.test(text)) {
    return new ContextOverflowError(`the request is longer than ${where} accepts for this model: ${text}`, options);
  }
  if (status === 404 || NO_MODEL.test(text)) {
    let hint = "";
    const getModel = server?.profile.hints["get_model"];
    if (server?.runtime === "ollama" && model) hint = `. Pull it first: \`ollama pull ${model}\``;
    else if (getModel && model) hint = `. Get it first: \`${getModel.replace("{model}", model)}\``;
    else if (server?.models.length) hint = ". Models it lists: " + server.models.slice(0, 8).join(", ");
    return new ModelNotFoundError(model ? `${where} has no model '${model}'${hint}` : text, options);
  }
  if (NO_TOOLS.test(text)) return new FeatureUnsupportedError(`${where} cannot use tools with this model: ${text}`, options);
  if ((status === 400 || status === 422) && NO_FORMAT.test(text)) {
    return new FeatureUnsupportedError(`${where} does not accept this response format: ${text}`, options);
  }
  if (status >= 500) return new ServerError(`${where} failed (${status}): ${text}`, { ...options, retryable: true });
  return new MalformedRequestError(`${where} rejected the request (${status}): ${text}`, options);
}

function shouldRetry(error: OragonError): boolean {
  // A rate limit is not waited out silently: a limit nobody notices they hit
  // is one they cannot plan for.
  return (error instanceof EngineBusyError || error instanceof ServerError) && error.retryable;
}

function backoffMs(error: OragonError, attempt: number): number {
  if (error.retryAfter != null) {
    // The server said how long: wait at least that, spread a little so many
    // clients do not all come back on the same tick.
    return Math.min(BACKOFF_CAP_S, error.retryAfter) * (1 + 0.25 * Math.random()) * 1000;
  }
  return Math.min(BACKOFF_CAP_S, 0.25 * 2 ** attempt) * (0.5 + Math.random()) * 1000;
}

class Slots {
  private free: number;
  private waiting: Array<() => void> = [];
  constructor(size: number) {
    this.free = size;
  }
  async acquire(): Promise<void> {
    if (this.free > 0) {
      this.free--;
      return;
    }
    await new Promise<void>((resolve) => this.waiting.push(resolve));
  }
  release(): void {
    const next = this.waiting.shift();
    if (next) next();
    else this.free++;
  }
}

export interface TransportOptions {
  baseUrl: string;
  apiKey?: string;
  timeoutMs?: number;
  maxConcurrency?: number;
  retries?: number;
  runtime?: string;
  fetch?: FetchLike;
  discover?: DiscoverOptions;
}

type Body = { json: unknown } | { form: FormData } | null;

/** A timer that aborts a request; `touch` restarts it (an idle timeout for streams). */
class Deadline {
  readonly controller = new AbortController();
  expired = false;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private readonly onAbort: () => void;
  constructor(
    private readonly ms: number,
    private readonly signal?: AbortSignal,
  ) {
    this.onAbort = () => this.controller.abort(signal!.reason);
    if (signal?.aborted) this.controller.abort(signal.reason);
    signal?.addEventListener("abort", this.onAbort, { once: true });
    this.touch();
  }
  touch(): void {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.expired = true;
      this.controller.abort();
    }, this.ms);
  }
  done(): void {
    clearTimeout(this.timer);
    this.signal?.removeEventListener("abort", this.onAbort);
  }
}

/** The HTTP side of a client. Safe to share between concurrent calls. */
export class Transport {
  readonly apiKey: string | undefined;
  readonly fetch: FetchLike;
  private readonly target: string;
  private readonly runtime: string | undefined;
  private readonly timeoutMs: number;
  private readonly retries: number;
  private readonly slots: Slots | null;
  private readonly discoverOptions: DiscoverOptions | undefined;
  private found: Promise<Server> | null = null;
  private known: Server | null = null;

  constructor(options: TransportOptions) {
    if (!options || typeof options.baseUrl !== "string" || !options.baseUrl) {
      throw new TypeError('baseUrl is required: the server\'s address, such as "http://localhost:11434/v1", or "auto"');
    }
    this.target = options.baseUrl;
    this.apiKey = options.apiKey;
    this.runtime = options.runtime;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.retries = Math.max(0, options.retries ?? RETRIES);
    this.slots = options.maxConcurrency && options.maxConcurrency > 0 ? new Slots(options.maxConcurrency) : null;
    this.fetch = options.fetch ?? defaultFetch();
    this.discoverOptions = options.discover;
  }

  /** The server, found on first use. A failed lookup is tried again next time. */
  server(): Promise<Server> {
    if (!this.found) {
      this.found = resolve(this.target, {
        apiKey: this.apiKey,
        runtime: this.runtime,
        fetch: this.fetch,
        discover: this.discoverOptions,
      }).then(
        (server) => (this.known = server),
        (error) => {
          this.found = null;
          throw error;
        },
      );
    }
    return this.found;
  }

  private url(server: Server, path: string): string {
    if (/^https?:/.test(path)) return path;
    if (path.startsWith("@")) return server.root + path.slice(1); // a native route
    return withoutTrailingSlashes(server.baseUrl) + path;
  }

  private init(body: Body, method: string, signal: AbortSignal): RequestInit {
    const headers: Record<string, string> = { ...authHeaders(this.apiKey) };
    let payload: BodyInit | undefined;
    if (body && "json" in body) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body.json);
    } else if (body && "form" in body) {
      payload = body.form;
    }
    return { method, headers, body: payload, signal };
  }

  private failure(error: unknown, deadline: Deadline, server: Server, signal?: AbortSignal): unknown {
    if (error instanceof OragonError) return error;
    if (signal?.aborted) return signal.reason ?? error;
    if (deadline.expired) {
      return new EngineTimeoutError(`${server.name} did not answer in time (${this.timeoutMs} ms)`, { cause: error });
    }
    const detail = (error as any)?.cause?.code ?? (error as any)?.message ?? String(error);
    return new ServerNotRunningError(
      `could not connect to ${server.baseUrl}: ${detail}. Is the server running?`,
      { cause: error },
    );
  }

  /** One request with retries; `read` runs while the slot and timer are held. */
  async request<T>(
    method: string,
    path: string,
    model: string | null | undefined,
    body: Body,
    read: (reply: Response) => Promise<T>,
    signal?: AbortSignal,
  ): Promise<T> {
    const server = await this.server();
    for (let attempt = 0; ; attempt++) {
      let error: OragonError;
      await this.slots?.acquire();
      const deadline = new Deadline(this.timeoutMs, signal);
      try {
        const reply = await this.fetch(this.url(server, path), this.init(body, method, deadline.controller.signal));
        if (reply.status < 400) return await read(reply);
        error = errorForReply(reply.status, await reply.text(), reply.headers.get("retry-after"), this.known, model);
      } catch (caught) {
        throw this.failure(caught, deadline, server, signal);
      } finally {
        deadline.done();
        this.slots?.release();
      }
      if (!shouldRetry(error) || attempt >= this.retries) throw error;
      await sleep(backoffMs(error, attempt + 1), signal);
    }
  }

  async postJson(path: string, payload: unknown, model?: string | null, signal?: AbortSignal): Promise<any> {
    return this.request("POST", path, model, { json: payload }, (reply) => this.json(reply), signal);
  }

  async getJson(path: string, signal?: AbortSignal): Promise<any> {
    return this.request("GET", path, null, null, (reply) => this.json(reply), signal);
  }

  /** A multipart POST; resolves to the reply's text and content type. */
  async postForm(
    path: string,
    form: FormData,
    model?: string | null,
    signal?: AbortSignal,
  ): Promise<{ text: string; contentType: string }> {
    return this.request(
      "POST",
      path,
      model,
      { form },
      async (reply) => ({ text: await reply.text(), contentType: reply.headers.get("content-type") ?? "" }),
      signal,
    );
  }

  private async json(reply: Response): Promise<any> {
    const text = await reply.text();
    try {
      return JSON.parse(text);
    } catch {
      throw new ServerError(`${this.known?.name ?? "the server"} answered with something that is not JSON`);
    }
  }

  /**
   * Server-sent events, parsed. A busy server is retried before the first
   * event only: after that, text has been handed over. `timeoutMs` is how
   * long the stream may go quiet, not how long it may run.
   */
  async *streamEvents(
    path: string,
    payload: unknown,
    model?: string | null,
    signal?: AbortSignal,
  ): AsyncGenerator<Record<string, any>, void, undefined> {
    const server = await this.server();
    for (let attempt = 0; ; attempt++) {
      let error: OragonError | null = null;
      let sent = false;
      await this.slots?.acquire();
      const deadline = new Deadline(this.timeoutMs, signal);
      let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
      let finished = false;
      try {
        const reply = await this.fetch(
          this.url(server, path),
          this.init({ json: payload }, "POST", deadline.controller.signal),
        );
        if (reply.status >= 400) {
          error = errorForReply(reply.status, await reply.text(), reply.headers.get("retry-after"), this.known, model);
        } else if (!reply.body) {
          throw new ServerError(`${server.name} sent an empty stream`);
        } else {
          reader = reply.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          for (;;) {
            const { value, done } = await reader.read();
            deadline.touch();
            buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = done ? "" : lines.pop()!;
            for (const raw of lines) {
              const line = raw.replace(/\r$/, "");
              if (!line.startsWith("data:")) continue;
              const data = line.slice(5).trim();
              if (data === "[DONE]") {
                finished = true;
                return;
              }
              let event: unknown;
              try {
                event = JSON.parse(data);
              } catch {
                continue;
              }
              if (!isObject(event)) continue;
              if (isObject(event.error) || typeof event.error === "string") {
                const message = isObject(event.error) ? event.error.message : event.error;
                throw new ServerError(`${server.name} failed while streaming: ${message}`);
              }
              sent = true;
              yield event;
              deadline.touch();
            }
            if (done) {
              finished = true;
              return;
            }
          }
        }
      } catch (caught) {
        const mapped = this.failure(caught, deadline, server, signal);
        if (sent || !(mapped instanceof OragonError) || !shouldRetry(mapped) || attempt >= this.retries) throw mapped;
        error = mapped;
      } finally {
        deadline.done();
        this.slots?.release();
        if (reader && !finished) reader.cancel().catch(() => undefined);
      }
      if (!shouldRetry(error) || attempt >= this.retries) throw error;
      await sleep(backoffMs(error, attempt + 1), signal);
    }
  }
}
