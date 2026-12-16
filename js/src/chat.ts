/**
 * Chat on any server that speaks the OpenAI API, with Oragon's contract: one
 * `reasoning` field, tool calls recovered from text, checked JSON, a
 * `Decision` for a label, and typed errors. What differs between servers is
 * how much each can guarantee, and `capabilities()` says so: on Oragon's
 * engine a schema is enforced while the model writes; elsewhere the output is
 * checked afterwards and asked for again once.
 */

import { runChoice, parseChoiceFormat, type Decision, type Round } from "./decide.js";
import {
  ContextOverflowError,
  ExtractionError,
  FeatureUnsupportedError,
  MalformedRequestError,
  ModelNotFoundError,
  OragonError,
  ServerError,
  TruncatedError,
} from "./errors.js";
import { ThinkFilter, ToolCallFilter } from "./filters.js";
import { JsonScan, checkJsonReply, parseJsonFormat } from "./json.js";
import { isObject } from "./profiles.js";
import { probe, type Capabilities } from "./probe.js";
import type { Transport } from "./transport.js";
import type { Server } from "./discover.js";
import type {
  ChatCompletion,
  Directive,
  JsonSchema,
  ResponseFormat,
  Settings,
  Tool,
  ToolChoice,
} from "./types.js";
import {
  estimateTokens,
  normalizeToolCalls,
  takeReasoning,
  toOpenAIMessages,
  toResponse,
  type InputMessage,
  type WireMessage,
} from "./wire.js";

/** When the caller names no budget: enough for an answer, small enough that a runaway model does not hold the server. */
const DEFAULT_RESERVE = 512;

export type WarningHandler = (warning: { code: string; message: string }) => void;

export interface GenerateOptions {
  messages: readonly InputMessage[];
  model?: string;
  /** A JSON Schema: the result is the checked JSON value. */
  responseSchema?: JsonSchema;
  /** `{type: "json_object"}`, `{type: "json_schema", schema}`, `{type: "choice", choices}`, or a format passed to the server as it is. */
  responseFormat?: ResponseFormat;
  tools?: readonly Tool[];
  toolChoice?: ToolChoice;
  stream?: boolean;
  settings?: Settings;
  /** Text added to the system turn. */
  context?: string;
  /** What to do with input longer than the server's known context: "error" (default) or "slide" (drop the oldest turns). */
  overflow?: "error" | "slide";
  signal?: AbortSignal;
}

type StreamOptions = GenerateOptions & { stream: true };
type ChoiceOptions = GenerateOptions & {
  responseFormat: { type: "choice"; choices: string[] | Record<string, string>; reason?: boolean };
  stream?: false;
};
type SchemaOptions = GenerateOptions & { responseSchema: JsonSchema; stream?: false };
type PlainOptions = GenerateOptions & { responseFormat?: undefined; responseSchema?: undefined; stream?: false };

/** What a stream yields: text pieces, then the final response (or, with a schema, the checked JSON value). */
export type ChatStream<T = ChatCompletion> = AsyncGenerator<string | T, void, undefined>;

type JsonMode = "json_schema" | "json_object" | "prompt";

interface Plan {
  server: Server;
  name: string;
  payload: Record<string, any>;
  tools: Tool[] | null;
  forced: string | null;
  estimate: number;
  caps: Capabilities;
  directive: Directive | null;
}

function toolChoiceName(choice: ToolChoice | undefined): string {
  if (!choice) return "auto";
  if (typeof choice === "string") return choice;
  return isObject(choice) && isObject(choice.function) && typeof choice.function.name === "string"
    ? choice.function.name
    : "auto";
}

/** `client.chat`. */
export class ChatClient {
  private readonly caps = new Map<string, Promise<Capabilities>>();
  /** The JSON mode that worked last, so a server that refused a schema is not asked again on every call. */
  private jsonMode: JsonMode | null = null;
  private readonly warned = new Set<string>();

  constructor(
    private readonly transport: Transport,
    private readonly defaultModel: string | undefined,
    private readonly onWarning: WarningHandler,
  ) {}

  /** What the server can do with `model` (the client's model by default). */
  async capabilities(model?: string, options: { deep?: boolean } = {}): Promise<Capabilities> {
    const name = await this.modelName(model);
    let pending = this.caps.get(name);
    if (!pending || options.deep) {
      const server = await this.transport.server();
      pending = probe(server, name, { apiKey: this.transport.apiKey, deep: options.deep, fetch: this.transport.fetch });
      this.caps.set(name, pending);
      pending.catch(() => this.caps.delete(name));
    }
    return pending;
  }

  private async modelName(model?: string): Promise<string> {
    const name = model || this.defaultModel;
    if (name) return name;
    const server = await this.transport.server();
    if (!server.models.length) {
      throw new ModelNotFoundError(
        `${server.name} at ${server.baseUrl} lists no model. Load or pull one, or pass model to the client`,
      );
    }
    return server.models[0]!;
  }

  private warnOnce(key: string, code: string, message: string): void {
    if (this.warned.has(key)) return;
    this.warned.add(key);
    this.onWarning({ code, message });
  }

  /**
   * Generate on the server.
   *
   * - plain: resolves to a `ChatCompletion`;
   * - `responseFormat: {type: "choice", choices}`: resolves to a `Decision`;
   * - `responseSchema` or a JSON `responseFormat`: resolves to the checked
   *   JSON value (or a `ChatCompletion`, when the model called a tool);
   * - `stream: true`: an async iterator of text pieces, then the final
   *   response (or, with a schema, the checked JSON value).
   */
  generate<T = ChatCompletion>(options: StreamOptions): ChatStream<T>;
  generate(options: ChoiceOptions): Promise<Decision>;
  generate<T = unknown>(options: SchemaOptions & { tools: readonly Tool[] }): Promise<T | ChatCompletion>;
  generate<T = unknown>(options: SchemaOptions): Promise<T>;
  generate(options: PlainOptions): Promise<ChatCompletion>;
  generate(options: GenerateOptions): Promise<unknown> | ChatStream<unknown>;
  generate(options: GenerateOptions): Promise<unknown> | ChatStream<unknown> {
    if (options.stream) return this.stream(options);
    return this.complete(options);
  }

  // ------------------------------------------------------------ dispatch

  private formatOf(options: GenerateOptions): ResponseFormat | undefined {
    if (options.responseSchema != null) {
      if (options.responseFormat != null) throw new MalformedRequestError("pass responseFormat or responseSchema, not both");
      if (!isObject(options.responseSchema)) throw new MalformedRequestError("responseSchema must be a JSON Schema object");
      return { type: "json_schema", schema: options.responseSchema };
    }
    return options.responseFormat ?? undefined;
  }

  private async complete(options: GenerateOptions): Promise<unknown> {
    checkOverflow(options.overflow);
    const format = this.formatOf(options);
    let passthrough: ResponseFormat | null = null;
    if (format != null) {
      const choice = parseChoiceFormat(format);
      if (choice) {
        if (options.tools?.length) {
          throw new MalformedRequestError(
            'the "choice" response format with tools is not supported; run the tool rounds first, then the decision call',
          );
        }
        return runChoice(this.roundFor(options), options.messages, choice, options.settings);
      }
      const schema = parseJsonFormat(format);
      if (schema !== null) return this.runJson(options, schema);
      passthrough = format; // a format the SDK does not read (a regex, a grammar): the server's business
    }
    return this.once(options, null, passthrough);
  }

  private roundFor(options: GenerateOptions): Round {
    return ({ messages, settings, directive }) =>
      this.once({ ...options, messages, settings, tools: undefined, toolChoice: undefined }, directive, null);
  }

  /** Checked JSON: one round, and one corrective round quoting the errors. */
  private async runJson(options: GenerateOptions, schema: JsonSchema): Promise<unknown> {
    const directive: Directive = { kind: "json" };
    if (Object.keys(schema).length) directive.schema = schema;
    const settings = options.settings ?? { temperature: 0 };
    let attempt = [...options.messages];
    let text = "";
    let errors: string[] = [];
    for (let round = 0; round < 2; round++) {
      const response = await this.once({ ...options, messages: attempt, settings }, directive, null);
      const message = response.choices[0]?.message;
      // A tool call is an answer, not a failure: the caller runs the tool and asks again.
      if (message?.tool_calls?.length) return response;
      text = (message?.content ?? "").trim();
      const checked = checkJsonReply(schema, text);
      if (!checked.errors.length) return checked.data;
      errors = checked.errors;
      if (round === 0) {
        attempt = [
          ...attempt,
          { role: "assistant", content: text },
          { role: "user", directive: { kind: "json_retry", errors: [...errors] } },
        ];
      }
    }
    throw new ExtractionError(errors, text);
  }

  // ------------------------------------------------------- request building

  private async plan(options: GenerateOptions, directive: Directive | null, passthrough: ResponseFormat | null): Promise<Plan> {
    const server = await this.transport.server();
    const name = await this.modelName(options.model);
    const choice = toolChoiceName(options.toolChoice);
    let tools = options.tools?.length ? [...options.tools] : null;
    if (choice === "none") tools = null;
    const caps = await this.capabilities(name);
    if (tools && caps.tools === false) {
      throw new FeatureUnsupportedError(
        `${server.name} reports that ${name} cannot call tools; use a model that can, or leave tools out`,
      );
    }
    const wire = toOpenAIMessages(options.messages, { context: options.context, directive });
    const payload = this.payload(server, name, wire, options.settings, directive, caps);
    if (passthrough) payload.response_format = passthrough;
    let forced: string | null = null;
    if (tools) {
      payload.tools = tools;
      if (choice !== "auto" && choice !== "none") {
        if (caps.toolChoice === false) {
          forced = choice; // the server ignores a forced choice: ask in words and check the reply
        } else {
          payload.tool_choice = choice === "required" ? choice : { type: "function", function: { name: choice } };
        }
      }
    }
    const estimate = this.guardLength(server, payload, caps, options.overflow ?? "error", tools);
    return { server, name, payload, tools, forced, estimate, caps, directive };
  }

  private payload(
    server: Server,
    model: string,
    wire: WireMessage[],
    settings: Settings | undefined,
    directive: Directive | null,
    caps: Capabilities,
  ): Record<string, any> {
    const prof = server.profile;
    const s = settings ?? {};
    const payload: Record<string, any> = { model, messages: wire };
    if (s.temperature != null) payload.temperature = s.temperature;
    if (s.topP != null) payload.top_p = s.topP;
    if (s.seed != null) payload.seed = s.seed;
    if (s.stop?.length) payload.stop = [...s.stop];
    if (s.topK != null && server.local) payload.top_k = s.topK;
    if (s.maxTokens != null) {
      payload[prof.supports("max_completion_tokens") ? "max_completion_tokens" : "max_tokens"] = s.maxTokens;
    }
    // Reasoning stays off for structured rounds: two mechanisms on one short
    // budget leave no room for the answer. Free chat follows `thinking`.
    if ((directive !== null || s.thinking === false) && prof.disableThinking) Object.assign(payload, prof.disableThinking);
    if (directive?.kind === "json") {
      const schema = isObject(directive.schema) ? directive.schema : null;
      const mode =
        this.jsonMode ??
        (schema && caps.jsonSchema !== false ? "json_schema" : caps.jsonObject !== false ? "json_object" : "prompt");
      if (mode === "json_schema" && schema) {
        payload.response_format = { type: "json_schema", json_schema: { name: "response", schema } };
      } else if ((mode === "json_schema" || mode === "json_object") && caps.jsonObject !== false) {
        payload.response_format = { type: "json_object" };
      }
    }
    return payload;
  }

  /** Never let a server cut the input silently. */
  private guardLength(
    server: Server,
    payload: Record<string, any>,
    caps: Capabilities,
    overflow: string,
    tools: Tool[] | null,
  ): number {
    let estimate = estimateTokens(payload.messages, tools);
    const size = caps.contextLength;
    if (!size) return estimate;
    const reserve: number = payload.max_tokens ?? payload.max_completion_tokens ?? DEFAULT_RESERVE;
    if (estimate + reserve <= size) return estimate;
    if (caps.contextSource !== "server") {
      this.warnOnce(
        `assumed:${caps.model}`,
        "input_may_be_cut",
        `about ${estimate} tokens are being sent and ${server.name} may read only ${size} (its default when it ` +
          "does not say). If answers ignore the start of the input, raise the server's context size",
      );
      return estimate;
    }
    if (overflow === "slide") {
      const messages: WireMessage[] = payload.messages;
      while (estimate + reserve > size) {
        const index = messages.findIndex((m, i) => i < messages.length - 1 && m.role !== "system");
        if (index === -1) break;
        messages.splice(index, 1);
        estimate = estimateTokens(messages, tools);
      }
      if (estimate + reserve <= size) return estimate;
    }
    throw new ContextOverflowError(
      `about ${estimate} tokens of input plus ${reserve} for the answer do not fit the ${size}-token context ` +
        `${server.name} serves ${caps.model} with. Shorten the input, pass overflow: "slide" to drop the oldest ` +
        "turns, or raise the server's context size",
    );
  }

  // ---------------------------------------------------- sending and reading

  private async send(
    payload: Record<string, any>,
    model: string,
    directive: Directive | null,
    signal?: AbortSignal,
  ): Promise<any> {
    try {
      return await this.transport.postJson("/chat/completions", payload, model, signal);
    } catch (error) {
      // A server that refused the JSON mode: step down once, remember the
      // step, and rely on the check afterwards.
      const format = payload.response_format;
      if (!(error instanceof FeatureUnsupportedError) || directive?.kind !== "json" || !isObject(format)) throw error;
      const lower = { ...payload };
      if (format.type === "json_schema") {
        lower.response_format = { type: "json_object" };
        this.jsonMode = "json_object";
      } else {
        delete lower.response_format;
        this.jsonMode = "prompt";
      }
      return this.send(lower, model, directive, signal);
    }
  }

  private read(server: Server, body: any, model: string, tools: Tool[] | null, started: number): [ChatCompletion, string] {
    if (!isObject(body) || !Array.isArray(body.choices) || !body.choices.length) {
      throw new ServerError(`${server.name} answered without a choice`);
    }
    const first = isObject(body.choices[0]) ? body.choices[0] : {};
    const message = isObject(first.message) ? first.message : {};
    const [reasoning, answer] = takeReasoning(message, server.profile.reasoningFields);
    const { content, calls } = normalizeToolCalls(answer, message.tool_calls, tools);
    const response = toResponse(body, {
      model,
      content,
      reasoning,
      toolCalls: calls,
      finishReason: typeof first.finish_reason === "string" ? first.finish_reason : null,
      elapsedMs: now() - started,
    });
    return [response, answer];
  }

  private async retryRound(
    plan: Plan,
    previous: string,
    followUp: Directive,
    started: number,
    signal?: AbortSignal,
  ): Promise<ChatCompletion | null> {
    const again = {
      ...plan.payload,
      messages: toOpenAIMessages([
        ...plan.payload.messages,
        { role: "assistant", content: previous || "" },
        { role: "user", directive: followUp },
      ]),
    };
    try {
      const body = await this.send(again, plan.name, plan.directive, signal);
      return this.read(plan.server, body, plan.name, plan.tools, started)[0];
    } catch (error) {
      if (error instanceof OragonError) return null; // a corrective round that fails leaves the first answer
      throw error;
    }
  }

  private async once(options: GenerateOptions, directive: Directive | null, passthrough: ResponseFormat | null): Promise<ChatCompletion> {
    const plan = await this.plan(options, directive, passthrough);
    const started = now();
    const body = await this.send(plan.payload, plan.name, directive, options.signal);
    let [response, raw] = this.read(plan.server, body, plan.name, plan.tools, started);
    const calls = () => response.choices[0]?.message.tool_calls?.length ?? 0;
    if (plan.tools && !calls() && raw.includes("<tool_call>")) {
      // A call written past parsing: one round names the fault.
      response = (await this.retryRound(plan, raw, { kind: "tool_retry" }, started, options.signal)) ?? response;
    }
    if (plan.forced !== null && !calls()) {
      const followUp: Directive = { kind: "tool_required", ...(plan.forced !== "required" ? { name: plan.forced } : {}) };
      response = (await this.retryRound(plan, raw, followUp, started, options.signal)) ?? response;
    }
    this.after(plan, response);
    return response;
  }

  private after(plan: Plan, response: ChatCompletion): void {
    const choice = response.choices[0];
    if (!choice) return;
    const { message } = choice;
    if (message.reasoning && !message.content && !message.tool_calls && choice.finish_reason === "length") {
      this.onWarning({
        code: "reasoning_used_budget",
        message:
          "the model used the whole token budget reasoning and never reached an answer; raise maxTokens, or set thinking: false",
      });
    }
    if (plan.directive?.kind === "json" && choice.finish_reason === "length") {
      throw new TruncatedError("the JSON answer reached maxTokens before it was complete; raise maxTokens");
    }
    const read = response.usage.prompt_tokens;
    if (read && plan.estimate > 1000 && read < plan.estimate * 0.7) {
      // The estimate runs low on purpose; a server that read well under it
      // dropped part of the input.
      this.warnOnce(
        `cut:${plan.caps.model}`,
        "input_truncated",
        `${plan.server.name} read ${read} tokens of the roughly ${plan.estimate} sent: it probably cut the start ` +
          "of the input. Raise its context size for this model",
      );
    }
  }

  // ------------------------------------------------------------- streaming

  private async *stream(options: GenerateOptions): ChatStream<unknown> {
    checkOverflow(options.overflow);
    const format = this.formatOf(options);
    let schema: JsonSchema | null = null;
    let directive: Directive | null = null;
    let passthrough: ResponseFormat | null = null;
    if (format != null) {
      if (parseChoiceFormat(format)) {
        throw new MalformedRequestError(
          'stream: true with the "choice" response format is not supported; the verdict is parsed from the whole reply',
        );
      }
      schema = parseJsonFormat(format);
      if (schema !== null) directive = { kind: "json", ...(Object.keys(schema).length ? { schema } : {}) };
      else passthrough = format;
    }
    const plan = await this.plan(options, directive, passthrough);
    const payload: Record<string, any> = { ...plan.payload, stream: true };
    if (plan.server.profile.supports("stream_usage")) payload.stream_options = { include_usage: true };
    const started = now();
    const think = new ThinkFilter();
    const toolText = plan.tools ? new ToolCallFilter() : null;
    const scan = schema !== null ? new JsonScan() : null;
    const reasoningParts: string[] = [];
    const callsByIndex = new Map<number, { id?: string; function: { name: string; arguments: string } }>();
    let last: Record<string, any> = {};
    let usage: Record<string, any> = {};
    let finish: string | null = null;
    let firstToken: number | null = null;
    const fields = plan.server.profile.reasoningFields;

    const visible = (text: string): string => {
      let out = think.push(text);
      if (toolText) out = toolText.push(out);
      if (scan) out = scan.feed(out);
      return out;
    };

    for await (const event of this.transport.streamEvents("/chat/completions", payload, plan.name, options.signal)) {
      last = event;
      if (isObject(event.usage)) usage = event.usage;
      const choices = event.choices;
      if (!Array.isArray(choices) || !choices.length || !isObject(choices[0])) continue;
      const delta = isObject(choices[0].delta) ? choices[0].delta : {};
      if (choices[0].finish_reason) finish = choices[0].finish_reason;
      for (const field of fields) {
        const piece = delta[field];
        if (typeof piece === "string" && piece) {
          reasoningParts.push(piece);
          break;
        }
      }
      for (const raw of Array.isArray(delta.tool_calls) ? delta.tool_calls : []) {
        if (!isObject(raw)) continue;
        const index = Number.isInteger(raw.index) ? raw.index : callsByIndex.size;
        let slot = callsByIndex.get(index);
        if (!slot) callsByIndex.set(index, (slot = { function: { name: "", arguments: "" } }));
        if (typeof raw.id === "string" && raw.id) slot.id = raw.id;
        const fn = isObject(raw.function) ? raw.function : {};
        if (typeof fn.name === "string" && fn.name) slot.function.name = fn.name;
        if (typeof fn.arguments === "string") slot.function.arguments += fn.arguments;
        else if (isObject(fn.arguments)) slot.function.arguments = JSON.stringify(fn.arguments);
      }
      const text = delta.content;
      if (typeof text === "string" && text) {
        firstToken ??= now();
        const out = visible(text);
        if (out) yield out;
      }
    }
    let tail = think.flush();
    if (toolText) tail = toolText.push(tail) + toolText.flush();
    if (scan && tail) tail = scan.feed(tail);
    if (tail) yield tail;
    const reasoning = reasoningParts.join("") || think.withheld || null;
    const [, answer] = takeReasoning({ content: think.full }, []);
    const ordered = [...callsByIndex.entries()].sort((a, b) => a[0] - b[0]).map(([, c]) => c);
    const { content, calls } = normalizeToolCalls(answer, ordered, plan.tools);
    const response = toResponse(
      { ...last, usage },
      {
        model: plan.name,
        content,
        reasoning,
        toolCalls: calls,
        finishReason: finish,
        elapsedMs: now() - started,
        ttftMs: firstToken !== null ? firstToken - started : null,
      },
    );
    if (schema !== null && !calls.length) {
      if (finish === "length") {
        throw new TruncatedError("the JSON answer reached maxTokens before it was complete; raise maxTokens");
      }
      const checked = checkJsonReply(schema, (content ?? "").trim());
      if (checked.errors.length) throw new ExtractionError(checked.errors, content ?? "");
      yield checked.data;
      return;
    }
    yield response;
  }
}

function checkOverflow(overflow: unknown): void {
  if (overflow !== undefined && overflow !== "error" && overflow !== "slide") {
    throw new MalformedRequestError(`overflow "${String(overflow)}" is not a policy; use "error" or "slide"`);
  }
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}
