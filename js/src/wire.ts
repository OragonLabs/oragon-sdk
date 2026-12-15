// Requests and replies in one shape, whatever server answered: reasoning in
// `reasoning`, `reasoning_content`, `thinking` or inline `<think>` tags; tool
// calls in `tool_calls`, or written into the text as tags or JSON; an empty
// `tool_calls: []` that strict clients reject.

import { systemText, messageText } from "./instructions.js";
import { randomId } from "./env.js";
import { isObject } from "./profiles.js";
import type { ChatCompletion, Directive, Message, ResponseMessage, Tool, ToolCall } from "./types.js";

/** A message the SDK accepts: an OpenAI message, or a follow-up turn carrying a directive. */
export type InputMessage = Message | (Partial<Message> & { role: string; directive?: Directive });

export type WireMessage = Record<string, any>;

// ---------------------------------------------------------------- requests

function toolCallsOut(calls: unknown): ToolCall[] | null {
  if (!Array.isArray(calls)) return null;
  const out = calls.filter((c) => isObject(c) && isObject(c.function)) as ToolCall[];
  return out.length ? out : null;
}

/**
 * Messages as the OpenAI API takes them. A turn carrying a directive becomes
 * plain words; `context` and a request-level directive join the system turn.
 */
export function toOpenAIMessages(
  messages: readonly InputMessage[],
  options: { context?: string | null; directive?: Directive | null } = {},
): WireMessage[] {
  const wire: WireMessage[] = [];
  for (const message of messages) {
    if (!isObject(message)) throw new TypeError("each message must be an object with a role");
    let content = message.content;
    const inner = (message as { directive?: unknown }).directive;
    if (inner != null && !content) content = messageText(inner);
    const entry: WireMessage = { role: message.role, content: content ?? null };
    const calls = toolCallsOut(message.tool_calls);
    if (calls) {
      entry.tool_calls = calls;
      if (!content) entry.content = null;
    }
    if (message.tool_call_id) entry.tool_call_id = message.tool_call_id;
    if (message.name && message.role === "tool") entry.name = message.name;
    wire.push(entry);
  }
  const extra: string[] = [];
  if (options.context) extra.push(String(options.context));
  const rendered = systemText(options.directive);
  if (rendered) extra.push(rendered);
  if (extra.length) {
    const joined = extra.join("\n\n");
    if (wire[0]?.role === "system") {
      wire[0] = { ...wire[0], content: `${wire[0].content ?? ""}\n\n${joined}`.trim() };
    } else {
      wire.unshift({ role: "system", content: joined });
    }
  }
  return wire;
}

/** A rough token count, low on purpose, so a "too long" verdict from it is real. */
export function estimateTokens(messages: readonly WireMessage[], tools?: readonly unknown[] | null): number {
  let chars = 0;
  for (const message of messages) {
    const content = message.content;
    if (typeof content === "string") chars += content.length;
    else if (Array.isArray(content)) {
      for (const part of content) if (isObject(part) && typeof part.text === "string") chars += part.text.length;
    }
    for (const call of Array.isArray(message.tool_calls) ? message.tool_calls : []) chars += JSON.stringify(call).length;
  }
  if (tools?.length) chars += JSON.stringify(tools).length;
  return Math.floor(chars / 4) + 4 * messages.length;
}

// ------------------------------------------------------------------ replies

const THINK = /<think>([\s\S]*?)<\/think>/g;
const THINK_OPEN = /<think>([\s\S]*)$/;

/** (reasoning, answer) from text with inline `<think>` blocks. */
export function splitReasoning(text: string): [string | null, string] {
  const blocks: string[] = [];
  let answer = text.replace(THINK, (_, inner: string) => {
    blocks.push(inner);
    return "";
  });
  // An unclosed block: generation stopped mid-reasoning, so what follows the
  // tag is reasoning that never became an answer.
  const open = THINK_OPEN.exec(answer);
  if (open) {
    blocks.push(open[1]!);
    answer = answer.slice(0, open.index);
  }
  const reasoning = blocks.map((b) => b.trim()).filter(Boolean).join("\n");
  return [reasoning || null, answer.trim()];
}

/** (reasoning, answer) from a reply message, wherever the server put it. */
export function takeReasoning(message: Record<string, any>, fields: readonly string[]): [string | null, string] {
  const parts: string[] = [];
  for (const field of fields) {
    const value = message[field];
    if (typeof value === "string" && value.trim()) {
      parts.push(value.trim());
      break;
    }
  }
  const [inline, answer] = splitReasoning(typeof message.content === "string" ? message.content : "");
  if (inline) parts.push(inline);
  return [parts.join("\n") || null, answer];
}

function argumentsText(args: unknown): string {
  if (isObject(args) || Array.isArray(args)) return JSON.stringify(args);
  if (typeof args === "string") {
    const text = args.trim() || "{}";
    try {
      return JSON.stringify(JSON.parse(text));
    } catch {
      // A trailing comma is the commonest slip; anything worse is passed on
      // as written, so the caller sees what the model actually sent.
      try {
        return JSON.stringify(JSON.parse(text.replace(/,\s*([}\]])/g, "$1")));
      } catch {
        return text;
      }
    }
  }
  return "{}";
}

function call(name: string, args: unknown, id?: unknown): ToolCall {
  return {
    id: typeof id === "string" && id ? id : `call_${randomId()}`,
    type: "function",
    function: { name, arguments: argumentsText(args) },
  };
}

function declared(tools: readonly Tool[] | null | undefined): Set<string> {
  const names = new Set<string>();
  for (const tool of tools ?? []) {
    const fn = isObject(tool) ? tool.function : null;
    if (isObject(fn) && typeof fn.name === "string") names.add(fn.name);
  }
  return names;
}

const TOOL_CALL = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g;
const FENCE = /^```(?:json)?\s*([\s\S]*?)\s*```$/;
const MARKER = /^\s*\[TOOL_CALLS\]\s*/;

/** Calls written as `<tool_call>` tags: (rest of the text, calls). Unreadable blocks stay in the text. */
function taggedCalls(text: string, names: Set<string>): [string, ToolCall[]] {
  const calls: ToolCall[] = [];
  const rest = text.replace(TOOL_CALL, (whole, inner: string) => {
    try {
      const obj = JSON.parse(inner);
      if (!isObject(obj) || typeof obj.name !== "string") return whole;
      if (names.has(obj.name)) calls.push(call(obj.name, obj.arguments ?? {}));
      return "";
    } catch {
      return whole;
    }
  });
  return [rest.trim(), calls];
}

/** Calls a model wrote as JSON text (bare, fenced, or after a [TOOL_CALLS] marker). */
function callsInText(text: string, names: Set<string>): ToolCall[] {
  let body = text.trim().replace(MARKER, "");
  const fenced = FENCE.exec(body);
  if (fenced) body = fenced[1]!;
  if (!body || !"[{".includes(body[0]!)) return [];
  let data: unknown;
  try {
    data = JSON.parse(body);
  } catch {
    return [];
  }
  const items = Array.isArray(data) ? data : [data];
  const calls: ToolCall[] = [];
  for (const item of items) {
    if (!isObject(item)) return [];
    const fn = isObject(item.function) ? item.function : item;
    if (typeof fn.name !== "string" || !names.has(fn.name)) return [];
    calls.push(call(fn.name, fn.arguments ?? fn.parameters ?? {}));
  }
  return calls;
}

/**
 * The calls a reply makes, in one shape: ids filled in, arguments as compact
 * JSON, exact repeats dropped. With none in `tool_calls`, calls the model
 * wrote into its text for a declared tool are recovered.
 */
export function normalizeToolCalls(
  content: string | null,
  rawCalls: unknown,
  tools: readonly Tool[] | null | undefined,
): { content: string | null; calls: ToolCall[]; recovered: boolean } {
  let calls: ToolCall[] = [];
  for (const raw of Array.isArray(rawCalls) ? rawCalls : []) {
    if (!isObject(raw)) continue;
    const fn = raw.function;
    if (isObject(fn) && typeof fn.name === "string" && fn.name) calls.push(call(fn.name, fn.arguments, raw.id));
  }
  let recovered = false;
  const names = declared(tools);
  if (!calls.length && content && names.size) {
    if (content.includes("<tool_call>")) {
      const [rest, tagged] = taggedCalls(content, names);
      if (tagged.length) [calls, content, recovered] = [tagged, rest, true];
    }
    if (!calls.length) {
      const found = callsInText(content, names);
      if (found.length) [calls, content, recovered] = [found, null, true];
    }
  }
  const seen = new Set<string>();
  const unique = calls.filter((c) => {
    const key = `${c.function.name}\u0000${c.function.arguments}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return { content: unique.length ? content || null : content, calls: unique, recovered };
}

/** The SDK's response object. */
export function toResponse(
  body: Record<string, any>,
  fields: {
    model: string | null;
    content: string | null;
    reasoning: string | null;
    toolCalls: ToolCall[];
    finishReason: string | null;
    elapsedMs?: number | null;
    ttftMs?: number | null;
  },
): ChatCompletion {
  const usage = isObject(body.usage) ? body.usage : {};
  const int = (v: unknown) => (Number.isInteger(v) ? (v as number) : 0);
  const prompt = int(usage.prompt_tokens);
  const completion = int(usage.completion_tokens);
  const details = isObject(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};
  const message: ResponseMessage = { role: "assistant", content: fields.content };
  if (fields.toolCalls.length) message.tool_calls = [...fields.toolCalls];
  if (fields.reasoning) message.reasoning = fields.reasoning;
  const elapsed = fields.elapsedMs ?? null;
  const ttft = fields.ttftMs ?? null;
  const generation = elapsed !== null && ttft !== null ? elapsed - ttft : elapsed;
  return {
    id: typeof body.id === "string" ? body.id : `remote-${randomId(32)}`,
    object: "chat.completion",
    created: Number.isInteger(body.created) ? body.created : Math.floor(Date.now() / 1000),
    model: typeof body.model === "string" ? body.model : fields.model || "remote",
    choices: [
      {
        index: 0,
        message,
        finish_reason: fields.toolCalls.length ? "tool_calls" : fields.finishReason,
      },
    ],
    usage: {
      prompt_tokens: prompt,
      completion_tokens: completion,
      total_tokens: prompt + completion,
      cached_tokens: int(details.cached_tokens),
      prefill_ms: ttft,
      generation_ms: generation,
      tokens_per_second: completion && generation ? completion / (generation / 1000) : null,
    },
  };
}
