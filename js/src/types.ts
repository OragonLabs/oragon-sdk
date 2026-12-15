/** Shapes the SDK takes and returns. Responses keep the OpenAI field names. */

export type Role = "system" | "user" | "assistant" | "tool";

export interface ToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

export interface ContentPart {
  type: string;
  text?: string;
  [key: string]: unknown;
}

export interface Message {
  role: Role | string;
  content?: string | ContentPart[] | null;
  tool_calls?: ToolCall[] | null;
  tool_call_id?: string;
  name?: string;
}

export interface Tool {
  type: "function";
  function: { name: string; description?: string; parameters?: Record<string, unknown> };
}

/** "auto", "none", "required", or the name of one tool the model must call. */
export type ToolChoice = "auto" | "none" | "required" | (string & {}) | { type: "function"; function: { name: string } };

export interface Settings {
  temperature?: number;
  topP?: number;
  /** Sent to servers on this machine only; cloud APIs reject it. */
  topK?: number;
  seed?: number;
  stop?: string[];
  maxTokens?: number;
  /**
   * false asks a model that reasons to answer directly, where the server has
   * a switch for it. On a "choice" format, true adds a second round in which
   * the model checks its answer.
   */
  thinking?: boolean;
}

/** A JSON Schema. The SDK checks `type`, `properties`, `required`, `items` and `enum`. */
export interface JsonSchema {
  type?: string | string[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  items?: JsonSchema;
  enum?: unknown[];
  [key: string]: unknown;
}

export type ResponseFormat =
  | { type: "json_object" }
  | { type: "json_schema"; schema?: JsonSchema; json_schema?: { name?: string; schema?: JsonSchema } }
  | { type: "choice"; choices: string[] | Record<string, string>; reason?: boolean }
  | { type: string; [key: string]: unknown };

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cached_tokens: number;
  /** Time to the first token, for a stream. */
  prefill_ms: number | null;
  generation_ms: number | null;
  tokens_per_second: number | null;
}

export interface ResponseMessage {
  role: "assistant";
  content: string | null;
  tool_calls?: ToolCall[];
  /** The model's reasoning, wherever the server put it. */
  reasoning?: string;
}

export interface ChatCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{ index: number; message: ResponseMessage; finish_reason: string | null }>;
  usage: Usage;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
}

export interface Transcript {
  text: string;
  segments: Segment[];
  /** Seconds of audio. */
  duration: number;
  speechSeconds: number;
}

/** A directive: what a structured round asks for, rendered into plain words. */
export type Directive = Record<string, unknown> & { kind: string };
