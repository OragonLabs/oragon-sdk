/**
 * Runtime profiles: what each model server is known to do, as data.
 *
 * The same JSON files the Python SDK ships. A feature is `true` (supported),
 * `false` (not supported: the SDK works around it) or `null` (unknown: the
 * SDK finds out at run time). `registerProfile` adds or replaces one, for
 * trying a change before sending it upstream.
 */

import { BUILTIN_PROFILES } from "./profiles.generated.js";

/** Every feature a profile may describe. */
export const FEATURES = [
  "json_schema",
  "json_object",
  "tool_choice",
  "max_completion_tokens",
  "stream_usage",
  "responses",
  "transcription",
  "embeddings",
  "rerank",
  "tokenize",
] as const;

export type Feature = (typeof FEATURES)[number];

/** A fingerprint rule: one GET whose answer marks the runtime. */
export interface FingerprintRule {
  path?: string;
  has_key?: string;
  owned_by?: string;
  status_only?: boolean;
}

/** A profile as written in its JSON file. */
export interface RawProfile {
  id: string;
  name?: string;
  ports?: number[];
  hosts?: string[];
  openai_path?: string;
  fingerprint?: FingerprintRule[];
  features?: Partial<Record<string, boolean | null>>;
  reasoning_fields?: string[];
  context_source?: string;
  disable_thinking?: Record<string, unknown>;
  notes?: string;
  port_only?: boolean;
  hints?: Record<string, string>;
  /** Which request shape the server speaks, when it is not plain OpenAI. */
  api_style?: string;
  /** The audio format the server's text-to-speech answers in. */
  speech_format?: string;
  /** An environment variable that names this server's address. */
  address_env?: string;
  /** Feature changes by server version. */
  versions?: ProfileVersion[];
}

/** One version range of a server and what changes in it. */
export interface ProfileVersion {
  from?: string | null;
  until?: string | null;
  features?: Partial<Record<string, boolean | null>>;
  notes?: string;
}

const DEFAULT_REASONING_FIELDS = ["reasoning", "reasoning_content", "thinking"];

/** One runtime's known behaviour. */
export class Profile {
  readonly id: string;
  readonly name: string;
  readonly ports: readonly number[];
  readonly hosts: readonly string[];
  readonly openaiPath: string;
  readonly fingerprint: readonly FingerprintRule[];
  readonly features: Readonly<Partial<Record<Feature, boolean | null>>>;
  readonly reasoningFields: readonly string[];
  readonly contextSource: string;
  readonly disableThinking: Readonly<Record<string, unknown>> | null;
  readonly notes: string;
  /** The fingerprint is loose, so it only counts on the runtime's own ports. */
  readonly portOnly: boolean;
  /** Fix-it lines by situation: "get_model" (`{model}` is filled in), "bind_local". */
  readonly hints: Readonly<Record<string, string>>;

  constructor(raw: RawProfile) {
    const strings = (value: unknown, fallback: string[] = []): string[] =>
      Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : fallback;
    const features: Partial<Record<Feature, boolean | null>> = {};
    const rawFeatures = isObject(raw.features) ? raw.features : {};
    for (const key of FEATURES) {
      const value = rawFeatures[key];
      if (value === null || typeof value === "boolean") features[key] = value;
    }
    this.id = raw.id;
    this.name = typeof raw.name === "string" ? raw.name : raw.id;
    this.ports = Array.isArray(raw.ports) ? raw.ports.filter((p) => Number.isInteger(p)) : [];
    this.hosts = strings(raw.hosts);
    this.openaiPath = typeof raw.openai_path === "string" ? raw.openai_path : "/v1";
    this.fingerprint = Array.isArray(raw.fingerprint) ? raw.fingerprint.filter(isObject) : [];
    this.features = features;
    this.reasoningFields = strings(raw.reasoning_fields, DEFAULT_REASONING_FIELDS);
    this.contextSource = typeof raw.context_source === "string" ? raw.context_source : "none";
    this.disableThinking = isObject(raw.disable_thinking) ? raw.disable_thinking : null;
    this.notes = typeof raw.notes === "string" ? raw.notes : "";
    this.portOnly = raw.port_only === true;
    const hints: Record<string, string> = {};
    for (const [k, v] of Object.entries(isObject(raw.hints) ? raw.hints : {})) {
      if (typeof v === "string") hints[k] = v;
    }
    this.hints = hints;
  }

  /** true, false, or null when nobody knows yet. */
  supports(feature: Feature): boolean | null {
    const value = this.features[feature];
    return typeof value === "boolean" ? value : null;
  }
}

export function isObject(value: unknown): value is Record<string, any> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const known = new Map<string, Profile>();
for (const raw of BUILTIN_PROFILES) known.set(raw.id, new Profile(raw));

/** Every known runtime profile, by id. */
export function profiles(): Map<string, Profile> {
  return new Map(known);
}

/** The profile for `runtimeId`, or the generic one. */
export function profile(runtimeId?: string | null): Profile {
  return (
    known.get(runtimeId || "generic") ??
    known.get("generic") ??
    new Profile({ id: "generic", name: "OpenAI-compatible server" })
  );
}

/** Add a profile, or replace the one with the same id. */
export function registerProfile(raw: RawProfile): Profile {
  if (!isObject(raw) || typeof raw.id !== "string" || !raw.id) {
    throw new TypeError("a runtime profile needs an id");
  }
  const made = new Profile(raw);
  known.set(made.id, made);
  return made;
}
