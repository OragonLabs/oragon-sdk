// Checked JSON: find the document in a reply, check it against a schema, say
// exactly what is wrong. Not a full JSON Schema validator on purpose: it
// catches what models get wrong (a missing key, a number quoted into a
// string, a label outside the list, an object where an array should be).

import { isObject } from "./profiles.js";
import type { JsonSchema } from "./types.js";

/**
 * The JSON document inside a reply, found one piece at a time: from the first
 * `{` or `[` to the bracket that closes it, brackets inside strings not
 * counted. The same scanner serves a finished reply and a stream, so both
 * yield the same document.
 */
export class JsonScan {
  private opened = false;
  private closed = false;
  private depth = 0;
  private inString = false;
  private escaped = false;
  private seenParts: string[] = [];

  /** The part of `piece` that is inside the document (often all of it). */
  feed(piece: string): string {
    if (this.closed) return "";
    let start = this.opened ? 0 : piece.length;
    for (let i = 0; i < piece.length; i++) {
      const ch = piece[i]!;
      if (!this.opened) {
        if (ch !== "{" && ch !== "[") continue;
        this.opened = true;
        this.depth = 1;
        start = i;
        continue;
      }
      if (this.inString) {
        if (this.escaped) this.escaped = false;
        else if (ch === "\\") this.escaped = true;
        else if (ch === '"') this.inString = false;
        continue;
      }
      if (ch === '"') this.inString = true;
      else if (ch === "{" || ch === "[") this.depth++;
      else if (ch === "}" || ch === "]") {
        this.depth--;
        if (this.depth === 0) {
          this.closed = true;
          const out = piece.slice(start, i + 1);
          this.seenParts.push(out);
          return out;
        }
      }
    }
    const out = piece.slice(start);
    this.seenParts.push(out);
    return out;
  }

  get seen(): string {
    return this.seenParts.join("");
  }
}

const NOTHING = Symbol("nothing");

function extract(text: string): unknown {
  const span = new JsonScan().feed(text);
  if (!span) return NOTHING;
  try {
    return JSON.parse(span);
  } catch {
    return NOTHING;
  }
}

function isType(value: unknown, type: string): boolean | null {
  switch (type) {
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "object":
      return isObject(value);
    case "array":
      return Array.isArray(value);
    case "null":
      return value === null;
    default:
      return null; // a type this checker does not know is not held against the reply
  }
}

function same(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  return JSON.stringify(a) === JSON.stringify(b);
}

/** What is wrong with `data` under `schema`; empty when nothing is. */
export function checkSchema(schema: JsonSchema, data: unknown, path = ""): string[] {
  if (!isObject(schema)) return [];
  const where = path || "top level";
  const types = typeof schema.type === "string" ? [schema.type] : Array.isArray(schema.type) ? schema.type : [];
  const objectLike = types.includes("object") || (!types.length && ("properties" in schema || "required" in schema));

  if (types.length) {
    const verdicts = types.map((t) => isType(data, t));
    if (!verdicts.includes(true) && !verdicts.includes(null)) {
      if (types.length === 1 && (types[0] === "object" || types[0] === "array")) {
        return [`${where} is not an ${types[0]}`];
      }
      return [`${where} is not of type '${types.join("' or '")}'`];
    }
  }
  if (Array.isArray(schema.enum) && !schema.enum.some((v) => same(v, data))) {
    return [`${where} is not one of ${JSON.stringify(schema.enum)}`];
  }
  if (Array.isArray(data) && isObject(schema.items)) {
    return data.flatMap((element, i) => checkSchema(schema.items!, element, `${path}[${i}]`));
  }
  if (objectLike) {
    if (!isObject(data)) return [`${where} is not an object`];
    const errors: string[] = [];
    const prefix = path ? `${path}.` : "";
    for (const key of Array.isArray(schema.required) ? schema.required : []) {
      if (!(key in data)) errors.push(`missing required key ${prefix}${key}`);
    }
    for (const [key, spec] of Object.entries(isObject(schema.properties) ? schema.properties : {})) {
      if (key in data && isObject(spec)) errors.push(...checkSchema(spec, data[key], `${prefix}${key}`));
    }
    return errors;
  }
  return [];
}

/**
 * The document a reply carries and what is wrong with it; exactly one of the
 * two is empty.
 */
export function checkJsonReply(schema: JsonSchema, text: string): { data: unknown; errors: string[] } {
  const data = extract(text);
  if (data === NOTHING) return { data: null, errors: ["no JSON in the reply"] };
  return { data, errors: checkSchema(schema, data) };
}

/**
 * The schema when `responseFormat` asks for JSON, else null. `{}` for a bare
 * json_object, so test against null, not truth.
 */
export function parseJsonFormat(format: unknown): JsonSchema | null {
  if (!isObject(format)) return null;
  if (format.type === "json_object") return {};
  if (format.type === "json_schema") {
    let schema = format.schema;
    if (schema == null) {
      schema = format.json_schema ?? {};
      if (isObject(schema) && isObject(schema.schema)) schema = schema.schema;
    }
    return isObject(schema) ? (schema as JsonSchema) : {};
  }
  return null;
}
