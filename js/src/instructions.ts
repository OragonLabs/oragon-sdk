// Plain instructions for the server's model. Short sentences anyone could
// write: they state the contract and nothing more, and every reply is
// checked against it afterwards.

import { isObject } from "./profiles.js";

function labels(d: Record<string, unknown>): string[] {
  return Array.isArray(d.labels) ? d.labels.map(String) : [];
}

function choice(d: Record<string, unknown>): string {
  const names = labels(d);
  const lines = ["Answer with one of these labels: " + names.join(", ") + "."];
  const descriptions = d.descriptions;
  if (isObject(descriptions) && Object.keys(descriptions).length) {
    lines.push("What each label means:");
    for (const label of names) lines.push(`- ${label}: ${descriptions[label] ?? ""}`.replace(/[: ]+$/, ""));
  }
  if (d.reason ?? true) lines.push("Start your reply with the label, then give a short reason after it.");
  else lines.push("Reply with the label only, and nothing else.");
  return lines.join("\n");
}

function json(d: Record<string, unknown>): string {
  let text = "Reply with one JSON value and nothing else: no explanation and no code fences.";
  if (isObject(d.schema) && Object.keys(d.schema).length) {
    text += " It must match this JSON Schema:\n" + JSON.stringify(d.schema);
  }
  return text;
}

/** Words for a request-level directive, added to the system turn. */
export function systemText(directive: unknown): string | null {
  if (!isObject(directive)) return null;
  if (directive.kind === "choice") return choice(directive);
  if (directive.kind === "json") return json(directive);
  return null;
}

/** Words for a directive sent as a user turn (a follow-up round). */
export function messageText(directive: unknown): string {
  if (!isObject(directive)) return "";
  const names = labels(directive).join(", ");
  switch (directive.kind) {
    case "choice_strict":
      return `Reply with only one of these labels and nothing else: ${names}.`;
    case "choice_recheck":
      return (
        "Check your answer. Think it through step by step, then end with " +
        `'VERDICT: ' followed by one of these labels: ${names}.`
      );
    case "json_retry": {
      const errors = Array.isArray(directive.errors) ? directive.errors.map((e) => `- ${e}`).join("\n") : "";
      return "Your reply did not match the required format:\n" + errors + "\nReply again with corrected JSON only.";
    }
    case "tool_retry":
      return (
        "Your tool call could not be read. Call the tool again with valid JSON " +
        "arguments, or answer in plain text if no tool is needed."
      );
    case "tool_required": {
      const name = directive.name;
      const target = typeof name === "string" && name ? `the ${name} tool` : "one of the tools";
      return `You must call ${target} now. Reply with the tool call only.`;
    }
    default:
      return "";
  }
}
