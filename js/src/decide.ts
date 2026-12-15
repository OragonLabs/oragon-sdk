// Single-label decisions: cap the round short, find the label in the reply,
// and ask once more for the bare label when the model answered in prose. Not
// constrained decoding, and it does not pretend to be: when no label can be
// found, `matched` is false rather than a guess.

import { MalformedRequestError } from "./errors.js";
import { isObject } from "./profiles.js";
import type { ChatCompletion, Directive, Settings } from "./types.js";
import type { InputMessage } from "./wire.js";

/** Enough for a label and a short reason. */
const DEFAULT_MAX_TOKENS = 24;
/** The check round writes a sentence or two of re-examination, then the verdict. */
const THINKING_MAX_TOKENS = 96;

/** What a "choice" response format returns. Check `matched` before trusting `choice`. */
export class Decision {
  constructor(
    /** One of the labels, spelled as the caller spelled it, or null when none was found. */
    readonly choice: string | null,
    /** The model's reason, the words after the label. */
    readonly reason: string,
    /** Whether a label was found at all. */
    readonly matched: boolean,
    /** The model's reply, verbatim. */
    readonly text: string,
    /** The full completion behind the decision. */
    readonly response: ChatCompletion,
  ) {}
}

export interface ChoiceFormat {
  labels: string[];
  reason: boolean;
  descriptions: Record<string, string> | null;
}

/** The labels, reason flag and descriptions of a "choice" format, or null for any other format. */
export function parseChoiceFormat(format: unknown): ChoiceFormat | null {
  if (!isObject(format) || format.type !== "choice") return null;
  const raw = format.choices ?? [];
  let labels: string[];
  let descriptions: Record<string, string> | null = null;
  if (isObject(raw)) {
    labels = validate(Object.keys(raw));
    const found: Record<string, string> = {};
    for (const [label, text] of Object.entries(raw)) if (String(text ?? "").trim()) found[label] = String(text);
    descriptions = Object.keys(found).length ? found : null;
  } else {
    labels = validate(Array.isArray(raw) ? raw : []);
  }
  return { labels, reason: format.reason !== false, descriptions };
}

function validate(choices: unknown[]): string[] {
  if (choices.length < 2) throw new MalformedRequestError('a "choice" response format needs at least two choices');
  if (choices.some((c) => typeof c !== "string" || !c.trim())) {
    throw new MalformedRequestError('"choice" response format choices must be non-empty strings');
  }
  const labels = choices as string[];
  if (new Set(labels.map((c) => c.toUpperCase())).size !== labels.length) {
    // Matching ignores case, so labels that collide by case would make the
    // parse a coin toss between them.
    throw new MalformedRequestError('"choice" response format choices must be distinct ignoring case');
  }
  return labels;
}

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const WORD = "[\\p{L}\\p{N}_]";

interface Needle {
  search: RegExp;
  start: RegExp;
  full: RegExp;
  canonical: Map<string, string>;
}

function needle(labels: string[]): Needle {
  // Longest label first, so "NOT SAME" cannot be eaten by a shorter "SAME".
  const ordered = [...labels].sort((a, b) => b.length - a.length);
  const core = `(?<!${WORD})(${ordered.map(escape).join("|")})(?!${WORD})`;
  return {
    search: new RegExp(core, "iu"),
    start: new RegExp("^" + core, "iu"),
    full: new RegExp("^" + core + "$", "iu"),
    canonical: new Map(labels.map((c) => [c.toUpperCase(), c])),
  };
}

const trimReason = (s: string) => s.trim().replace(/^[-\u2014\u2013:,. ]+/, "").trim();

function strip(s: string, chars: string): string {
  let a = 0;
  let b = s.length;
  while (a < b && chars.includes(s[a]!)) a++;
  while (b > a && chars.includes(s[b - 1]!)) b--;
  return s.slice(a, b);
}

/** Verdict first: the label opens the reply, the rest is why. */
function parse(text: string, n: Needle): [string | null, string, boolean] {
  const match = n.search.exec(text);
  if (!match) return [null, "", false];
  return [n.canonical.get(match[1]!.toUpperCase())!, trimReason(text.slice(match.index + match[0].length)), true];
}

// The marker a check reply is asked to end with, matched anywhere: a model
// told to end with "VERDICT: X" often writes "Therefore, the verdict is: X".
const VERDICT_MARKER =
  /\b(?:final(?:\s+(?:verdict|answer|decision))?|verdict|answer|decision)\b(?:\s+(?:is|was))?[^\w\n]{0,12}/gi;

function reasonAround(before: string, after: string): string {
  const head = strip(before, " \n*");
  if (/[.!?:]$/.test(head)) return head;
  const cut = Math.max(head.lastIndexOf(". "), head.lastIndexOf("\n"), head.lastIndexOf("! "), head.lastIndexOf("? "));
  if (cut !== -1) return head.slice(0, cut + 1).trim();
  return trimReason(after);
}

/** The verdict a check reply declared, never one read out of prose. */
function parseThinking(text: string, n: Needle): [string | null, string, boolean] {
  const markers = [...text.matchAll(VERDICT_MARKER)].reverse();
  for (const marker of markers) {
    const end = marker.index! + marker[0].length;
    const tail = text.slice(end).replace(/^[ *"']+/, "");
    const hit = n.start.exec(tail);
    if (hit) {
      return [
        n.canonical.get(hit[1]!.toUpperCase())!,
        reasonAround(text.slice(0, marker.index), tail.slice(hit[0].length)),
        true,
      ];
    }
  }
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim());
  // Only the closing lines: a bare label above prose is a heading, not a conclusion.
  for (let i = lines.length - 1; i > Math.max(lines.length - 3, -1); i--) {
    const hit = n.full.exec(strip(lines[i]!.trim(), ' .*"\''));
    if (hit) return [n.canonical.get(hit[1]!.toUpperCase())!, lines.slice(0, i).join("\n").trim(), true];
  }
  return [null, "", false];
}

function settingsFor(settings: Settings | undefined, cap = DEFAULT_MAX_TOKENS, forceCap = false): Settings {
  if (!settings) return { temperature: 0, maxTokens: cap };
  const { thinking: _thinking, ...rest } = settings;
  if (forceCap || rest.maxTokens == null) rest.maxTokens = cap;
  return rest;
}

export type Round = (args: {
  messages: InputMessage[];
  settings: Settings;
  directive: Directive | null;
}) => Promise<ChatCompletion>;

const contentOf = (r: ChatCompletion) => (r.choices[0]?.message.content ?? "").trim();
const assistant = (text: string): InputMessage => ({ role: "assistant", content: text });

export async function runChoice(
  round: Round,
  messages: readonly InputMessage[],
  format: ChoiceFormat,
  settings: Settings | undefined,
): Promise<Decision> {
  const { labels } = format;
  const thinking = settings?.thinking === true;
  const n = needle(labels);
  const directive: Directive = { kind: "choice", labels: [...labels], reason: format.reason };
  if (format.descriptions) directive.descriptions = { ...format.descriptions };
  let response = await round({ messages: [...messages], settings: settingsFor(settings), directive });
  const text = contentOf(response);
  let [choice, why, matched] = parse(text, n);
  if (!matched) {
    // The model answered in prose without a label: one short round asks for
    // the bare label with the prose still in view.
    const [verdictText, again] = await askForLabel(round, [...messages, assistant(text)], labels, settings, directive);
    [choice, , matched] = parse(verdictText, n);
    if (matched) return new Decision(choice, text, true, `${text}\n${verdictText}`, again);
  }
  if (matched && thinking) {
    return recheck(round, messages, labels, n, settings, new Decision(choice, why, true, text, response));
  }
  return new Decision(choice, why, matched, text, response);
}

async function askForLabel(
  round: Round,
  history: InputMessage[],
  labels: string[],
  settings: Settings | undefined,
  directive: Directive,
): Promise<[string, ChatCompletion]> {
  const response = await round({
    messages: [...history, { role: "user", directive: { kind: "choice_strict", labels: [...labels] } }],
    settings: settingsFor(settings, 8, true),
    directive: { ...directive, reason: false },
  });
  return [contentOf(response), response];
}

/**
 * `thinking: true`: show the model its answer and let it check it. A check
 * that declares no verdict leaves the first answer standing.
 */
async function recheck(
  round: Round,
  messages: readonly InputMessage[],
  labels: string[],
  n: Needle,
  settings: Settings | undefined,
  first: Decision,
): Promise<Decision> {
  const followup: InputMessage[] = [
    ...messages,
    assistant(first.text),
    { role: "user", directive: { kind: "choice_recheck", labels: [...labels] } },
  ];
  let response = await round({
    messages: followup,
    settings: settingsFor(settings, THINKING_MAX_TOKENS, true),
    directive: null,
  });
  let text = contentOf(response);
  let [choice, why, matched] = parseThinking(text, n);
  if (!matched && response.choices[0]?.finish_reason === "length") {
    // The check ran out of room before its verdict line: ask for it.
    const [verdictText, verdict] = await askForLabel(round, [...followup, assistant(text)], labels, settings, {
      kind: "choice",
      labels: [...labels],
    });
    [choice, , matched] = parse(verdictText, n);
    if (matched) {
      why = text;
      response = verdict;
      text = `${text}\n${verdictText}`;
    }
  }
  if (!matched) return first;
  return new Decision(choice, why || first.reason, true, `${first.text}\n${text}`, response);
}
