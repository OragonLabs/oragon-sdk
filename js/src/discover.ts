/**
 * Find model servers and tell which runtime each one is.
 *
 * `identify` turns one address into a `Server`: which runtime it is, its
 * OpenAI-compatible base URL and the models it lists. `discover` (Node only)
 * checks the usual local ports of every known runtime at once. Nothing here
 * sends a prompt: each check is one small GET with a short timeout.
 */

import { ServerNotRunningError } from "./errors.js";
import { defaultFetch, inContainer, isNode, nodeModule, withoutTrailingSlashes, type FetchLike } from "./env.js";
import { isObject, profile, profiles, type FingerprintRule, type Profile } from "./profiles.js";

const CONNECT_TIMEOUT_MS = 250;
const READ_TIMEOUT_MS = 2000;

/** A model server the SDK can talk to. */
export class Server {
  constructor(
    /** The runtime's profile id: "ollama", "vllm", "lmstudio", ... or "generic". */
    readonly runtime: string,
    /** The runtime's display name. */
    readonly name: string,
    /** The OpenAI-compatible base URL, such as http://127.0.0.1:11434/v1. */
    readonly baseUrl: string,
    /** The server's address without the API path, for its native routes. */
    readonly root: string,
    /** Model ids the server lists, in its own spelling. */
    readonly models: readonly string[] = [],
    /** The runtime's version, where it reports one. */
    readonly version: string | null = null,
  ) {}

  get profile(): Profile {
    return profile(this.runtime);
  }

  /** Whether the server is on this machine (or this machine's host). */
  get local(): boolean {
    let host = "";
    try {
      host = new URL(this.root).hostname;
    } catch {
      return false;
    }
    return ["127.0.0.1", "localhost", "::1", "[::1]", "host.docker.internal"].includes(host);
  }
}

export interface IdentifyOptions {
  apiKey?: string;
  timeoutMs?: number;
  fetch?: FetchLike;
}

type Probe = { status: number | null; body: unknown };

export function authHeaders(apiKey?: string): Record<string, string> {
  return apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
}

/** One small GET; never throws. */
export async function getJson(
  fetcher: FetchLike,
  url: string,
  apiKey?: string,
  timeoutMs = READ_TIMEOUT_MS,
): Promise<Probe> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const reply = await fetcher(url, { headers: authHeaders(apiKey), signal: controller.signal });
    const text = await reply.text();
    try {
      return { status: reply.status, body: JSON.parse(text) };
    } catch {
      return { status: reply.status, body: null };
    }
  } catch {
    return { status: null, body: null };
  } finally {
    clearTimeout(timer);
  }
}

function split(baseUrl: string): { root: string; path: string; port: number; host: string } {
  const url = new URL(baseUrl.includes("://") ? baseUrl : `http://${baseUrl}`);
  const port = url.port ? Number(url.port) : url.protocol === "https:" ? 443 : 80;
  return {
    root: `${url.protocol}//${url.host}`,
    path: withoutTrailingSlashes(url.pathname),
    port,
    host: url.hostname,
  };
}

function ruleMatches(rule: FingerprintRule, answer: Probe): boolean {
  if (answer.status === null || answer.status >= 400) return false;
  if (rule.status_only) return true;
  const body = answer.body;
  if (typeof rule.has_key === "string" && !(isObject(body) && rule.has_key in body)) return false;
  if (typeof rule.owned_by === "string") {
    const data = isObject(body) ? body.data : null;
    if (!Array.isArray(data) || !data.some((m) => isObject(m) && m.owned_by === rule.owned_by)) return false;
  }
  return true;
}

async function identifyRuntime(
  fetcher: FetchLike,
  root: string,
  port: number,
  apiKey: string | undefined,
  timeoutMs: number,
): Promise<Profile | null> {
  // Profiles that claim this port first, most specific fingerprint first,
  // then every other fingerprinted runtime: servers are often moved off their
  // own port. Every GET is started at once; rules are then read in order.
  const ordered = [...profiles().values()]
    .filter((p) => p.fingerprint.length > 0 && (!p.portOnly || p.ports.includes(port)))
    .sort((a, b) => {
      const key = (p: Profile) => [p.ports.includes(port) ? 0 : 1, -p.fingerprint.length, p.id === "oragon" ? 0 : 1];
      const [x, y] = [key(a), key(b)];
      for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return x[i]! - y[i]!;
      return 0;
    });
  const answers = new Map<string, Promise<Probe>>();
  const ask = (path: string) => {
    let pending = answers.get(path);
    if (!pending) {
      pending = getJson(fetcher, root + path, apiKey, timeoutMs);
      answers.set(path, pending);
    }
    return pending;
  };
  for (const candidate of ordered) for (const rule of candidate.fingerprint) if (rule.path) ask(rule.path);
  ask("/v1/models");
  for (const candidate of ordered) {
    let all = true;
    for (const rule of candidate.fingerprint) {
      if (typeof rule.path !== "string" || !ruleMatches(rule, await ask(rule.path))) {
        all = false;
        break;
      }
    }
    if (all) return candidate;
  }
  const models = await ask("/v1/models");
  if (models.status !== null && models.status < 400 && isObject(models.body)) return profile("generic");
  return null;
}

export async function listModels(
  fetcher: FetchLike,
  baseUrl: string,
  apiKey?: string,
  timeoutMs = READ_TIMEOUT_MS,
): Promise<string[]> {
  const { status, body } = await getJson(fetcher, withoutTrailingSlashes(baseUrl) + "/models", apiKey, timeoutMs);
  if (status === null || status >= 400 || !isObject(body) || !Array.isArray(body.data)) return [];
  return body.data.filter((m: unknown) => isObject(m) && typeof m.id === "string").map((m: any) => m.id as string);
}

async function version(fetcher: FetchLike, root: string, runtime: string, timeoutMs: number): Promise<string | null> {
  const path = ({ ollama: "/api/version", vllm: "/version" } as Record<string, string>)[runtime];
  if (!path) return null;
  const { body } = await getJson(fetcher, root + path, undefined, timeoutMs);
  return isObject(body) && typeof body.version === "string" ? body.version : null;
}

/**
 * Which runtime answers at `baseUrl`, and what it lists. Throws
 * `ServerNotRunningError` when nothing there speaks the OpenAI API.
 */
export async function identify(baseUrl: string, options: IdentifyOptions = {}): Promise<Server> {
  const fetcher = options.fetch ?? defaultFetch();
  const timeoutMs = options.timeoutMs ?? READ_TIMEOUT_MS;
  const { root, path, port, host } = split(baseUrl);
  for (const known of profiles().values()) {
    if (known.hosts.includes(host)) {
      // A cloud API is known by its address; probing it costs requests and,
      // on some, an authentication error for nothing.
      const base = root + (path || known.openaiPath);
      return new Server(known.id, known.name, base, root, await listModels(fetcher, base, options.apiKey, timeoutMs));
    }
  }
  const found = await identifyRuntime(fetcher, root, port, options.apiKey, timeoutMs);
  if (found === null) {
    const local = host === "127.0.0.1" || host === "localhost";
    throw new ServerNotRunningError(
      `nothing at ${root} speaks the OpenAI API. Start the server or check the port` +
        (local && (await inContainer()) ? " (inside a container, use host.docker.internal instead of localhost)" : ""),
    );
  }
  const base = root + (path || found.openaiPath);
  const [models, ver] = await Promise.all([
    listModels(fetcher, base, options.apiKey, timeoutMs),
    version(fetcher, root, found.id, timeoutMs),
  ]);
  return new Server(found.id, found.name, base, root, models, ver);
}

/**
 * A `Server` for a runtime the caller names, without fingerprinting: for
 * servers that refuse the identifying GETs (a browser calling across origins,
 * a proxy that only forwards /v1).
 */
export async function assume(baseUrl: string, runtime: string, options: IdentifyOptions = {}): Promise<Server> {
  const fetcher = options.fetch ?? defaultFetch();
  const { root, path } = split(baseUrl);
  const prof = profile(runtime);
  const base = root + (path || prof.openaiPath);
  return new Server(prof.id, prof.name, base, root, await listModels(fetcher, base, options.apiKey, options.timeoutMs));
}

export interface DiscoverOptions {
  timeoutMs?: number;
  /** Ports to check instead of every known runtime's default ports. */
  ports?: number[];
  /** Hosts to check instead of this machine (and, in a container, its host). */
  hosts?: string[];
  fetch?: FetchLike;
}

async function candidates(options: DiscoverOptions): Promise<Array<[string, number]>> {
  const hosts = options.hosts ?? ["127.0.0.1", ...((await inContainer()) ? ["host.docker.internal"] : [])];
  const ports =
    options.ports ?? [...new Set([...profiles().values()].flatMap((p) => [...p.ports]))].sort((a, b) => a - b);
  return hosts.flatMap((h) => ports.map((p): [string, number] => [h, p]));
}

async function portOpen(host: string, port: number): Promise<boolean> {
  const net = await nodeModule("net");
  return new Promise((resolve) => {
    const socket = net.createConnection({ host, port });
    const finish = (open: boolean) => {
      socket.destroy();
      resolve(open);
    };
    socket.setTimeout(CONNECT_TIMEOUT_MS, () => finish(false));
    socket.once("connect", () => finish(true));
    socket.once("error", () => finish(false));
  });
}

/**
 * Every model server answering at a usual local address (Node only). Checks
 * each known runtime's default port at once; servers that list a model come
 * first.
 */
export async function discover(options: DiscoverOptions = {}): Promise<Server[]> {
  if (!isNode()) {
    throw new ServerNotRunningError(
      "finding servers on local ports needs Node; in a browser, pass the server's address as baseUrl",
    );
  }
  const targets = await candidates(options);
  const found = await Promise.all(
    targets.map(async ([host, port]) => {
      if (!(await portOpen(host, port))) return null;
      try {
        return await identify(`http://${host}:${port}`, { timeoutMs: options.timeoutMs, fetch: options.fetch });
      } catch {
        return null;
      }
    }),
  );
  const servers = found.filter((s): s is Server => s !== null);
  return [...servers.filter((s) => s.models.length), ...servers.filter((s) => !s.models.length)];
}

/** A `Server` for `baseUrl`; "auto" picks the first local one with a model. */
export async function resolve(
  baseUrl: string,
  options: IdentifyOptions & { runtime?: string; discover?: DiscoverOptions } = {},
): Promise<Server> {
  if (baseUrl !== "auto") {
    return options.runtime ? assume(baseUrl, options.runtime, options) : identify(baseUrl, options);
  }
  const found = await discover({ fetch: options.fetch, ...options.discover });
  if (found[0]?.models.length) return found[0];
  if (found[0]) {
    throw new ServerNotRunningError(
      `${found[0].name} is running at ${found[0].baseUrl} but lists no model; load or pull one first`,
    );
  }
  const checked = (await candidates(options.discover ?? {})).map(([h, p]) => `${h}:${p}`).join(", ");
  throw new ServerNotRunningError(
    `no model server found on this machine (checked ${checked}). Start one (Ollama, LM Studio, vLLM, ...), ` +
      "or pass its address as baseUrl",
  );
}
