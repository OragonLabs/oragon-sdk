// What the SDK runs in. Node-only features (finding servers on local ports,
// reading audio from a path) load Node's modules on demand, so the package
// itself imports nothing a browser lacks.

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export function isNode(): boolean {
  const proc = (globalThis as any).process;
  return typeof proc?.versions?.node === "string";
}

/** A Node built-in module, loaded only when it is needed. */
export async function nodeModule(name: string): Promise<any> {
  // Built from a variable so browser bundlers leave it alone.
  const specifier = "node:" + name;
  return import(/* webpackIgnore: true */ /* @vite-ignore */ specifier);
}

export async function inContainer(): Promise<boolean> {
  if (!isNode()) return false;
  try {
    const fs = await nodeModule("fs");
    return fs.existsSync("/.dockerenv") || fs.existsSync("/run/.containerenv");
  } catch {
    return false;
  }
}

export function defaultFetch(): FetchLike {
  const f = (globalThis as any).fetch;
  if (typeof f !== "function") {
    throw new TypeError("no global fetch: use Node 18 or newer, or pass fetch to the client");
  }
  return f.bind(globalThis);
}

/** `text` without the slashes it ends in. A loop, not a regular expression:
 * `/\/+$/` backtracks on a long run of slashes that does not end the text. */
export function withoutTrailingSlashes(text: string): string {
  let end = text.length;
  while (end > 0 && text.charCodeAt(end - 1) === 47) end--;
  return text.slice(0, end);
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const timer = setTimeout(done, ms);
    function done() {
      signal?.removeEventListener("abort", stop);
      resolve();
    }
    function stop() {
      clearTimeout(timer);
      reject(signal!.reason);
    }
    signal?.addEventListener("abort", stop, { once: true });
  });
}

export function randomId(length = 24): string {
  let out = "";
  while (out.length < length) out += Math.random().toString(16).slice(2);
  return out.slice(0, length);
}
