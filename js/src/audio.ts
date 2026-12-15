/**
 * Speech to text on any server with `/v1/audio/transcriptions` (Ollama, vLLM,
 * LocalAI, Whisper-based speech servers, cloud APIs). Sends the recording as
 * multipart form data and returns the text and its timed segments.
 */

import { FeatureUnsupportedError, MalformedRequestError, ModelNotFoundError, ServerError } from "./errors.js";
import { isNode, nodeModule } from "./env.js";
import { isObject } from "./profiles.js";
import type { Transport } from "./transport.js";
import type { Segment, Transcript } from "./types.js";

/** Words that mark a speech-to-text model in a server's model list. */
const SPEECH_HINTS = ["whisper", "speech", "parakeet", "transcribe", "asr", "stt"];

/** A recording: a Blob or File, its bytes, or (in Node) a file path. */
export type AudioInput = Blob | ArrayBuffer | ArrayBufferView | string;

export interface TranscribeOptions {
  model?: string;
  language?: string;
  /** Words the recording is likely to contain, as a hint. */
  prompt?: string;
  /** The file name sent with the audio; its extension tells the server the format. Default "audio.wav". */
  filename?: string;
  signal?: AbortSignal;
}

async function toBlob(audio: AudioInput, filename?: string): Promise<[Blob, string]> {
  if (typeof audio === "string") {
    if (!isNode()) throw new MalformedRequestError("a file path needs Node; in a browser, pass a Blob or the bytes");
    const fs = await nodeModule("fs/promises");
    const path = await nodeModule("path");
    let data: Uint8Array;
    try {
      data = await fs.readFile(audio);
    } catch (error) {
      throw new MalformedRequestError(`could not read ${audio}: ${(error as Error).message}`, { cause: error });
    }
    return [new Blob([data as BlobPart]), filename ?? path.basename(audio)];
  }
  if (typeof Blob !== "undefined" && audio instanceof Blob) {
    const named = (audio as { name?: unknown }).name;
    return [audio, filename ?? (typeof named === "string" && named ? named : "audio.wav")];
  }
  if (audio instanceof ArrayBuffer) return [new Blob([audio]), filename ?? "audio.wav"];
  if (ArrayBuffer.isView(audio)) {
    const bytes = new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength);
    return [new Blob([bytes as BlobPart]), filename ?? "audio.wav"];
  }
  throw new MalformedRequestError("audio must be a Blob, an ArrayBuffer, a typed array, or a file path");
}

/** `client.audio`. */
export class AudioClient {
  constructor(private readonly transport: Transport) {}

  private async speechModel(model?: string): Promise<string> {
    if (model) return model;
    const server = await this.transport.server();
    const found = server.models.find((name) => SPEECH_HINTS.some((hint) => name.toLowerCase().includes(hint)));
    if (found) return found;
    throw new ModelNotFoundError(`${server.name} lists no speech-to-text model; pass model with the one to use`);
  }

  /** Transcribe a recording on the server. */
  async transcribe(audio: AudioInput, options: TranscribeOptions = {}): Promise<Transcript> {
    const server = await this.transport.server();
    if (server.profile.supports("transcription") === false) {
      throw new FeatureUnsupportedError(`${server.name} has no speech-to-text route; use a server that does`);
    }
    const [blob, name] = await toBlob(audio, options.filename);
    const model = await this.speechModel(options.model);
    const form = new FormData();
    form.append("file", blob, name);
    form.append("model", model);
    form.append("response_format", "verbose_json");
    if (options.language) form.append("language", options.language);
    if (options.prompt) form.append("prompt", options.prompt);
    const reply = await this.transport.postForm("/audio/transcriptions", form, model, options.signal);
    return transcript(reply.text);
  }
}

function transcript(text: string): Transcript {
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return { text: text.trim(), segments: [], duration: 0, speechSeconds: 0 };
  }
  if (!isObject(body)) throw new ServerError("the server's transcription answer was not an object");
  const segments: Segment[] = [];
  for (const raw of Array.isArray(body.segments) ? body.segments : []) {
    if (!isObject(raw) || typeof raw.text !== "string") continue;
    const start = Number(raw.start ?? 0);
    const end = Number(raw.end ?? 0);
    if (Number.isFinite(start) && Number.isFinite(end)) segments.push({ start, end, text: raw.text.trim() });
  }
  const duration =
    typeof body.duration === "number" && Number.isFinite(body.duration)
      ? body.duration
      : segments.length
        ? segments[segments.length - 1]!.end
        : 0;
  const words = typeof body.text === "string" ? body.text.trim() : "";
  return { text: words, segments, duration, speechSeconds: duration };
}
