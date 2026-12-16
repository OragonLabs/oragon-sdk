/**
 * Voice calls from a web page to Oragon's engine (paid engine): `connectVoice`.
 *
 * The engine runs the call: it listens, answers, speaks and handles being
 * talked over. This module only connects the page to it over WebRTC: the
 * microphone goes up with the browser's own echo cancellation, noise
 * suppression and gain control on, the agent's voice comes back as an audio
 * track the page plays, and the call's events and the page's few messages
 * travel on a data channel. It also runs the page's tool functions when the
 * engine asks for them.
 */

import { defaultFetch, withoutTrailingSlashes, type FetchLike } from "./env.js";
import {
  EngineUnauthorizedError,
  MalformedRequestError,
  OragonError,
  PaidPlanRequiredError,
  ServerError,
  VoiceAllowanceError,
  VoiceCallLimitError,
  VoiceTrialEndedError,
  VoiceUnavailableError,
  type ErrorOptions,
} from "./errors.js";

/** What a call event is about. */
export type VoiceEventType =
  | "voice_ready"
  | "user_started"
  | "user_partial"
  | "user_eager"
  | "user_resumed"
  | "user_final"
  | "turn_end"
  | "reply_started"
  | "reply_text"
  | "agent_paused"
  | "agent_resumed"
  | "interrupt"
  | "history_truncated"
  | "tool_call"
  | "reply_done"
  | "metrics"
  | "voice_notice"
  | "voice_closed"
  | "error";

/**
 * Something a voice call has to say. `type` says what; the other fields are
 * there when the event carries them:
 *
 * - `voice_ready`: the call is open (`settings`, `voice`, `seconds_left`).
 * - `user_started`, `user_partial`, `user_eager`, `user_resumed`, `user_final`:
 *   the caller is talking; `text` is what they said so far.
 * - `turn_end`: the caller's turn is over and the agent answers (`text`, `by`).
 * - `reply_started`, `reply_text` (words as they are heard), `reply_done`.
 * - `agent_paused`, `agent_resumed`: the agent stopped for the caller, and
 *   carried on.
 * - `interrupt`: the caller talked over the agent (`reason` `"words"`), or the
 *   page called `interrupt()` (`"client"`).
 * - `history_truncated`: the reply was cut off; `heard_text` is what the caller
 *   heard of it, and what the agent remembers saying.
 * - `tool_call`: the agent wants a tool run (`name`, `args`, `call_id`).
 *   Answered for you when `tools` names it.
 * - `metrics`: how long each step took, in milliseconds.
 * - `voice_notice`: worth knowing, stops nothing (`code`, `message`).
 * - `voice_closed`: the call is over (`voice_seconds`).
 * - `error`: the engine refused something (`code`, `message`).
 *
 * `utterance` numbers the caller's stretches of speech and `reply` the agent's
 * answers, so events about the same one can be matched.
 */
export interface VoiceEvent {
  type: VoiceEventType;
  utterance?: number;
  reply?: number;
  text?: string;
  by?: "smart" | "silence" | "max_wait" | "manual";
  reason?: "words" | "client";
  heard_text?: string;
  call_id?: string;
  name?: string;
  args?: unknown;
  interrupted?: boolean;
  eou_ms?: number | null;
  ttft_ms?: number | null;
  tts_first_ms?: number | null;
  v2v_ms?: number | null;
  barge_silence_ms?: number | null;
  settings?: Record<string, unknown>;
  voice?: string;
  rate_out?: number;
  seconds_left?: number;
  voice_seconds?: number;
  code?: string;
  message?: string;
}

/** A tool definition, as chat requests take them. */
export interface VoiceToolDefinition {
  type: "function";
  function: { name: string; description?: string; parameters?: Record<string, unknown> };
}

/** How the call runs. A call token that fixed these wins over the page's. */
export interface VoiceSettings {
  /** One of the engine's voices, for example `"af_heart"`. */
  voice?: string;
  /** Speaking speed; 1 is normal. */
  speed?: number;
  /** How the caller's turn is known to be over. Default `"smart"`. */
  turn?: "smart" | "silence" | "manual";
  /** Whether the caller can talk over the agent. Default `"on"`. */
  interruptions?: "on" | "off";
  /** What the agent is told to do. */
  instructions?: string;
  /** What the agent says as the call opens. */
  greeting?: string;
  /** The conversation so far, as chat messages. */
  history?: Array<{ role: string; content: string }>;
  /** Tools the agent may call; `tools` in the options runs them. */
  tools?: VoiceToolDefinition[];
}

export interface VoiceOptions {
  /** The engine's address, for example `"https://voice.example.com"`. */
  url: string;
  /** A call token from your backend (`POST /v1/voice/webrtc/token`). */
  token: string;
  /** STUN and TURN servers: the `ice_servers` that came with the token. */
  iceServers?: RTCIceServer[];
  settings?: VoiceSettings;
  /** Where the agent's voice plays. Default: an audio element made for the call. */
  audio?: HTMLAudioElement;
  /** A microphone stream to use instead of asking for one. */
  microphone?: MediaStream;
  /** Every event, as it arrives. */
  onEvent?: (event: VoiceEvent) => void;
  /** One function per event type. */
  on?: { [K in VoiceEventType]?: (event: VoiceEvent) => void };
  /** Runs each tool the agent calls, by name; what it returns is the result. */
  tools?: Record<string, (args: any) => unknown>;
  /** The call failed after it opened, or the connection was lost. */
  onError?: (error: OragonError) => void;
  /** A fetch to use instead of the global one. */
  fetch?: FetchLike;
}

/** The microphone as the engine expects it: the browser cleans it up. */
export const MICROPHONE: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
};

const BY_CODE: Record<string, new (message: string, options?: ErrorOptions) => OragonError> = {
  voice_door_unavailable: PaidPlanRequiredError,
  voice_unavailable: VoiceUnavailableError,
  voice_trial_ended: VoiceTrialEndedError,
  voice_allowance_used: VoiceAllowanceError,
  voice_call_limit: VoiceCallLimitError,
  invalid_api_key: EngineUnauthorizedError,
  invalid_call_token: EngineUnauthorizedError,
  malformed_request: MalformedRequestError,
};

function errorFor(code: string | undefined, message: string, status: number | null = null): OragonError {
  const kind = (code && BY_CODE[code]) || (status === 401 || status === 403 ? EngineUnauthorizedError : ServerError);
  const options: ErrorOptions = { status };
  if (kind === ServerError) {
    options.code = code || "server_error";
    options.retryable = status !== null && status >= 500;
  }
  return new kind(message, options);
}

/** A voice call in progress. */
export class VoiceCall {
  /** The settings the call runs with, as the engine reported them. */
  readonly settings: Record<string, unknown>;
  /** The voice the agent speaks with. */
  readonly voice: string;
  private closed = false;

  /** @internal */
  constructor(
    private readonly pc: RTCPeerConnection,
    private readonly channel: RTCDataChannel,
    private readonly microphone: MediaStream,
    private readonly ownsMicrophone: boolean,
    ready: VoiceEvent,
  ) {
    this.settings = ready.settings ?? {};
    this.voice = ready.voice ?? "";
  }

  private send(message: Record<string, unknown>): void {
    if (this.channel.readyState === "open") this.channel.send(JSON.stringify(message));
  }

  /** The agent says `text` now (a notice, a line of your own). */
  say(text: string, options: { interruptible?: boolean } = {}): void {
    this.send({ type: "voice_say", text, interruptible: options.interruptible ?? true });
  }

  /** Stop the agent, as a "stop" button would. */
  interrupt(): void {
    this.send({ type: "voice_interrupt" });
  }

  /** The caller's turn is over now (push to talk, `turn: "manual"`). */
  commit(): void {
    this.send({ type: "voice_commit" });
  }

  /** Answer a `tool_call` event yourself. */
  toolResult(callId: string, result: unknown): void {
    this.send({ type: "tool_result", call_id: callId, result });
  }

  /** End the call: the turn in progress finishes, then `voice_closed` arrives and the connection closes. */
  close(): void {
    this.send({ type: "voice_close" });
  }

  /** Hang up at once. */
  hangUp(): void {
    this.send({ type: "voice_abort" });
    this.release();
  }

  /** @internal */
  release(): void {
    if (this.closed) return;
    this.closed = true;
    this.channel.close();
    this.pc.close();
    if (this.ownsMicrophone) for (const track of this.microphone.getTracks()) track.stop();
  }
}

function play(options: VoiceOptions, stream: MediaStream): void {
  let element = options.audio;
  if (!element && typeof document !== "undefined") {
    element = document.createElement("audio");
  }
  if (!element) return;
  element.autoplay = true;
  element.srcObject = stream;
  void element.play?.()?.catch?.(() => {});
}

async function runTool(
  options: VoiceOptions,
  event: VoiceEvent,
  answer: (callId: string, result: unknown) => void,
): Promise<void> {
  const tool = event.name ? options.tools?.[event.name] : undefined;
  if (!tool) return;
  let result: unknown;
  try {
    result = await tool(event.args ?? {});
  } catch (error) {
    result = { error: error instanceof Error ? `${error.name}: ${error.message}` : String(error) };
  }
  answer(event.call_id ?? "", result === undefined ? null : result);
}

/**
 * Call the agent from this page. Asks for the microphone (unless one is
 * given), connects to the engine, and resolves once the call is open.
 * Refusals arrive as typed errors: `PaidPlanRequiredError` for an engine
 * without browser calls, `VoiceCallLimitError` when as many calls are open as
 * the plan takes, `EngineUnauthorizedError` for a token the engine did not take.
 */
export async function connectVoice(options: VoiceOptions): Promise<VoiceCall> {
  const Peer = (globalThis as any).RTCPeerConnection as typeof RTCPeerConnection | undefined;
  if (typeof Peer !== "function") {
    throw new MalformedRequestError("voice calls need a browser with WebRTC (RTCPeerConnection)");
  }
  if (!options.url || !options.token) {
    throw new MalformedRequestError("connectVoice needs the engine's url and a call token");
  }
  const fetch = options.fetch ?? defaultFetch();
  const ownsMicrophone = !options.microphone;
  const microphone =
    options.microphone ?? (await (globalThis as any).navigator.mediaDevices.getUserMedia({ audio: MICROPHONE }));
  const pc = new Peer({ iceServers: options.iceServers ?? [] });
  const channel = pc.createDataChannel("oragon");
  for (const track of microphone.getAudioTracks()) pc.addTrack(track, microphone);
  pc.ontrack = (event) => play(options, event.streams[0] ?? new MediaStream([event.track]));

  let call: VoiceCall | null = null;
  const release = () => {
    if (call) call.release();
    else {
      channel.close();
      pc.close();
      if (ownsMicrophone) for (const track of microphone.getTracks()) track.stop();
    }
  };

  const opened = new Promise<VoiceEvent>((resolve, reject) => {
    const fail = (error: OragonError) => {
      if (call) options.onError?.(error);
      else reject(error);
      release();
    };
    channel.onmessage = (message: MessageEvent) => {
      let event: VoiceEvent;
      try {
        event = JSON.parse(String(message.data));
      } catch {
        return;
      }
      if (!event || typeof event.type !== "string") return;
      options.onEvent?.(event);
      options.on?.[event.type]?.(event);
      if (event.type === "voice_ready") resolve(event);
      else if (event.type === "tool_call") void runTool(options, event, (id, result) => call?.toolResult(id, result));
      else if (event.type === "voice_closed") release();
      else if (event.type === "error") {
        const error = errorFor(event.code, event.message ?? "the voice call failed");
        if (call) options.onError?.(error);
        else fail(error);
      }
    };
    pc.onconnectionstatechange = () => {
      if (pc.connectionState === "failed") {
        fail(
          new ServerError(
            "the call's connection failed; a browser behind a strict firewall needs a TURN server " +
              "(iceServers)",
            { code: "connection_failed" },
          ),
        );
      }
    };
  });

  // Read below; until then a failure must not go unhandled.
  opened.catch(() => {});
  try {
    await pc.setLocalDescription(await pc.createOffer());
    const reply = await fetch(withoutTrailingSlashes(options.url) + "/v1/voice/webrtc/offer", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${options.token}` },
      body: JSON.stringify({ ...(options.settings ?? {}), sdp: pc.localDescription?.sdp ?? "" }),
    });
    const body: any = await reply.json().catch(() => ({}));
    if (!reply.ok) {
      throw errorFor(body?.error?.code, body?.error?.message ?? `the engine answered ${reply.status}`, reply.status);
    }
    await pc.setRemoteDescription({ type: "answer", sdp: String(body.sdp ?? "") });
    const ready = await opened;
    call = new VoiceCall(pc, channel, microphone, ownsMicrophone, ready);
    return call;
  } catch (error) {
    release();
    throw error;
  }
}
