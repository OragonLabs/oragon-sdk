import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, test } from "node:test";

import {
  EngineUnauthorizedError,
  MICROPHONE,
  MalformedRequestError,
  PaidPlanRequiredError,
  VoiceCall,
  VoiceCallLimitError,
  VoiceUnavailableError,
  connectVoice,
} from "../dist/index.js";

// A stand-in for the browser's WebRTC: the page's side of the call, which the
// tests play the engine's side against.

class FakeTrack {
  constructor() {
    this.stopped = false;
  }
  stop() {
    this.stopped = true;
  }
}

class FakeStream {
  constructor(tracks = [new FakeTrack()]) {
    this.tracks = tracks;
  }
  getAudioTracks() {
    return this.tracks;
  }
  getTracks() {
    return this.tracks;
  }
}

class FakeChannel {
  constructor(label) {
    this.label = label;
    this.readyState = "open";
    this.sent = [];
    this.onmessage = null;
  }
  send(text) {
    this.sent.push(JSON.parse(text));
  }
  close() {
    this.readyState = "closed";
  }
  /** The engine sends an event. */
  deliver(event) {
    this.onmessage?.({ data: JSON.stringify(event) });
  }
}

class FakePeer {
  static last = null;
  constructor(config) {
    this.config = config;
    this.tracks = [];
    this.channels = [];
    this.closed = false;
    this.connectionState = "new";
    this.localDescription = null;
    this.remoteDescription = null;
    FakePeer.last = this;
  }
  createDataChannel(label) {
    const channel = new FakeChannel(label);
    this.channels.push(channel);
    return channel;
  }
  addTrack(track, stream) {
    this.tracks.push({ track, stream });
  }
  async createOffer() {
    return { type: "offer", sdp: "v=0\r\noffer\r\n" };
  }
  async setLocalDescription(description) {
    this.localDescription = description;
  }
  async setRemoteDescription(description) {
    this.remoteDescription = description;
    // The engine's side opens the call once the answer is in.
    queueMicrotask(() => engine.onAnswer?.(this));
  }
  close() {
    this.closed = true;
  }
  fail() {
    this.connectionState = "failed";
    this.onconnectionstatechange?.();
  }
}

/** What the engine does: answers offers, then whatever the test says. */
const engine = { onAnswer: null, requests: [] };
let asked = null;

function answering(status, body) {
  return async (url, init) => {
    engine.requests.push({ url, init, body: JSON.parse(init.body) });
    return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
  };
}

const READY = { id: "call", type: "voice_ready", settings: { echo: "browser", turn: "smart" }, voice: "af_heart", rate_out: 24000 };

// Node 21 and later have a read-only global `navigator`: it is swapped
// with defineProperty and put back as it was.
const ownNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");

beforeEach(() => {
  globalThis.RTCPeerConnection = FakePeer;
  asked = null;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    writable: true,
    value: {
      mediaDevices: {
        getUserMedia: async (constraints) => {
          asked = constraints;
          return new FakeStream();
        },
      },
    },
  });
  engine.requests = [];
  engine.onAnswer = (peer) => peer.channels[0].deliver(READY);
});

afterEach(() => {
  delete globalThis.RTCPeerConnection;
  if (ownNavigator) Object.defineProperty(globalThis, "navigator", ownNavigator);
  else delete globalThis.navigator;
});

const audio = () => ({ autoplay: false, srcObject: null, play: async () => {} });

describe("browser voice calls", () => {
  test("the offer goes to the engine with the token, and the call opens", async () => {
    const element = audio();
    const call = await connectVoice({
      url: "https://voice.example.com/",
      token: "oct1.abc",
      iceServers: [{ urls: "turn:turn.example.com:3478", username: "u", credential: "p" }],
      settings: { voice: "am_michael", greeting: "Hello." },
      audio: element,
      fetch: answering(200, { type: "answer", sdp: "v=0\r\nanswer\r\n" }),
    });
    assert.ok(call instanceof VoiceCall);
    assert.equal(call.voice, "af_heart");
    assert.deepEqual(call.settings, READY.settings);
    const [request] = engine.requests;
    assert.equal(request.url, "https://voice.example.com/v1/voice/webrtc/offer");
    assert.equal(request.init.headers.authorization, "Bearer oct1.abc");
    assert.deepEqual(request.body, { voice: "am_michael", greeting: "Hello.", sdp: "v=0\r\noffer\r\n" });
    const peer = FakePeer.last;
    assert.deepEqual(peer.config.iceServers, [{ urls: "turn:turn.example.com:3478", username: "u", credential: "p" }]);
    assert.deepEqual(peer.remoteDescription, { type: "answer", sdp: "v=0\r\nanswer\r\n" });
    assert.equal(peer.channels[0].label, "oragon");
    assert.equal(peer.tracks.length, 1, "the microphone goes up");
    // The browser cleans the microphone up: its echo cancellation needs the reply as a track.
    assert.deepEqual(asked, { audio: MICROPHONE });
    assert.deepEqual(MICROPHONE, { echoCancellation: true, noiseSuppression: true, autoGainControl: true });
    // The agent's voice plays where the page said.
    const reply = new FakeStream();
    peer.ontrack({ streams: [reply], track: reply.tracks[0] });
    assert.equal(element.srcObject, reply);
    assert.equal(element.autoplay, true);
  });

  test("events reach their handlers, and the page's messages go on the data channel", async () => {
    const seen = [];
    const typed = [];
    const call = await connectVoice({
      url: "http://127.0.0.1:8080",
      token: "t",
      audio: audio(),
      onEvent: (event) => seen.push(event.type),
      on: { turn_end: (event) => typed.push(event.text), interrupt: (event) => typed.push(event.reason) },
      fetch: answering(200, { sdp: "a" }),
    });
    const channel = FakePeer.last.channels[0];
    channel.deliver({ id: "call", type: "user_started", utterance: 0 });
    channel.deliver({ id: "call", type: "turn_end", utterance: 0, text: "What time is it?", by: "smart" });
    channel.deliver({ id: "call", type: "interrupt", reply: 1, reason: "words" });
    channel.deliver({ nonsense: true });
    assert.deepEqual(seen, ["voice_ready", "user_started", "turn_end", "interrupt"]);
    assert.deepEqual(typed, ["What time is it?", "words"]);

    call.say("One moment.", { interruptible: false });
    call.interrupt();
    call.commit();
    call.toolResult("c1", { ok: true });
    call.close();
    assert.deepEqual(channel.sent, [
      { type: "voice_say", text: "One moment.", interruptible: false },
      { type: "voice_interrupt" },
      { type: "voice_commit" },
      { type: "tool_result", call_id: "c1", result: { ok: true } },
      { type: "voice_close" },
    ]);
    // The engine ends the call: the connection and the microphone are let go.
    channel.deliver({ id: "call", type: "voice_closed", voice_seconds: 12.5 });
    assert.equal(FakePeer.last.closed, true);
    assert.equal(FakePeer.last.tracks[0].track.stopped, true);
  });

  test("the page's tools run when the agent calls them", async () => {
    const call = await connectVoice({
      url: "http://127.0.0.1:8080",
      token: "t",
      audio: audio(),
      tools: {
        weather: async ({ city }) => ({ city, sky: "clear" }),
        broken: () => {
          throw new Error("no network");
        },
      },
      fetch: answering(200, { sdp: "a" }),
    });
    const channel = FakePeer.last.channels[0];
    channel.deliver({ id: "call", type: "tool_call", call_id: "c1", name: "weather", args: { city: "Lagos" } });
    channel.deliver({ id: "call", type: "tool_call", call_id: "c2", name: "broken", args: {} });
    channel.deliver({ id: "call", type: "tool_call", call_id: "c3", name: "unknown", args: {} });
    await new Promise((resolve) => setTimeout(resolve, 0));
    const results = [...channel.sent].sort((a, b) => a.call_id.localeCompare(b.call_id));
    assert.deepEqual(results, [
      { type: "tool_result", call_id: "c1", result: { city: "Lagos", sky: "clear" } },
      { type: "tool_result", call_id: "c2", result: { error: "Error: no network" } },
    ]);
    call.hangUp();
    assert.deepEqual(channel.sent.at(-1), { type: "voice_abort" });
    assert.equal(FakePeer.last.closed, true);
  });

  test("refusals are typed errors, and nothing is left open", async () => {
    const cases = [
      [403, "voice_door_unavailable", PaidPlanRequiredError, false],
      [429, "voice_call_limit", VoiceCallLimitError, true],
      [401, "invalid_call_token", EngineUnauthorizedError, false],
      [503, "voice_unavailable", VoiceUnavailableError, false],
    ];
    for (const [status, code, kind, retryable] of cases) {
      const refusal = { error: { code, message: "refused", type: "x", param: null } };
      await assert.rejects(
        connectVoice({ url: "http://e", token: "t", audio: audio(), fetch: answering(status, refusal) }),
        (error) => error instanceof kind && error.retryable === retryable && error.status === status,
      );
      assert.equal(FakePeer.last.closed, true);
      assert.equal(FakePeer.last.tracks[0].track.stopped, true);
    }
  });

  test("an engine that refuses the call once connected rejects with its code", async () => {
    engine.onAnswer = (peer) =>
      peer.channels[0].deliver({ id: "call", type: "error", code: "voice_call_limit", message: "full" });
    await assert.rejects(
      connectVoice({ url: "http://e", token: "t", audio: audio(), fetch: answering(200, { sdp: "a" }) }),
      VoiceCallLimitError,
    );
    // A connection that fails says what usually fixes it.
    engine.onAnswer = (peer) => peer.fail();
    await assert.rejects(
      connectVoice({ url: "http://e", token: "t", audio: audio(), fetch: answering(200, { sdp: "a" }) }),
      /TURN server/,
    );
  });

  test("a page's own microphone stream is used and left running", async () => {
    const microphone = new FakeStream();
    const call = await connectVoice({
      url: "http://e",
      token: "t",
      microphone,
      audio: audio(),
      fetch: answering(200, { sdp: "a" }),
    });
    assert.equal(asked, null, "no microphone was asked for");
    call.hangUp();
    assert.equal(microphone.tracks[0].stopped, false);
  });

  test("without WebRTC, or without a token, it says so", async () => {
    await assert.rejects(connectVoice({ url: "http://e", token: "" }), MalformedRequestError);
    delete globalThis.RTCPeerConnection;
    await assert.rejects(connectVoice({ url: "http://e", token: "t" }), /WebRTC/);
  });
});
