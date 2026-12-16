export { Oragon, type OragonOptions } from "./client.js";
export { ChatClient, type ChatStream, type GenerateOptions, type WarningHandler } from "./chat.js";
export { EmbeddingsClient, type EmbeddingOptions } from "./embeddings.js";
export { AudioClient, type AudioInput, type TranscribeOptions } from "./audio.js";
export {
  MICROPHONE,
  VoiceCall,
  connectVoice,
  type VoiceEvent,
  type VoiceEventType,
  type VoiceOptions,
  type VoiceSettings,
  type VoiceToolDefinition,
} from "./voice.js";
export { Decision } from "./decide.js";
export { Capabilities, probe, type ProbeOptions } from "./probe.js";
export { Server, discover, identify, resolve, type DiscoverOptions, type IdentifyOptions } from "./discover.js";
export { FEATURES, Profile, profile, profiles, registerProfile, type Feature, type RawProfile } from "./profiles.js";
export { checkSchema } from "./json.js";
export type { FetchLike } from "./env.js";
export type { InputMessage } from "./wire.js";
export * from "./errors.js";
export type * from "./types.js";

import type { Message } from "./types.js";

/** A system message. */
export const system = (content: string): Message => ({ role: "system", content });
/** A user message. */
export const user = (content: string): Message => ({ role: "user", content });
/** An assistant message. */
export const assistant = (content: string): Message => ({ role: "assistant", content });
/** A tool's result, answering the call with `toolCallId`. */
export const toolResult = (toolCallId: string, content: string): Message => ({
  role: "tool",
  tool_call_id: toolCallId,
  content,
});
