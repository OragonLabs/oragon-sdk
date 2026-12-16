/**
 * Typed failures. Each has a stable `code`, says whether retrying the same
 * request unchanged can succeed (`retryable`), and, when the server said how
 * long to wait, `retryAfter` in seconds. Branch on the class or the code,
 * never on the message: messages are for people and may be reworded.
 */

export interface ErrorOptions {
  code?: string;
  status?: number | null;
  retryAfter?: number | null;
  retryable?: boolean;
  cause?: unknown;
}

/** Base for every failure the SDK raises. */
export class OragonError extends Error {
  /** The code this class stands for. */
  static code = "error";
  /** Whether this kind of failure is worth retrying unchanged. */
  static retryable = false;

  /** A stable code: "overloaded", "rate_limited", "not_running", ... */
  readonly code: string;
  /** Whether retrying the same request, unchanged, can succeed. */
  retryable: boolean;
  /** Seconds to wait before retrying, when the server said; otherwise null. */
  retryAfter: number | null;
  /** The HTTP status, when the failure was an HTTP answer. */
  status: number | null;

  constructor(message: string, options: ErrorOptions = {}) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
    const kind = new.target as typeof OragonError;
    this.name = kind.name;
    this.code = options.code ?? kind.code;
    this.retryable = options.retryable ?? kind.retryable;
    this.retryAfter = options.retryAfter ?? null;
    this.status = options.status ?? null;
  }
}

/**
 * Nothing answered at the server's address: it is not running, it is on
 * another port, or (inside a container) `localhost` is the container rather
 * than the machine; use `host.docker.internal` there. Safe to retry once the
 * server is up.
 */
export class ServerNotRunningError extends OragonError {
  static override code = "not_running";
  static override retryable = true;
}

/**
 * The server is full and did no work on this request. Not a refusal: nothing
 * was started, so retrying is safe. The SDK retries it a few times with
 * backoff (honouring `Retry-After`) before raising this.
 */
export class EngineBusyError extends OragonError {
  static override code = "overloaded";
  static override retryable = true;
}

/**
 * This caller sent more requests than its key allows. Retrying later is
 * safe, but the SDK never waits it out on its own: a limit nobody notices
 * they hit is one they cannot plan for. `retryAfter` says how long to wait.
 */
export class RateLimitedError extends OragonError {
  static override code = "rate_limited";
  static override retryable = true;
}

/** The input does not fit the model's context. Shorten it, or raise the server's context size. */
export class ContextOverflowError extends OragonError {
  static override code = "context_overflow";
}

/** The server has no model by that name. On Ollama the message says how to pull it. */
export class ModelNotFoundError extends OragonError {
  static override code = "model_not_found";
}

/** The server cannot do what this request asks, and no fallback applies. */
export class FeatureUnsupportedError extends OragonError {
  static override code = "unsupported";
}

/**
 * The server failed while handling the request. `retryable` is true for a
 * 5xx answer, where the same request may succeed next time.
 */
export class ServerError extends OragonError {
  static override code = "server_error";
}

/** The server did not answer in time (`timeoutMs`). */
export class EngineTimeoutError extends OragonError {
  static override code = "timeout";
}

/** The server refused the credentials (401 or 403). Check `apiKey`. */
export class EngineUnauthorizedError extends OragonError {
  static override code = "unauthorized";
}

/** The server rejected the request as malformed, or an argument was invalid. */
export class MalformedRequestError extends OragonError {
  static override code = "malformed_request";
}

/**
 * Structured output stopped at its token limit before it was complete.
 * Raise `maxTokens` and ask again.
 */
export class TruncatedError extends OragonError {
  static override code = "truncated";
}

/**
 * The model could not produce JSON that matches the schema, even after one
 * corrective round. `errors` names what failed; `text` is the last reply.
 * Raised instead of returning something half-valid.
 */
export class ExtractionError extends OragonError {
  static override code = "extraction_failed";
  readonly errors: readonly string[];
  readonly text: string;

  constructor(errors: readonly string[], text: string) {
    super(`model reply did not match the schema: ${errors.join("; ")}`);
    this.errors = errors;
    this.text = text;
  }
}

/**
 * The engine has no browser calls: it is the free engine, or its plan does
 * not include voice calls. Not retryable until the plan changes.
 */
export class PaidPlanRequiredError extends OragonError {
  static override code = "paid_plan_required";
}

/**
 * The engine cannot hold a voice call: something a call needs (speech, chat
 * or a voice) is missing on its machine. The message says what.
 */
export class VoiceUnavailableError extends OragonError {
  static override code = "voice_unavailable";
}

/** This month's free voice call minutes are used. Calls already running finish. */
export class VoiceTrialEndedError extends OragonError {
  static override code = "voice_trial_ended";
}

/** The plan's voice call minutes for this month are used. */
export class VoiceAllowanceError extends OragonError {
  static override code = "voice_allowance_used";
}

/**
 * The engine is holding as many voice calls as its plan takes at once.
 * Retry once a call ends.
 */
export class VoiceCallLimitError extends OragonError {
  static override code = "voice_call_limit";
  static override retryable = true;
}
