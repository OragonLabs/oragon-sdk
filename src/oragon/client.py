import httpx
import os
import typing
import warnings

from .utils.base import _get_base_url
from . import _messages
from .config import config
from .environment import OragonEnvironment
from ._core.client_wrapper import AsyncClientWrapper, SyncClientWrapper
from .chat.client import ChatClient, AsyncChatClient
from .local.aio import (
    DEFAULT_WORKERS as _AIO_DEFAULT_WORKERS,
    AsyncLocalChatClient,
    _pool as _aio_pool,
)
from .local.audio import AsyncLocalAudioClient, LocalAudioClient
from .local.client import LocalChatClient
from .local.engine import LocalEngine, default_socket_path
from .voice._call import AsyncLocalVoiceClient, LocalVoiceClient, _NoVoice
from .types.engines import ENGINE_NAMES, Engine, Engines, LOCAL_ENGINES
from .types.local_models import EmbeddingModels, LocalModels
from ._core.api_error import ApiError

# this is used as the default value for optional parameters
OMIT = typing.cast(typing.Any, ...)

class _NoAudio:
    """`client.audio` on the hosted engine, which does not transcribe yet."""

    def __getattr__(self, name: str) -> typing.Any:
        raise ApiError(body="speech to text is available on the local engines only")


HOSTED_UNAVAILABLE = (
    "the hosted engine is not available yet. Run the model on this machine "
    'instead: engine="embedded" for a single app, engine="shared" for several '
    "processes, or serve it over HTTP with `python -m oragon serve`."
)


def _normalize_engine(engine: str) -> Engines:
    """Check the name and accept the pre-rename one, steering callers on.

    "local" never said what distinguished this engine: the shared engine is
    just as local to the machine. "embedded" names the property that matters:
    the engine lives inside this process and belongs to it alone.

    Anything else fails here rather than deeper in, because a misspelled
    engine is a typo in one word and the message that says so should arrive
    before the client has half-built anything. `Engines` catches the same
    mistake at type-check time; this is for callers who are not checked, or
    who assemble the name at runtime.
    """
    if engine == "local":
        warnings.warn(
            'engine="local" is deprecated; use engine="embedded" instead',
            DeprecationWarning,
            stacklevel=3,
        )
        return Engine.EMBEDDED
    if engine not in ENGINE_NAMES:
        raise ApiError(
            body=f"Unknown engine {engine!r}; expected 'hosted', 'embedded' or 'shared'"
        )
    if engine == Engine.HOSTED and os.environ.get("ORAGON_ALLOW_HOSTED") != "1":
        # Refused at construction rather than at the first generate(): the
        # caller learns on the line where they chose the engine, and no API
        # key travels to an endpoint that cannot serve it. The hosted service
        # is not available yet; ORAGON_ALLOW_HOSTED=1 lifts this check for
        # testing against a development server.
        raise ApiError(body=HOSTED_UNAVAILABLE)
    return typing.cast(Engines, engine)


def _build_local_engine(
    *,
    engine: Engines,
    model: typing.Optional[LocalModels],
    gpu_server: typing.Optional[str],
    reproducible: bool,
    answer_cache: typing.Optional[str],
    answer_cache_entries: typing.Optional[int],
    answer_cache_memory: typing.Optional[int],
    answer_cache_ttl: typing.Optional[float],
    kv_pool: typing.Optional[typing.Union[int, str]],
    kv_type: typing.Optional[str],
    ubatch: typing.Optional[int],
    n_ctx: int,
    slots: typing.Optional[int],
    max_queue: typing.Optional[int],
    max_queue_wait: typing.Optional[float],
    gpu_memory_warn: typing.Optional[float],
    gpu_memory_refuse: typing.Optional[float],
    threads: typing.Optional[int],
    threads_batch: typing.Optional[int],
    numa: typing.Optional[str],
    verbose: bool,
    cpu: bool,
    cpu_fallback: bool,
    timeout: typing.Optional[float],
    heartbeat: float,
    unresponsive_after: float,
    endpoint: typing.Optional[str],
    token: typing.Optional[str],
    socket_path: typing.Optional[str],
    autostart: bool,
    idle_timeout: float,
    draft_model: typing.Optional[LocalModels],
    draft_tokens: typing.Optional[int],
    draft_p_min: typing.Optional[float],
    draft_max_batch: typing.Optional[int],
    draft_force: bool,
    warm_prompt: typing.Optional[typing.Union[str, typing.Sequence[str]]],
    state_cache_gb: typing.Optional[float],
    embed_model: typing.Optional[EmbeddingModels],
    license_key: typing.Optional[str] = None,
    device_token: typing.Any = None,
    role: str = "both",
) -> LocalEngine:
    """One place the sync and async entry points build their engine, so the
    two construct identically by construction."""
    # `role` is "both" (one engine for chat and speech), or one part of the
    # split `_build_local_engines` makes: "chat", "speech" or "voice" (chat
    # and speech in one engine, as a voice call needs both). A speech engine
    # never loads anything chat needs, so the chat-side options stay off it.
    if role == "speech":
        draft_model = embed_model = warm_prompt = None
    # Deliberately no api_key check: an offline engine that demands a
    # credential to construct would not be offline. The model process is
    # started lazily on the first generate() call.
    #
    # `timeout` means the same thing on both engines (give up after this
    # many seconds), but locally it is enforced against a liveness probe
    # rather than a socket, so a long generation is never mistaken for a
    # hang. It defaults to None because on-device work has no billing
    # clock and a large model on a cold cache is legitimately slow.
    return LocalEngine(
        model=model,
        # `host:port` of a model server that already holds the weights: the
        # GPU backend. The engine still runs in front of it, so everything a
        # caller can observe (typed errors, admission, schema checks,
        # licensing, the ledger) is unchanged.
        gpu_server=gpu_server,
        # Reproducible mode: an answer never depends on what was asked before
        # it, and the engine says in its greeting that the mode is on. Pair
        # it with temperature 0 and a fixed seed for a result a reviewer can
        # run again.
        reproducible=reproducible,
        # The answer cache: "auto" answers a question this engine has already
        # answered without generating it again, and only when it is certain;
        # anything less is generated as usual, so an uncertain question costs
        # nothing but the lookup. Off unless asked for: a cache is a promise
        # about how stale an answer may be, and only the caller knows what
        # their data allows. Nothing sampled without a seed, nothing using
        # tools is ever stored.
        answer_cache=answer_cache,
        # How much it may keep: a number of answers, and the memory those
        # answers may take. Both apply, and whichever is reached first drops
        # the oldest. A count alone is not a bound on memory, since the same
        # number of answers is a few megabytes of one-liners or hundreds of
        # megabytes of long ones. `answer_cache_ttl` is the one that governs
        # correctness: how long an answer may be served before the world has
        # moved on.
        answer_cache_entries=answer_cache_entries,
        answer_cache_memory=answer_cache_memory,
        answer_cache_ttl=answer_cache_ttl,
        # The cache pool in tokens. Default: n_ctx per lane. Lanes sharing a
        # prefix alias its cells, so a smaller pool fits the same lanes when
        # prompts share their head; admission reserves room per request and
        # queues what does not fit, so nothing is ever cut mid-answer.
        kv_pool=kv_pool,
        # Cache precision: None (f16, the default), "q8_0" or "q4_0". A
        # narrower cache holds more tokens in the same memory and changes
        # the numbers slightly, so it is never the default; measure accuracy
        # on your own workload before adopting it.
        kv_type=kv_type,
        # Prompt micro-batch size. Smaller shrinks the compute buffers at
        # some prefill speed and changes no answers; unset, the engine
        # derives it from this machine's measured roofline.
        ubatch=ubatch,
        n_ctx=n_ctx,
        # How many requests may generate at once. Defaults to 4 for a private
        # (embedded) engine; a shared daemon keeps its own default unless a
        # count is named here. Each lane holds its own n_ctx of context, so
        # memory scales with it; pass slots=1 to run lean.
        slots=slots,
        max_queue=max_queue,
        max_queue_wait=max_queue_wait,
        gpu_memory_warn=gpu_memory_warn,
        gpu_memory_refuse=gpu_memory_refuse,
        threads=threads,
        threads_batch=threads_batch,
        numa=numa,
        verbose=verbose,
        cpu=cpu,
        # An engine that crashed or stopped answering on the GPU is started
        # again on the CPU, and stays there for this client. Never for a
        # decline: those are the engine keeping its promise, not failing.
        cpu_fallback=cpu_fallback,
        timeout=timeout,
        heartbeat=heartbeat,
        unresponsive_after=unresponsive_after,
        # "shared" attaches to an engine that already holds the model;
        # `model=` then describes what that engine was started with
        # rather than anything this process will load. The path is
        # normally left alone (both sides derive the same default)
        # and is here for pointing at a second engine on one machine.
        # The path carries the model name, so two models can be resident
        # at once without fighting over one well-known socket.
        # `endpoint` is where the engine is: a socket path for one on
        # this machine, or tcp://host:port for one on another. Left
        # unset, both sides derive the same local default.
        socket_path=(
            endpoint or socket_path or config.socket or default_socket_path(model)
        )
        if engine == Engine.SHARED
        else None,
        token=token,
        autostart=autostart,
        idle_timeout=idle_timeout,
        # A smaller same-family model that drafts tokens for the main one to
        # verify (speculative decoding). Answers are the main model's either
        # way; a good draft only makes them arrive faster. Costs the draft's
        # weights and cache in memory, so it stays off unless asked for.
        draft_model=draft_model,
        draft_tokens=draft_tokens,
        draft_p_min=draft_p_min,
        draft_max_batch=draft_max_batch,
        draft_force=draft_force,
        warm_prompt=warm_prompt,
        # Disk budget, in GB, for computed prompt state the engine keeps
        # across restarts (warm prompts, and conversations named with
        # `session=`). None keeps the engine default; 0 turns the disk tier
        # off. See docs/reference/local-engine.md.
        state_cache_gb=state_cache_gb,
        # The embedding model that makes retrieval semantic rather than
        # word-matching (oragon.rag). Unset, the engine uses one already
        # installed; naming one here is how a caller requires it, and how a
        # missing one becomes a clear failure instead of quietly worse
        # answers.
        embed_model=embed_model,
        speech_only=role == "speech",
        speech=role != "chat",
        defer_default_model=role in ("chat", "voice"),
        # The Oragon key this client runs on, given in code as an API key is.
        # Both engines of a split client use it, and the same licence folder.
        license_key=license_key,
        device_token=device_token,
    )


def _build_local_engines(**options: typing.Any) -> typing.Tuple[LocalEngine, LocalEngine, LocalEngine]:
    """The engines chat, speech and voice calls run on: one engine for all
    three when a chat model was named."""
    # Naming a model (here, or as $ORAGON_MODEL) says chat is wanted: one
    # engine loads it at start and serves speech beside it, as always. Naming
    # none, on an embedded engine, means audio must not cost a chat model:
    # speech gets an engine of its own with no chat model in it, and chat gets
    # one that fetches and loads the default model on the first chat call.
    # Both start on first use, so a client that only transcribes never
    # downloads or loads a chat model, and one that does both keeps its live
    # sessions running while chat comes up in the other process.
    apart = (
        options["engine"] == Engine.EMBEDDED
        and options["model"] is None
        and not config.model
        and not (options["gpu_server"] or config.gpu_server)
    )
    if not apart:
        engine = _build_local_engine(**options)
        return engine, engine, engine
    # A voice call needs chat and speech in one engine, so apart, it gets an
    # engine of its own, started only when a call is opened.
    return (
        _build_local_engine(**options, role="chat"),
        _build_local_engine(**options, role="speech"),
        _build_local_engine(**options, role="voice"),
    )


def _running(chat: LocalEngine, speech: LocalEngine) -> LocalEngine:
    """The engine to probe: speech's when only it is running, so a health
    check on a client that only transcribes never starts a chat model."""
    return speech if speech is not chat and speech._connected() and not chat._connected() else chat


def _fell_back_to_cpu(*engines: typing.Optional[LocalEngine]) -> bool:
    """Whether either engine of a client moved to the CPU after failing on
    the GPU."""
    return any(engine is not None and engine.fell_back_to_cpu for engine in engines)


#: Settings in Oragon's own words, and the names they replace. The old names
#: keep working for one release, with a DeprecationWarning that names the new
#: one, so existing code moves on its own schedule.
_RENAMED = (
    ("lanes", "slots"),
    ("context_size", "n_ctx"),
    ("shared_cache", "kv_pool"),
    ("cache_precision", "kv_type"),
)

#: `cache_precision` presets and the values the engine takes.
CACHE_PRECISIONS = {"full": None, "half": "q8_0", "quarter": "q4_0"}


def _renamed(values: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """The engine's settings from the caller's, new names first."""
    out = {}
    for new, old in _RENAMED:
        if values.get(old) is not None:
            if values.get(new) is not None and values[new] != values[old]:
                raise ApiError(body=f"pass {new}= or {old}=, not both ({old} is the old name)")
            warnings.warn(f"{old}= is renamed {new}=; the old name goes in a future release", DeprecationWarning, stacklevel=4)
            out[old] = values[old]
        else:
            out[old] = values.get(new)
    precision = out["kv_type"]
    if precision is not None and precision in CACHE_PRECISIONS:
        out["kv_type"] = CACHE_PRECISIONS[precision]
    elif precision is not None and precision not in CACHE_PRECISIONS.values():
        raise ApiError(body=f"cache_precision={precision!r} is not one of: full, half, quarter")
    if out["n_ctx"] is None:
        out["n_ctx"] = 4096
    return out


class _DefaultEngine(str):
    """The engine a caller gets by naming none: "embedded", told apart from
    an explicit `engine="embedded"` so ORAGON_SERVER_URL can apply."""


_ENGINE_NOT_GIVEN = typing.cast(Engines, _DefaultEngine(Engine.EMBEDDED))
#: A model server for clients that name neither `base_url` nor `engine`.
#: Not ORAGON_BASE_URL, which addresses the hosted engine.
SERVER_URL_ENV = "ORAGON_SERVER_URL"


def _server_from_env(base_url: typing.Optional[str], engine: typing.Any) -> typing.Tuple[typing.Optional[str], typing.Any]:
    """(base_url, engine) once ORAGON_SERVER_URL has had its say.

    The variable points a client at any OpenAI-compatible server (or "auto")
    without a code change, as `base_url=` would. It applies only when the
    caller passed no `base_url` and no `engine`: anything the code says wins.
    """
    if engine is not _ENGINE_NOT_GIVEN:
        return base_url, engine
    if base_url is None:
        named = os.environ.get(SERVER_URL_ENV, "").strip()
        if named:
            return named, Engine.EMBEDDED
    return base_url, Engine.EMBEDDED


def _remote_parts(
    *,
    base_url: str,
    model: typing.Any,
    api_key: typing.Any,
    timeout: typing.Optional[float],
    max_concurrency: typing.Optional[int],
    httpx_client: typing.Any,
    fallback_urls: typing.Optional[typing.Sequence[str]] = None,
) -> typing.Any:
    """The transport and chat client for a client built with `base_url=`.

    No engine, no licence, no check-in and no Oragon message fetch: a client
    pointed at someone else's server talks to that server and nothing else.
    """
    from .remote import RemoteChatClient, Transport

    if callable(api_key):
        api_key = api_key()
    options: typing.Dict[str, typing.Any] = {
        "api_key": api_key,
        "timeout": timeout,
        "max_concurrency": max_concurrency,
        "httpx_client": httpx_client if isinstance(httpx_client, httpx.Client) else None,
    }
    fallbacks = _fallback_list(fallback_urls)
    if fallbacks:
        from .remote._fallback import FallbackTransport

        transport: typing.Any = FallbackTransport(base_url, fallbacks, **options)
    else:
        transport = Transport(base_url, **options)
    return transport, RemoteChatClient(transport, model=str(model) if model else None)


def _fallback_list(fallback_urls: typing.Any) -> typing.List[str]:
    """`fallback_urls=` as a list of addresses, checked."""
    if fallback_urls is None:
        return []
    if isinstance(fallback_urls, str):
        fallback_urls = [fallback_urls]
    try:
        urls = list(fallback_urls)
    except TypeError:
        raise ApiError(body="fallback_urls takes a list of server addresses") from None
    if not all(isinstance(url, str) and url.strip() for url in urls):
        raise ApiError(body="fallback_urls takes a list of server addresses, each a non-empty string")
    return [url.strip() for url in urls]


def _engine_capabilities() -> typing.Any:
    from .runtimes import Capabilities

    return Capabilities(
        runtime="oragon", model=None, tools=True, tool_choice=True, json_schema=True,
        json_object=True, transcription=True, embeddings=True, rerank=False,
        enforced_schema=True, bounded_queue=True,
    )


class Oragon:
    """Entry point for hosted and on-device inference.

    Three engines, all with the same `client.chat.generate(...)` returning the
    same `ChatCompletionResponse`:

    - `"embedded"` (the default) loads the model into a process this client
      owns. No network, no API key. Simplest, and the right choice for a
      script or a single app. (`"local"` is a deprecated alias for it.)
    - `"hosted"` calls the Oragon API over HTTPS. **Not available yet**:
      there is no service behind it, so asking for it raises here rather
      than returning something that is not an answer.
    - `"shared"` uses one engine per model per machine, so several processes
      work from one copy of the weights. Four workers on `"embedded"` means
      four copies of the model in memory; on `"shared"` it means one. It is
      part of the paid plans: without a paid plan's licence on the machine,
      starting one raises `PaidPlanRequiredError`.

    `"shared"` starts the engine itself if none is running (once, however many
    processes ask at the same moment), and that engine exits after 15 idle
    minutes so nothing it started outlives its usefulness. Pass
    `autostart=False` where a service manager owns the engine, and
    `idle_timeout=0` to keep it resident.

    On-device engines also take `draft_model=`: a smaller model of the same
    family (say, qwen2.5-0.5b next to qwen2.5-1.5b) that drafts tokens for the
    main model to verify. Every token that reaches you is sampled from the main
    model's own distribution either way; a good draft only makes the answer
    arrive sooner, most visibly on CPU and for structured output. It costs the
    draft's memory, so it is off by default, and the engine measures this
    machine at startup and declines to draft where it would not pay. Pass
    `draft_force=True` to draft anyway, if you have measured your own workload
    and disagree.

    On-device engines serve several requests at once. A private (`"embedded"`)
    engine runs up to 16 lanes by default, as many as the model's memory
    allows on this machine; `lanes=` changes that. Up to 16 lanes are free;
    more than 16 needs a paid plan, and asking for more than your plan
    serves raises `LaneLimitError` before the engine starts. Each lane holds
    its own `context_size` tokens of context, so memory scales with it; pass
    `lanes=1` to run lean. For `"shared"`, the lane count belongs to whoever
    started the daemon; `lanes=` only applies when this process autostarts it.

    Settings use Oragon's own names. The earlier names still work for one
    release and warn: `slots` is now `lanes`, `n_ctx` is `context_size`,
    `kv_pool` is `shared_cache`, and `kv_type` is `cache_precision`
    ("full", "half" or "quarter").

    On-device engines also turn speech into text: `client.audio.transcribe(
    "note.opus")` for a recording, and `client.audio.live()` for audio as it is
    captured. The speech model is fetched on first use. A client that names no
    chat model never downloads or loads one for audio; the default chat model
    comes only with the first chat call, in a process of its own, so live
    sessions carry on undisturbed. Name a model and one engine serves both.

    `client.voice.open()` opens a voice call with an agent that listens and
    answers out loud (`oragon.voice`).

    If the on-device engine crashes or stops answering on the GPU, the next
    call starts it on the CPU, where it stays for this client:
    `client.fell_back_to_cpu` says so, and `cpu_fallback=False` keeps the GPU.
    A busy engine declining work is not a failure and never moves it.

    `license_key=` gives the client your Oragon key in code, as you would an
    API key: read it from wherever your application keeps its settings. Every
    machine the application runs on then uses that key and its plan, with
    nothing activated on it. The key is used for this client only, ahead of
    `ORAGON_LICENSE_KEY` and of a machine activated with
    `python -m oragon activate`. It is sent only to Oragon's licence server,
    over HTTPS, never written to disk, never given to the engine process and
    never shown in a log or `repr()`. The licence fetched with it is kept in
    a folder of its own, apart from the machine's and any other key's. For an
    engine this client starts (not `"shared"`).

    `device_token=` is for an application that ships to its users: its own
    backend keeps the key and asks Oragon for a short-lived token for each
    machine (`POST /v1/device-tokens`), so the key never reaches a user's
    machine. Usage counts to the account as with the key. Give one token, or a
    function returning the server's answer (`{"token": ..., "expires_at":
    ...}`) or a `(token, expires_at)` pair; the SDK calls it whenever it needs
    a token that is not within a minute of expiring, from whatever thread
    needs it. Handled as the key is, and not with `license_key=`.

    `base_url=` points the client at any server that speaks the OpenAI API
    instead of Oragon's engine: Ollama, vLLM, LM Studio, a cloud API.
    `base_url="auto"` finds one running on this machine. Nothing is
    downloaded and nothing is sent to Oragon. The same calls work, with the
    same typed errors; `client.capabilities` says what that server cannot
    do that the engine does (turning away work it cannot start in time,
    live speech, and enforced output where the server takes no JSON schema).

    `fallback_urls=` (off by default) lists servers to use, in order, when
    the `base_url` server is not running, stays busy after retries, or fails
    with a server error. A request the server refused as invalid is never
    sent elsewhere. Every switch is logged as a warning, and `client.server`
    is the server that answered last. Give servers that hold the same models.

    Set `ORAGON_SERVER_URL` (an address, or "auto") to do the same without
    a code change: a client built with neither `base_url=` nor `engine=`
    then uses that server. Code that names either is never redirected.
    """

    def __init__(
        self,
        *,
        base_url: typing.Optional[str] = None,
        engine: Engines = _ENGINE_NOT_GIVEN,
        environment: OragonEnvironment = OragonEnvironment.DEFAULT_SERVER,
        api_key: typing.Optional[typing.Union[str, typing.Callable[[], str]]] = None,
        model: typing.Optional[LocalModels] = None,
        gpu_server: typing.Optional[str] = None,
        reproducible: bool = False,
        answer_cache: typing.Optional[str] = None,
        answer_cache_entries: typing.Optional[int] = None,
        answer_cache_memory: typing.Optional[int] = None,
        answer_cache_ttl: typing.Optional[float] = None,
        kv_pool: typing.Optional[typing.Union[int, str]] = None,
        kv_type: typing.Optional[str] = None,
        ubatch: typing.Optional[int] = None,
        n_ctx: typing.Optional[int] = None,
        slots: typing.Optional[int] = None,
        max_queue: typing.Optional[int] = None,
        max_queue_wait: typing.Optional[float] = None,
        gpu_memory_warn: typing.Optional[float] = None,
        gpu_memory_refuse: typing.Optional[float] = None,
        threads: typing.Optional[int] = None,
        threads_batch: typing.Optional[int] = None,
        numa: typing.Optional[str] = None,
        verbose: bool = False,
        cpu: bool = False,
        cpu_fallback: bool = True,
        timeout: typing.Optional[float] = None,
        heartbeat: float = 30.0,
        unresponsive_after: float = 10.0,
        endpoint: typing.Optional[str] = None,
        token: typing.Optional[str] = None,
        socket_path: typing.Optional[str] = None,
        autostart: bool = True,
        idle_timeout: float = 900.0,
        draft_model: typing.Optional[LocalModels] = None,
        draft_tokens: typing.Optional[int] = None,
        draft_p_min: typing.Optional[float] = None,
        draft_max_batch: typing.Optional[int] = None,
        draft_force: bool = False,
        warm_prompt: typing.Optional[typing.Union[str, typing.Sequence[str]]] = None,
        state_cache_gb: typing.Optional[float] = None,
        embed_model: typing.Optional[EmbeddingModels] = None,
        license_key: typing.Optional[str] = None,
        device_token: typing.Any = None,
        follow_redirects: typing.Optional[bool] = True,
        httpx_client: typing.Optional[httpx.Client] = None,
        max_concurrency: typing.Optional[int] = None,
        lanes: typing.Optional[int] = None,
        context_size: typing.Optional[int] = None,
        shared_cache: typing.Optional[typing.Union[int, str]] = None,
        cache_precision: typing.Optional[str] = None,
        fallback_urls: typing.Optional[typing.Sequence[str]] = None,
    ):
        base_url, engine = _server_from_env(base_url, engine)
        if fallback_urls is not None and base_url is None:
            raise ApiError(body="fallback_urls needs base_url: it lists servers to use when that one fails")
        if base_url is not None:
            self.engine = "remote"
            self._local_engine = self._speech_engine = self._voice_engine = None
            self.voice = _NoVoice()
            self._transport, self.chat = _remote_parts(
                base_url=base_url, model=model, api_key=api_key, timeout=timeout,
                max_concurrency=max_concurrency, httpx_client=httpx_client, fallback_urls=fallback_urls,
            )
            from .remote.audio import RemoteAudioClient
            from .remote.embeddings import RemoteEmbeddingsClient

            from .remote.responses import RemoteResponsesClient

            self.audio = RemoteAudioClient(self._transport, model=None)
            self.embeddings = RemoteEmbeddingsClient(self._transport)
            self.responses = RemoteResponsesClient(self._transport, self.chat)
            return
        self._transport = None
        engine = _normalize_engine(engine)
        self.engine = engine
        _engine_settings = _renamed({"lanes": lanes, "slots": slots, "context_size": context_size, "n_ctx": n_ctx,
                                         "shared_cache": shared_cache, "kv_pool": kv_pool,
                                         "cache_precision": cache_precision, "kv_type": kv_type})
        slots, n_ctx = _engine_settings["slots"], _engine_settings["n_ctx"]
        kv_pool, kv_type = _engine_settings["kv_pool"], _engine_settings["kv_type"]
        _messages.start()

        if engine in LOCAL_ENGINES:
            self._local_engine, self._speech_engine, self._voice_engine = _build_local_engines(
                engine=engine,
                model=model,
                gpu_server=gpu_server,
                reproducible=reproducible,
                answer_cache=answer_cache,
                answer_cache_entries=answer_cache_entries,
                answer_cache_memory=answer_cache_memory,
                answer_cache_ttl=answer_cache_ttl,
                kv_pool=kv_pool,
                kv_type=kv_type,
                ubatch=ubatch,
                n_ctx=n_ctx,
                slots=slots,
                max_queue=max_queue,
                max_queue_wait=max_queue_wait,
                gpu_memory_warn=gpu_memory_warn,
                gpu_memory_refuse=gpu_memory_refuse,
                threads=threads,
                threads_batch=threads_batch,
                numa=numa,
                verbose=verbose,
                cpu=cpu,
                cpu_fallback=cpu_fallback,
                timeout=timeout,
                heartbeat=heartbeat,
                unresponsive_after=unresponsive_after,
                endpoint=endpoint,
                token=token,
                socket_path=socket_path,
                autostart=autostart,
                idle_timeout=idle_timeout,
                draft_model=draft_model,
                draft_tokens=draft_tokens,
                draft_p_min=draft_p_min,
                draft_max_batch=draft_max_batch,
                draft_force=draft_force,
                warm_prompt=warm_prompt,
                state_cache_gb=state_cache_gb,
                embed_model=embed_model,
                license_key=license_key,
                device_token=device_token,
            )
            self.chat = LocalChatClient(self._local_engine)
            self.audio = LocalAudioClient(self._speech_engine)
            self.voice = LocalVoiceClient(self._voice_engine)
            from .local.embeddings import LocalEmbeddingsClient

            self.embeddings = LocalEmbeddingsClient(self._local_engine)
            return

        self._local_engine = None
        self._speech_engine = None
        self._voice_engine = None
        self.voice = _NoVoice()
        _defaulted_timeout = timeout if timeout is not None else 60 if httpx_client is None else None

        # Resolved here rather than as a default argument so the environment is
        # read at construction time, not at import time.
        api_key = api_key if api_key is not None else config.api_key
        if api_key is None:
            raise ApiError(
                body="The client must be instantiated by either passing in api_key or setting ORAGON_API_KEY"
            )
        self._client_wrapper = SyncClientWrapper(
            base_url=_get_base_url(base_url=config.base_url, environment=environment),
            # authorization=authorization,
            api_key=api_key,
            httpx_client=httpx_client
            if httpx_client is not None
            else httpx.Client(timeout=_defaulted_timeout, follow_redirects=follow_redirects)
            if follow_redirects is not None
            else httpx.Client(timeout=_defaulted_timeout),
            timeout=_defaulted_timeout
        )
        self.chat = ChatClient(client_wrapper=self._client_wrapper, model=model or config.model)
        self.audio = _NoAudio()

    def ping(self, timeout: typing.Optional[float] = None) -> float:
        """Round-trip a liveness probe, returning the round trip in seconds.

        Answered between tokens, so it reports on a busy engine as readily as an
        idle one, which is what makes it usable as a health check.
        """
        if self._transport is not None:
            import time as _time

            started = _time.monotonic()
            self._transport.get_json("/models")
            return _time.monotonic() - started
        if self._local_engine is None:
            raise ApiError(body="ping is only available on the local engine")
        return _running(self._local_engine, self._speech_engine).ping(timeout)

    @property
    def capabilities(self) -> typing.Any:
        """What this client's backend can do, as a `Capabilities`.

        On Oragon's engine, everything the SDK offers. On another server,
        what that server and model report, with `lacks()` saying in plain
        words what it cannot guarantee."""
        if self._transport is not None:
            return self.chat.capabilities()
        return _engine_capabilities()

    @property
    def server(self) -> typing.Any:
        """The server a `base_url=` client talks to (found on first use), or
        None on Oragon's engine."""
        return self._transport.server if self._transport is not None else None

    def stats(self, timeout: typing.Optional[float] = None) -> typing.Dict[str, typing.Any]:
        """Load figures from the engine: slots busy, queue depth, queue limit.

        The numbers an autoscaler, load balancer, or dashboard branches on.
        Also `prompt_tokens_total` and `cached_tokens_total` since the engine
        started: their ratio is how much prompt reuse this deployment is
        actually getting. Requires the engine's auth token over TCP: load
        figures are not public.

        `queued_bytes` and `queue_bytes_limit` are the other half of the queue
        picture: how much caller text is waiting for a lane, and how much this
        machine will hold before it declines the next one. Depth cannot say it:
        a thousand one-line prompts and twenty documents are the same depth and
        nothing like the same memory. `queue_bytes_limit` is `None` where the
        machine would not report its free memory, which is not the same as no
        waiting room.
        """
        if self._local_engine is None:
            raise ApiError(body="stats is only available on the local engine")
        return _running(self._local_engine, self._speech_engine).stats(timeout)

    @property
    def fell_back_to_cpu(self) -> bool:
        """True once the on-device engine failed on the GPU (it crashed or
        stopped answering) and was started again on the CPU, where it stays
        for this client. Off with `cpu_fallback=False`."""
        return _fell_back_to_cpu(self._local_engine, self._speech_engine, self._voice_engine)

    def close(self) -> None:
        """Shut down the local model process, or close the connection to the
        server a `base_url=` client uses."""
        if getattr(self, "_transport", None) is not None:
            self._transport.close()
        for engine in {id(e): e for e in (self._local_engine, self._speech_engine, self._voice_engine)
                       if e is not None}.values():
            engine.close()

    def __enter__(self) -> "Oragon":
        return self

    def __exit__(self, *exc: typing.Any) -> None:
        self.close()


class AsyncOragon:
    """`Oragon` for asyncio applications: the same three engines, the
    same arguments, and `await client.chat.generate(...)`.

    Hosted requests are natively async over `httpx.AsyncClient`. The embedded
    and shared engines run their blocking pipe I/O in worker threads, which
    is all they need: the engine batches concurrent requests, so tasks
    genuinely overlap:

        client = AsyncOragon(engine="embedded", model=LocalModel.QWEN2_5_1_5B)
        results = await asyncio.gather(*(
            client.chat.generate(model=..., messages=m) for m in batches
        ))

    Use it as an async context manager, or call `aclose()` when done.
    """

    def __init__(
        self,
        *,
        base_url: typing.Optional[str] = None,
        engine: Engines = _ENGINE_NOT_GIVEN,
        environment: OragonEnvironment = OragonEnvironment.DEFAULT_SERVER,
        api_key: typing.Optional[typing.Union[str, typing.Callable[[], str]]] = None,
        model: typing.Optional[LocalModels] = None,
        gpu_server: typing.Optional[str] = None,
        reproducible: bool = False,
        answer_cache: typing.Optional[str] = None,
        answer_cache_entries: typing.Optional[int] = None,
        answer_cache_memory: typing.Optional[int] = None,
        answer_cache_ttl: typing.Optional[float] = None,
        kv_pool: typing.Optional[typing.Union[int, str]] = None,
        kv_type: typing.Optional[str] = None,
        ubatch: typing.Optional[int] = None,
        n_ctx: typing.Optional[int] = None,
        slots: typing.Optional[int] = None,
        max_queue: typing.Optional[int] = None,
        max_queue_wait: typing.Optional[float] = None,
        gpu_memory_warn: typing.Optional[float] = None,
        gpu_memory_refuse: typing.Optional[float] = None,
        threads: typing.Optional[int] = None,
        threads_batch: typing.Optional[int] = None,
        numa: typing.Optional[str] = None,
        verbose: bool = False,
        cpu: bool = False,
        cpu_fallback: bool = True,
        timeout: typing.Optional[float] = None,
        heartbeat: float = 30.0,
        unresponsive_after: float = 10.0,
        endpoint: typing.Optional[str] = None,
        token: typing.Optional[str] = None,
        socket_path: typing.Optional[str] = None,
        autostart: bool = True,
        max_concurrency: typing.Optional[int] = None,
        idle_timeout: float = 900.0,
        draft_model: typing.Optional[LocalModels] = None,
        draft_tokens: typing.Optional[int] = None,
        draft_p_min: typing.Optional[float] = None,
        draft_max_batch: typing.Optional[int] = None,
        draft_force: bool = False,
        warm_prompt: typing.Optional[typing.Union[str, typing.Sequence[str]]] = None,
        state_cache_gb: typing.Optional[float] = None,
        embed_model: typing.Optional[EmbeddingModels] = None,
        license_key: typing.Optional[str] = None,
        device_token: typing.Any = None,
        follow_redirects: typing.Optional[bool] = True,
        httpx_client: typing.Optional[httpx.AsyncClient] = None,
        lanes: typing.Optional[int] = None,
        context_size: typing.Optional[int] = None,
        shared_cache: typing.Optional[typing.Union[int, str]] = None,
        cache_precision: typing.Optional[str] = None,
        fallback_urls: typing.Optional[typing.Sequence[str]] = None,
    ):
        base_url, engine = _server_from_env(base_url, engine)
        if fallback_urls is not None and base_url is None:
            raise ApiError(body="fallback_urls needs base_url: it lists servers to use when that one fails")
        if base_url is not None:
            self.engine = "remote"
            self._local_engine = self._speech_engine = self._voice_engine = None
            self.voice = _NoVoice()
            self._httpx = None
            self._transport, sync_chat = _remote_parts(
                base_url=base_url, model=model, api_key=api_key, timeout=timeout,
                max_concurrency=max_concurrency, httpx_client=None, fallback_urls=fallback_urls,
            )
            from .remote.audio import RemoteAudioClient
            from .remote.embeddings import RemoteEmbeddingsClient

            self._pool = _aio_pool(max_concurrency)
            self._sync_chat = sync_chat
            self.chat = AsyncLocalChatClient(sync_chat, executor=self._pool)
            from .remote.responses import AsyncRemoteResponsesClient, RemoteResponsesClient

            self.audio = AsyncLocalAudioClient(RemoteAudioClient(self._transport, model=None), executor=self._pool)
            self.embeddings = RemoteEmbeddingsClient(self._transport)
            self.responses = AsyncRemoteResponsesClient(
                RemoteResponsesClient(self._transport, sync_chat), executor=self._pool
            )
            return
        self._transport = None
        engine = _normalize_engine(engine)
        self.engine = engine
        _engine_settings = _renamed({"lanes": lanes, "slots": slots, "context_size": context_size, "n_ctx": n_ctx,
                                         "shared_cache": shared_cache, "kv_pool": kv_pool,
                                         "cache_precision": cache_precision, "kv_type": kv_type})
        slots, n_ctx = _engine_settings["slots"], _engine_settings["n_ctx"]
        kv_pool, kv_type = _engine_settings["kv_pool"], _engine_settings["kv_type"]
        _messages.start()

        if engine in LOCAL_ENGINES:
            self._local_engine, self._speech_engine, self._voice_engine = _build_local_engines(
                engine=engine,
                model=model,
                gpu_server=gpu_server,
                reproducible=reproducible,
                answer_cache=answer_cache,
                answer_cache_entries=answer_cache_entries,
                answer_cache_memory=answer_cache_memory,
                answer_cache_ttl=answer_cache_ttl,
                kv_pool=kv_pool,
                kv_type=kv_type,
                ubatch=ubatch,
                n_ctx=n_ctx,
                slots=slots,
                max_queue=max_queue,
                max_queue_wait=max_queue_wait,
                gpu_memory_warn=gpu_memory_warn,
                gpu_memory_refuse=gpu_memory_refuse,
                threads=threads,
                threads_batch=threads_batch,
                numa=numa,
                verbose=verbose,
                cpu=cpu,
                cpu_fallback=cpu_fallback,
                timeout=timeout,
                heartbeat=heartbeat,
                unresponsive_after=unresponsive_after,
                endpoint=endpoint,
                token=token,
                socket_path=socket_path,
                autostart=autostart,
                idle_timeout=idle_timeout,
                draft_model=draft_model,
                draft_tokens=draft_tokens,
                draft_p_min=draft_p_min,
                draft_max_batch=draft_max_batch,
                draft_force=draft_force,
                warm_prompt=warm_prompt,
                state_cache_gb=state_cache_gb,
                embed_model=embed_model,
                license_key=license_key,
                device_token=device_token,
            )
            self._httpx = None
            # This client's own threads, never the loop's shared default pool:
            # that one is `min(32, cpu_count + 4)` and is contended by every
            # other library in the process, which made the SDK's real ceiling
            # an accident rather than a setting. Sized to clear the engine's
            # admission capacity (lanes plus the queue behind them) so a
            # single client can actually fill the queue it is talking to.
            self._pool = _aio_pool(
                max_concurrency
                if max_concurrency is not None
                else (slots + 64 if slots else None)
            )
            self.chat = AsyncLocalChatClient(
                LocalChatClient(self._local_engine), executor=self._pool
            )
            self.audio = AsyncLocalAudioClient(
                LocalAudioClient(self._speech_engine), executor=self._pool
            )
            self.voice = AsyncLocalVoiceClient(LocalVoiceClient(self._voice_engine), executor=self._pool)
            from .local.embeddings import LocalEmbeddingsClient

            self.embeddings = LocalEmbeddingsClient(self._local_engine)
            return

        self._local_engine = None
        self._speech_engine = None
        self._voice_engine = None
        self.voice = _NoVoice()
        _defaulted_timeout = timeout if timeout is not None else 60 if httpx_client is None else None

        api_key = api_key if api_key is not None else config.api_key
        if api_key is None:
            raise ApiError(
                body="The client must be instantiated by either passing in api_key or setting ORAGON_API_KEY"
            )
        self._pool = None
        # httpx defaults to 100 connections and 20 kept alive. That is a
        # sensible default for a browser-shaped workload and the wrong one for
        # a client deliberately fanning out, where it silently becomes the
        # concurrency ceiling. Said explicitly, and raisable, so the limit is
        # a choice; a caller who passes their own client keeps theirs.
        _limits = httpx.Limits(
            max_connections=max(1, max_concurrency or _AIO_DEFAULT_WORKERS),
            max_keepalive_connections=max(1, (max_concurrency or _AIO_DEFAULT_WORKERS) // 4),
        )
        self._httpx = (
            httpx_client
            if httpx_client is not None
            else httpx.AsyncClient(
                timeout=_defaulted_timeout,
                follow_redirects=follow_redirects,
                limits=_limits,
            )
            if follow_redirects is not None
            else httpx.AsyncClient(timeout=_defaulted_timeout, limits=_limits)
        )
        self._client_wrapper = AsyncClientWrapper(
            base_url=_get_base_url(base_url=config.base_url, environment=environment),
            api_key=api_key,
            httpx_client=self._httpx,
            timeout=_defaulted_timeout,
        )
        self.chat = AsyncChatClient(client_wrapper=self._client_wrapper, model=model or config.model)
        self.audio = _NoAudio()

    @property
    def capabilities(self) -> typing.Any:
        """`Oragon.capabilities`."""
        if self._transport is not None:
            return self._sync_chat.capabilities()
        return _engine_capabilities()

    @property
    def server(self) -> typing.Any:
        """`Oragon.server`."""
        return self._transport.server if self._transport is not None else None

    async def ping(self, timeout: typing.Optional[float] = None) -> float:
        """`Oragon.ping`, off the event loop."""
        if self._transport is not None:
            import asyncio
            import time as _time

            started = _time.monotonic()
            await asyncio.get_event_loop().run_in_executor(self._pool, self._transport.get_json, "/models")
            return _time.monotonic() - started
        if self._local_engine is None:
            raise ApiError(body="ping is only available on the local engine")
        import asyncio
        import functools

        return await asyncio.get_event_loop().run_in_executor(
            getattr(self, "_pool", None),
            functools.partial(_running(self._local_engine, self._speech_engine).ping, timeout),
        )

    async def stats(self, timeout: typing.Optional[float] = None) -> typing.Dict[str, typing.Any]:
        """`Oragon.stats`, off the event loop."""
        if self._local_engine is None:
            raise ApiError(body="stats is only available on the local engine")
        import asyncio
        import functools

        return await asyncio.get_event_loop().run_in_executor(
            getattr(self, "_pool", None),
            functools.partial(_running(self._local_engine, self._speech_engine).stats, timeout),
        )

    @property
    def fell_back_to_cpu(self) -> bool:
        """True once the on-device engine failed on the GPU (it crashed or
        stopped answering) and was started again on the CPU, where it stays
        for this client. Off with `cpu_fallback=False`."""
        return _fell_back_to_cpu(self._local_engine, self._speech_engine, self._voice_engine)

    async def aclose(self) -> None:
        """Shut down whichever transport this client owns."""
        if getattr(self, "_transport", None) is not None:
            self._transport.close()
        for engine in {id(e): e for e in (self._local_engine, self._speech_engine, self._voice_engine)
                       if e is not None}.values():
            engine.close()
        if self._httpx is not None:
            await self._httpx.aclose()
        pool = getattr(self, "_pool", None)
        if pool is not None:
            # After the engine, so a pump thread blocked on a read is already
            # unblocked by the engine going away rather than waited on here.
            pool.shutdown(wait=False)
            self._pool = None

    async def __aenter__(self) -> "AsyncOragon":
        return self

    async def __aexit__(self, *exc: typing.Any) -> None:
        await self.aclose()
