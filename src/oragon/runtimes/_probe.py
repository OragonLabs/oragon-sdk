"""What one server and model can really do.

The runtime's profile says what the runtime supports in general; this asks
the server about the model in hand. Native metadata first (Ollama's
`/api/show` and `/api/ps`, LM Studio's model list, vLLM's `max_model_len`),
because it costs nothing. `deep=True` adds one-token test requests for what
metadata cannot say: whether a JSON schema or a tool list is accepted.

Results are kept in Oragon's own data folder for a day, per server, model
and runtime version, so a process that starts often does not ask again.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
import typing
from pathlib import Path

import httpx

from .._logging import logger as _root_logger
from ._discover import Server, _get_json, _headers

log = _root_logger.getChild("runtimes")

_CACHE_SECONDS = 24 * 3600
_CACHE_MAX_ENTRIES = 256


#: What Oragon's engine does that a server may not, in the words
#: `Capabilities.lacks()` and `oragon doctor` use for it.
ENFORCED_OUTPUT = "output enforced while the model writes"
TURNS_AWAY_BUSY = "turning away work it cannot start in time, with a retryable busy"


@dataclasses.dataclass(frozen=True)
class Capabilities:
    """What a server and model support, as far as can be known.

    Each feature is True, False, or None where it is unknown; the SDK tries
    an unknown feature and falls back if the server refuses it.
    """

    runtime: str
    model: typing.Optional[str]
    #: Tokens the server will read for this model, where it says.
    context_length: typing.Optional[int] = None
    #: Where `context_length` came from: "server", "assumed" or None.
    context_source: typing.Optional[str] = None
    tools: typing.Optional[bool] = None
    tool_choice: typing.Optional[bool] = None
    json_schema: typing.Optional[bool] = None
    json_object: typing.Optional[bool] = None
    reasoning: typing.Optional[bool] = None
    vision: typing.Optional[bool] = None
    embeddings: typing.Optional[bool] = None
    transcription: typing.Optional[bool] = None
    rerank: typing.Optional[bool] = None
    responses: typing.Optional[bool] = None
    #: Whether the server enforces a JSON schema while the model writes:
    #: Oragon's engine, and a server that takes JSON schemas (Ollama, the
    #: llama.cpp server, vLLM, LM Studio and OpenAI enforce what they take).
    #: The SDK checks the output either way.
    enforced_schema: bool = False
    #: Whether the server turns away work it cannot start in time, before
    #: generating anything, with a retryable "busy": its queue bounded by
    #: depth, memory and wait. Only Oragon's engine is known to. Servers
    #: still run many requests at once in their own way (vLLM batches,
    #: llama.cpp and Ollama run parallel slots).
    bounded_queue: bool = False

    def lacks(self) -> typing.List[str]:
        """What this server is known not to do, in plain words."""
        missing = []
        if self.tools is False:
            missing.append("tool calling with this model")
        if self.tool_choice is False:
            missing.append("forced tool choice (the SDK asks and checks instead)")
        if self.json_schema is False:
            missing.append("JSON schemas (the SDK checks the output and retries)")
        if self.transcription is False:
            missing.append("speech to text")
        if self.embeddings is False:
            missing.append("embeddings")
        if self.context_source != "server":
            missing.append("reporting its context size (input may be cut without warning)")
        if not self.enforced_schema and self.json_schema is not False:
            missing.append(ENFORCED_OUTPUT)
        if not self.bounded_queue:
            missing.append(TURNS_AWAY_BUSY)
        return missing

    def to_dict(self) -> typing.Dict[str, typing.Any]:
        return dataclasses.asdict(self)


def _cache_path() -> Path:
    home = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(home) / "oragon" / "capabilities.json"


def _read_cache() -> typing.Dict[str, typing.Any]:
    try:
        data = json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_cache(key: str, caps: Capabilities) -> None:
    data = _read_cache()
    data[key] = {"at": time.time(), "caps": caps.to_dict()}
    if len(data) > _CACHE_MAX_ENTRIES:
        newest = sorted(data.items(), key=lambda kv: kv[1].get("at", 0) if isinstance(kv[1], dict) else 0)
        data = dict(newest[-_CACHE_MAX_ENTRIES:])
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        # A read-only home (a sandbox, a locked-down pod) only costs a fresh
        # probe next time.
        log.debug("could not keep capabilities: %s", exc)


def _cached(key: str) -> typing.Optional[Capabilities]:
    entry = _read_cache().get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("caps"), dict):
        return None
    if time.time() - float(entry.get("at", 0) or 0) > _CACHE_SECONDS:
        return None
    fields = {f.name for f in dataclasses.fields(Capabilities)}
    try:
        return Capabilities(**{k: v for k, v in entry["caps"].items() if k in fields})
    except TypeError:
        return None


def _ollama(client: httpx.Client, server: Server, model: str, found: typing.Dict[str, typing.Any]) -> None:
    try:
        reply = client.post(server.root + "/api/show", json={"model": model})
        body = reply.json() if reply.status_code < 400 else None
    except (httpx.HTTPError, ValueError):
        body = None
    if isinstance(body, dict):
        caps = body.get("capabilities")
        if isinstance(caps, list):
            found["tools"] = "tools" in caps
            found["reasoning"] = "thinking" in caps
            found["vision"] = "vision" in caps
            found["embeddings"] = "embedding" in caps or None
    # The size a loaded model is actually served with; the model's own
    # maximum in /api/show is not what the server reads.
    _, running = _get_json(client, server.root + "/api/ps")
    for entry in running.get("models", []) if isinstance(running, dict) else []:
        if (isinstance(entry, dict) and entry.get("name") in (model, f"{model}:latest")) or (
            isinstance(entry, dict) and entry.get("model") == model
        ):
            size = entry.get("context_length")
            if isinstance(size, int) and size > 0:
                found["context_length"], found["context_source"] = size, "server"
    if "context_length" not in found:
        # Not loaded, so the size is the server's default, which depends on
        # its GPU memory. The smallest default is the honest assumption.
        found["context_length"], found["context_source"] = 4096, "assumed"


def _lmstudio(client: httpx.Client, server: Server, model: str, found: typing.Dict[str, typing.Any]) -> None:
    _, body = _get_json(client, f"{server.root}/api/v0/models/{model}")
    if not isinstance(body, dict):
        return
    for key in ("loaded_context_length", "max_context_length"):
        size = body.get(key)
        if isinstance(size, int) and size > 0:
            found["context_length"], found["context_source"] = size, "server"
            break
    kind = body.get("type")
    if kind == "vlm":
        found["vision"] = True
    if kind == "embeddings":
        found["embeddings"] = True
    caps = body.get("capabilities")
    if isinstance(caps, list):
        found["tools"] = "tool_use" in caps


def _vllm(client: httpx.Client, server: Server, model: str, found: typing.Dict[str, typing.Any]) -> None:
    _, body = _get_json(client, server.base_url.rstrip("/") + "/models")
    for entry in body.get("data", []) if isinstance(body, dict) else []:
        if isinstance(entry, dict) and entry.get("id") == model:
            size = entry.get("max_model_len")
            if isinstance(size, int) and size > 0:
                found["context_length"], found["context_source"] = size, "server"


def _llamacpp(client: httpx.Client, server: Server, model: str, found: typing.Dict[str, typing.Any]) -> None:
    _, body = _get_json(client, server.root + "/props")
    if not isinstance(body, dict):
        return
    settings = body.get("default_generation_settings")
    size = settings.get("n_ctx") if isinstance(settings, dict) else None
    if not isinstance(size, int):
        size = body.get("n_ctx")
    if isinstance(size, int) and size > 0:
        found["context_length"], found["context_source"] = size, "server"


_NATIVE = {"ollama": _ollama, "lmstudio": _lmstudio, "vllm": _vllm, "llamacpp": _llamacpp}


def _test_request(
    client: httpx.Client, server: Server, api_key: typing.Optional[str], model: str, extra: typing.Dict[str, typing.Any]
) -> typing.Optional[bool]:
    """Whether a one-token request with `extra` is accepted; None if unclear."""
    payload = {"model": model, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 1, **extra}
    try:
        reply = client.post(server.base_url.rstrip("/") + "/chat/completions", json=payload, headers=_headers(api_key))
    except httpx.HTTPError:
        return None
    if reply.status_code < 300:
        return True
    if reply.status_code in (400, 422, 501):
        return False
    return None


_ECHO_TOOL = {
    "type": "function",
    "function": {
        "name": "echo",
        "description": "Repeat a word.",
        "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
    },
}
_TINY_SCHEMA = {
    "type": "json_schema",
    "json_schema": {"name": "probe", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}},
}


def probe(
    server: Server,
    model: typing.Optional[str] = None,
    *,
    api_key: typing.Optional[str] = None,
    deep: bool = False,
    refresh: bool = False,
    timeout: float = 10.0,
) -> Capabilities:
    """What `server` can do with `model` (its first listed model by default)."""
    model = model or (server.models[0] if server.models else None)
    key = f"{server.base_url}|{model}|{server.runtime}|{server.version or ''}|{int(deep)}"
    if not refresh:
        hit = _cached(key)
        if hit is not None:
            return hit
    prof = server.profile
    found: typing.Dict[str, typing.Any] = {
        "json_schema": prof.supports("json_schema"),
        "json_object": prof.supports("json_object"),
        "tool_choice": prof.supports("tool_choice"),
        "transcription": prof.supports("transcription"),
        "embeddings": prof.supports("embeddings"),
        "rerank": prof.supports("rerank"),
        "responses": prof.supports("responses"),
    }
    with httpx.Client(timeout=timeout) as client:
        native = _NATIVE.get(server.runtime)
        if native is not None and model:
            try:
                native(client, server, model, found)
            except Exception as exc:  # metadata is a bonus; never a failure
                log.debug("native capability lookup failed: %s", exc)
        if deep and model:
            if found.get("json_schema") is None:
                found["json_schema"] = _test_request(client, server, api_key, model, {"response_format": _TINY_SCHEMA})
            if found.get("tools") is None:
                found["tools"] = _test_request(client, server, api_key, model, {"tools": [_ECHO_TOOL]})
    oragon = server.runtime == "oragon"
    caps = Capabilities(
        runtime=server.runtime, model=model, bounded_queue=oragon,
        enforced_schema=oragon or found.get("json_schema") is True,
        **{k: v for k, v in found.items() if k in {f.name for f in dataclasses.fields(Capabilities)}},
    )
    _write_cache(key, caps)
    return caps
