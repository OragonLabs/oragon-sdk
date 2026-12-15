"""What every framework adapter shares: optional imports, finding the server,
one Oragon client per server, and message conversion."""

from __future__ import annotations

import collections
import importlib
import threading
import typing

from ..local.errors import ModelNotFoundError
from ..runtimes import Server, resolve

_MAX_CLIENTS = 32
_clients: "collections.OrderedDict[typing.Tuple[typing.Any, ...], typing.Any]" = collections.OrderedDict()
_lock = threading.Lock()


def missing(framework: str, extra: str) -> ImportError:
    """The error for an adapter whose framework is not installed."""
    return ImportError(f"Oragon's {framework} adapter needs {framework}; install it with: "
                       f'pip install "oragon[{extra}]"')


def need(module: str, extra: str, framework: str) -> typing.Any:
    """Import `module`, or say which extra installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise missing(framework, extra) from exc


def server_for(base_url: str = "auto", api_key: typing.Optional[str] = None) -> Server:
    """The server at `base_url`; "auto" finds one on this machine."""
    return resolve(base_url or "auto", api_key)


def model_for(server: Server, model: typing.Optional[str]) -> str:
    """`model`, or the server's first listed model."""
    if model:
        return model
    if not server.models:
        hint = server.profile.hints.get("get_model")
        raise ModelNotFoundError(
            body=f"{server.name} at {server.base_url} lists no model; "
            + (f"get one first ({hint.replace('{model}', 'NAME')}), " if hint else "load one first, ")
            + "or pass model="
        )
    return server.models[0]


def client_for(
    base_url: typing.Optional[str],
    api_key: typing.Optional[str] = None,
    model: typing.Optional[str] = None,
    timeout: typing.Optional[float] = None,
) -> typing.Any:
    """One `Oragon(base_url=...)` client per server and model, reused, so a
    framework that builds its model object often keeps one connection pool."""
    key = (base_url or "auto", api_key, model, timeout)
    with _lock:
        client = _clients.get(key)
        if client is not None:
            _clients.move_to_end(key)
            return client
    from ..client import Oragon

    client = Oragon(base_url=base_url or "auto", api_key=api_key, model=model, timeout=timeout)
    with _lock:
        existing = _clients.get(key)
        if existing is not None:
            return existing
        _clients[key] = client
        while len(_clients) > _MAX_CLIENTS:
            _clients.popitem(last=False)
    return client


def settings(**values: typing.Any) -> typing.Any:
    """Sampling settings from the values that are set, or None."""
    from ..types.settings import Settings

    chosen = {k: v for k, v in values.items() if v is not None}
    return Settings(**chosen) if chosen else None


def text_of(response: typing.Any) -> str:
    """The answer's text in a `ChatCompletionResponse`."""
    if not response.choices:
        return ""
    return response.choices[0].message.content or ""


def usage_of(response: typing.Any) -> typing.Tuple[typing.Optional[int], typing.Optional[int]]:
    usage = getattr(response, "usage", None)
    if not usage:
        return None, None
    return usage.get("prompt_tokens"), usage.get("completion_tokens")


def _reset_for_tests() -> None:
    with _lock:
        _clients.clear()
