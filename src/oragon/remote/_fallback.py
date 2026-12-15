"""Opt-in fallback servers for a `base_url=` client.

`Oragon(base_url=A, fallback_urls=[B, C])` sends every request to A while A
answers. When A is not running, stays busy after the SDK's own retries, or
fails with a server error (5xx), the request goes to B, then C, and the
client stays on the server that answered. Every switch is logged at WARNING
with both addresses, and a switch to a server off this machine and network
says that prompts now leave it.

A request the server refused as invalid (a 4xx: bad input, unknown model,
missing key, a rate limit) is never sent elsewhere: another server would
refuse it too, or would answer something the caller did not ask for.

A stream switches only before its first event; after that, text has been
handed over and the failure is the caller's to see.

After `_RETURN_AFTER` seconds on a fallback, the next request tries the
first server again, so a restarted primary is used without a new client.

Fallbacks should serve the same model names: a request built for one server
is sent unchanged to the next.
"""

from __future__ import annotations

import threading
import time
import typing

import httpx

from .._logging import logger as _root_logger
from .._messages import warn
from ..local.errors import (
    EngineBusyError,
    EngineTimeoutError,
    LocalEngineError,
    ServerError,
    ServerNotRunningError,
)
from ..runtimes import Server, resolve
from . import _network
from ._transport import Transport

log = _root_logger.getChild("remote")

_RETURN_AFTER = 60.0


def switchable(error: BaseException) -> bool:
    """Whether another server could answer what this one did not."""
    if isinstance(error, (ServerNotRunningError, EngineBusyError, ServerError)):
        return True
    # A connection that never opened is a server that is not there; a
    # request that timed out while the model wrote is not retried elsewhere,
    # because the first server may still be working on it.
    return isinstance(error, EngineTimeoutError) and isinstance(error.__cause__, httpx.ConnectTimeout)


def _rewind(kwargs: typing.Mapping[str, typing.Any]) -> None:
    """Put uploaded files back at their start before sending them again."""
    files = kwargs.get("files")
    values = files.values() if isinstance(files, dict) else files or ()
    for value in values:
        handle = value[1] if isinstance(value, tuple) and len(value) > 1 else value
        seek = getattr(handle, "seek", None)
        if callable(seek):
            try:
                seek(0)
            except (OSError, ValueError):
                pass


class FallbackTransport(Transport):
    """A `Transport` with an ordered list of servers. Thread-safe."""

    def __init__(self, base_url: str, fallback_urls: typing.Sequence[str], **kwargs: typing.Any):
        super().__init__(base_url, **kwargs)
        self._targets: typing.List[str] = [base_url, *fallback_urls]
        self._index = 0
        self._known: typing.Dict[int, Server] = {}
        self._switch_lock = threading.Lock()
        self._left_first_at: typing.Optional[float] = None

    # -- which server ------------------------------------------------------

    @property
    def server(self) -> Server:
        """The server in use: the one that answered last."""
        server = self._server
        if server is not None:
            return server
        with self._resolve_lock:
            switches = 0
            while self._server is None:
                index = self._index
                try:
                    found = self._known.get(index) or resolve(self._targets[index], self._api_key)
                except ServerNotRunningError as error:
                    if switches >= len(self._targets) - 1:
                        raise
                    switches += 1
                    self._switch(index, error)
                    continue
                self._known[index] = found
                self._server = found
                _network.check_plain_http(found.root)
            return self._server

    def _address(self, index: int) -> str:
        known = self._known.get(index)
        return known.base_url if known is not None else self._targets[index]

    def _switch(self, index: int, error: BaseException) -> None:
        """Move from server `index` to the next one, unless another thread did."""
        with self._switch_lock:
            if self._index != index:
                return
            following = (index + 1) % len(self._targets)
            self._index = following
            self._target = self._targets[following]
            self._server = self._known.get(following)
            if index == 0:
                self._left_first_at = time.monotonic()
        reason = type(error).__name__
        warn(log, "server_switched", "%s failed (%s); sending requests to %s instead",
             self._address(index), reason, self._address(following))
        if _network.leaves_machine(self._targets[following]):
            warn(log, "prompts_leave_machine",
                 "%s is not on this machine or its network: prompts now leave this machine",
                 self._targets[following])

    def _maybe_return_to_first(self) -> None:
        if self._index == 0 or self._left_first_at is None:
            return
        if time.monotonic() - self._left_first_at < _RETURN_AFTER:
            return
        with self._switch_lock:
            if self._index == 0 or self._left_first_at is None:
                return
            was = self._index
            self._index, self._target = 0, self._targets[0]
            self._server = self._known.get(0)
            self._left_first_at = None
        warn(log, "server_switched", "trying %s again; it was replaced by %s for %.0f s or more",
             self._address(0), self._address(was), _RETURN_AFTER)

    # -- sending -----------------------------------------------------------

    def _send(self, method: str, path: str, model: typing.Optional[str], **kwargs: typing.Any) -> httpx.Response:
        self._maybe_return_to_first()
        switches = 0
        while True:
            index = self._index
            try:
                return super()._send(method, path, model, **kwargs)
            except LocalEngineError as error:
                if not switchable(error) or switches >= len(self._targets) - 1:
                    raise
                switches += 1
                self._switch(index, error)
                _rewind(kwargs)

    def stream_events(
        self, path: str, payload: typing.Any, model: typing.Optional[str] = None
    ) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        self._maybe_return_to_first()
        switches = 0
        while True:
            index = self._index
            sent = False
            try:
                for event in super().stream_events(path, payload, model):
                    sent = True
                    yield event
                return
            except LocalEngineError as error:
                if sent or not switchable(error) or switches >= len(self._targets) - 1:
                    raise
                switches += 1
                self._switch(index, error)


__all__ = ["FallbackTransport", "switchable"]
