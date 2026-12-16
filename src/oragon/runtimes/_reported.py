"""Addresses a runtime reports about itself, beyond its default port.

Two sources, both read without sending anything to a server:

- an environment variable the runtime itself reads for its address, named
  in its profile as `address_env` (Ollama's `OLLAMA_HOST`): a server started
  with it set listens there, so the SDK looks there too;
- Foundry Local, which picks a new port each time it starts: when its
  `foundry` command is installed, `foundry service status` says where the
  service is. The command is given a few seconds and its output is read
  defensively; a missing, slow or strange command only means Foundry Local
  is not found, never that finding servers fails.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import typing
import urllib.parse

from .._logging import logger as _root_logger
from ._profiles import Profile, profiles

log = _root_logger.getChild("runtimes")

#: How long `foundry service status` may take. Its first run after a reboot
#: is the slow one; a hung command must not hold discovery.
FOUNDRY_TIMEOUT = 4.0
FOUNDRY_ID = "foundry-local"

_URL = re.compile(r"https?://[^\s'\"<>]+", re.I)
# Hosts a server binds to that a client cannot connect to as written.
_ANY_HOST = ("", "0.0.0.0", "::", "[::]")

_lock = threading.Lock()
_last_foundry: typing.Optional[str] = None


def address_from_env(value: typing.Any, default_port: typing.Optional[int]) -> typing.Optional[str]:
    """The root URL a runtime's address variable points at, or None.

    Takes what runtimes accept: "host", "host:port", ":port", "[::1]:port"
    and full URLs. A bind-all address ("0.0.0.0") means this machine.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if "://" not in text:
        text = "http://" + text
    try:
        parts = urllib.parse.urlsplit(text)
        port = parts.port
    except ValueError:
        log.debug("ignoring an address that does not parse: %r", value)
        return None
    if parts.scheme not in ("http", "https"):
        return None
    host = parts.hostname or ""
    if host in _ANY_HOST:
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    if port is None:
        port = default_port if parts.scheme == "http" else None
    return f"{parts.scheme}://{host}" + (f":{port}" if port else "")


def env_roots(known: typing.Optional[typing.Mapping[str, Profile]] = None) -> typing.List[typing.Tuple[str, str]]:
    """(root, runtime id) for every runtime whose address variable is set."""
    found = []
    for prof in (known if known is not None else profiles()).values():
        if not prof.address_env:
            continue
        root = address_from_env(os.environ.get(prof.address_env), prof.ports[0] if prof.ports else None)
        if root is not None:
            found.append((root, prof.id))
    return found


def parse_foundry_status(text: typing.Any) -> typing.Optional[str]:
    """The service's root URL from `foundry service status` output, or None.

    The wording changes between releases; what holds is that a running
    service names its address as a URL, and a stopped one says so."""
    if not isinstance(text, str) or not text:
        return None
    lowered = text.lower()
    if "not running" in lowered or "not started" in lowered or "stopped" in lowered:
        return None
    for match in _URL.finditer(text):
        try:
            parts = urllib.parse.urlsplit(match.group(0).rstrip(".,;:!)"))
            port = parts.port
        except ValueError:
            continue
        if parts.hostname and port:
            host = "127.0.0.1" if parts.hostname in _ANY_HOST else parts.hostname
            return f"{parts.scheme}://{host}:{port}"
    return None


def foundry_root(timeout: float = FOUNDRY_TIMEOUT) -> typing.Optional[str]:
    """Where Foundry Local's service is, when its command is installed."""
    global _last_foundry
    command = shutil.which("foundry")
    if command is None:
        return None
    try:
        done = subprocess.run(
            [command, "service", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=timeout, check=False,
        )
        output = done.stdout.decode("utf-8", "replace") if isinstance(done.stdout, bytes) else ""
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        log.debug("foundry service status gave nothing usable: %s", exc)
        return None
    root = parse_foundry_status(output)
    with _lock:
        _last_foundry = root
    return root


def reported_roots() -> typing.List[typing.Tuple[str, str]]:
    """(root, runtime id) of every address runtimes report, Foundry included."""
    found = env_roots()
    if FOUNDRY_ID in profiles():
        root = foundry_root()
        if root is not None:
            found.append((root, FOUNDRY_ID))
    return found


def claimed_ports(prof: Profile) -> typing.Tuple[int, ...]:
    """The runtime's default ports plus any it reported, without running a
    command: Foundry's port is the one the last discovery read."""
    extra = []
    for root, runtime in env_roots({prof.id: prof}):
        if runtime == prof.id:
            extra.append(urllib.parse.urlsplit(root).port)
    if prof.id == FOUNDRY_ID:
        with _lock:
            last = _last_foundry
        if last is not None:
            extra.append(urllib.parse.urlsplit(last).port)
    return prof.ports + tuple(p for p in extra if isinstance(p, int) and p not in prof.ports)


def _reset_for_tests() -> None:
    global _last_foundry
    with _lock:
        _last_foundry = None
