"""Where a server is, as far as prompts are concerned.

A prompt sent to a server on this machine never leaves it; one sent to a
server on the local network stays inside the building; anything else crosses
the internet. The SDK says so in the log when it matters: a server reached
over plain http:// on the internet (prompts travel unencrypted), and a
fallback server that takes prompts off this machine and network.

Nothing here blocks construction: the checks run when a server is first
used, when the address has just been looked up anyway.
"""

from __future__ import annotations

import ipaddress
import socket
import threading
import typing
import urllib.parse

from .._logging import logger as _root_logger
from .._messages import warn

log = _root_logger.getChild("remote")

#: Names that always mean this machine (or, in a container, its host).
_THIS_MACHINE = ("localhost", "host.docker.internal")

_warned: typing.Set[str] = set()
_warned_lock = threading.Lock()


def _scope_of_ip(address: str) -> typing.Optional[str]:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return None
    if ip.is_loopback or ip.is_unspecified:
        return "machine"
    # is_private covers RFC 1918, unique local (fc00::/7) and link-local
    # addresses; shared address space (100.64/10, carrier NAT and many
    # mesh VPNs) is a private network too.
    if ip.is_private or ip.is_link_local or (ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10")):
        return "network"
    return "internet"


def scope(url: str) -> typing.Optional[str]:
    """How far a prompt to `url` travels: "machine", "network" or "internet".

    None when the name cannot be looked up (the request says why soon enough).
    """
    host = (urllib.parse.urlsplit(url if "://" in url else "http://" + url).hostname or "").lower()
    if not host:
        return None
    if host in _THIS_MACHINE or host.endswith(".localhost"):
        return "machine"
    direct = _scope_of_ip(host)
    if direct is not None:
        return direct
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return None
    found = {_scope_of_ip(str(info[4][0])) for info in infos}
    found.discard(None)
    if not found:
        return None
    # The widest reach wins: a name that resolves to any public address may
    # be answered from there.
    for level in ("internet", "network", "machine"):
        if level in found:
            return level
    return None


def _once(key: str) -> bool:
    with _warned_lock:
        if key in _warned:
            return False
        _warned.add(key)
        return True


def check_plain_http(url: str) -> None:
    """Warn once per address when prompts would cross the internet unencrypted."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "http":
        return
    root = f"{parts.scheme}://{parts.netloc}"
    if scope(root) != "internet" or not _once("http:" + root):
        return
    warn(log, "plain_http",
         "%s is reached over plain http on the internet: prompts and answers travel "
         "unencrypted. Use https:// for a server that is not on this machine or network", root)


def leaves_machine(url: str) -> bool:
    """Whether a prompt sent to `url` leaves this machine and its network."""
    return scope(url) == "internet"


def _reset_for_tests() -> None:
    with _warned_lock:
        _warned.clear()
