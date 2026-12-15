"""Find model servers and tell which runtime each one is.

`discover()` checks the usual local addresses of every known runtime at once,
plus the addresses runtimes report themselves (`OLLAMA_HOST`, Foundry
Local's `foundry service status`), and returns what answered. `resolve()` turns one address, or "auto", into a
`Server`: which runtime it is, its OpenAI-compatible base URL and the models
it lists.

Nothing here sends a prompt. Each check is one small GET, with a short
timeout, so finding servers costs well under a second even when nothing is
running.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import socket
import typing
import urllib.parse

import httpx

from .._logging import logger as _root_logger
from ..local.errors import ServerNotRunningError
from ._profiles import Profile, profile, profiles
from ._reported import claimed_ports, env_roots, reported_roots

log = _root_logger.getChild("runtimes")

_CONNECT_TIMEOUT = 0.25
_READ_TIMEOUT = 2.0


@dataclasses.dataclass(frozen=True)
class Server:
    """A model server the SDK can talk to."""

    #: The runtime's profile id: "ollama", "vllm", "lmstudio", ... or "generic".
    runtime: str
    #: The runtime's display name.
    name: str
    #: The OpenAI-compatible base URL, such as http://127.0.0.1:11434/v1.
    base_url: str
    #: The server's address without the API path, for its native routes.
    root: str
    #: Model ids the server lists, in its own spelling.
    models: typing.Tuple[str, ...] = ()
    #: The runtime's version, where it reports one.
    version: typing.Optional[str] = None

    @property
    def profile(self) -> Profile:
        """The runtime's profile, as it holds for this server's version."""
        return profile(self.runtime).for_version(self.version)

    @property
    def local(self) -> bool:
        """Whether the server is on this machine (or this machine's host)."""
        host = urllib.parse.urlsplit(self.root).hostname or ""
        return host in ("127.0.0.1", "localhost", "::1", "host.docker.internal")


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


#: The Messages API version the SDK's translation is written against.
ANTHROPIC_VERSION = "2023-06-01"


def _headers(api_key: typing.Optional[str], api_style: str = "openai") -> typing.Dict[str, str]:
    """The headers that carry `api_key` in the server's own way."""
    if api_style == "anthropic":
        headers = {"anthropic-version": ANTHROPIC_VERSION}
        if api_key:
            headers["x-api-key"] = api_key
        return headers
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _get_json(
    client: httpx.Client, url: str, api_key: typing.Optional[str] = None, api_style: str = "openai"
) -> typing.Tuple[typing.Optional[int], typing.Any]:
    try:
        reply = client.get(url, headers=_headers(api_key, api_style))
    except httpx.HTTPError:
        return None, None
    try:
        return reply.status_code, reply.json()
    except ValueError:
        return reply.status_code, None


def _rule_matches(
    client: httpx.Client, root: str, rule: typing.Mapping[str, typing.Any], api_key: typing.Optional[str]
) -> bool:
    path = rule.get("path")
    if not isinstance(path, str):
        return False
    status, body = _get_json(client, root + path, api_key)
    if status is None or status >= 400:
        return False
    if rule.get("status_only"):
        return True
    key = rule.get("has_key")
    if isinstance(key, str) and not (isinstance(body, dict) and key in body):
        return False
    owner = rule.get("owned_by")
    if isinstance(owner, str):
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or not any(
            isinstance(m, dict) and m.get("owned_by") == owner for m in data
        ):
            return False
    return True


def _identify(
    client: httpx.Client, root: str, port: typing.Optional[int], api_key: typing.Optional[str]
) -> typing.Optional[Profile]:
    """The runtime at `root`, or None when nothing there speaks the API."""
    known = profiles()
    # Profiles that claim this port first, most specific fingerprint first,
    # then every other fingerprinted runtime: a server is often moved to a
    # port that is not its own.
    ordered = sorted(
        (p for p in known.values() if p.fingerprint and (not p.port_only or port in claimed_ports(p))),
        key=lambda p: (port not in claimed_ports(p), -len(p.fingerprint), p.id != "oragon"),
    )
    for candidate in ordered:
        if all(_rule_matches(client, root, rule, api_key) for rule in candidate.fingerprint):
            return candidate
    status, body = _get_json(client, root + "/v1/models", api_key)
    if status is not None and status < 400 and isinstance(body, dict):
        return profile("generic")
    return None


def _models(
    client: httpx.Client, base_url: str, api_key: typing.Optional[str], api_style: str = "openai"
) -> typing.Tuple[str, ...]:
    status, body = _get_json(client, base_url.rstrip("/") + "/models", api_key, api_style)
    if status is None or status >= 400 or not isinstance(body, dict):
        return ()
    data = body.get("data")
    if not isinstance(data, list):
        return ()
    return tuple(m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str))


def _version(client: httpx.Client, root: str, runtime: str) -> typing.Optional[str]:
    path = {"ollama": "/api/version", "vllm": "/version"}.get(runtime)
    if path is None:
        return None
    _, body = _get_json(client, root + path)
    value = body.get("version") if isinstance(body, dict) else None
    return value if isinstance(value, str) else None


def _split(base_url: str) -> typing.Tuple[str, str, typing.Optional[int]]:
    """(root, path, port) of an address the caller typed."""
    if "://" not in base_url:
        base_url = "http://" + base_url
    parts = urllib.parse.urlsplit(base_url)
    root = f"{parts.scheme}://{parts.netloc}"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return root, parts.path.rstrip("/"), port


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=_CONNECT_TIMEOUT):
            return True
    except OSError:
        return False


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(timeout, connect=_CONNECT_TIMEOUT), follow_redirects=True)


def identify(
    base_url: str, api_key: typing.Optional[str] = None, timeout: float = _READ_TIMEOUT
) -> Server:
    """Which runtime answers at `base_url`, and what it lists.

    Raises `ServerNotRunningError` when nothing there speaks the OpenAI API.
    """
    root, path, port = _split(base_url)
    host = urllib.parse.urlsplit(root).hostname or ""
    for known in profiles().values():
        if host in known.hosts:
            # A cloud API is known by its address; probing it costs a request
            # and, on some, an authentication error for nothing.
            base = root + (path or known.openai_path)
            with _client(timeout) as client:
                return Server(known.id, known.name, base, root, _models(client, base, api_key, known.api_style))
    with _client(timeout) as client:
        found = _identify(client, root, port, api_key)
        if found is None:
            raise ServerNotRunningError(
                body=f"nothing at {root} speaks the OpenAI API. Start the server, check the "
                "port, or run `python -m oragon doctor` to find the servers on this machine"
                + (" (inside a container, use host.docker.internal instead of localhost)"
                   if _in_container() and host in ("127.0.0.1", "localhost") else "")
            )
        base = root + (path if path else found.openai_path)
        return Server(
            runtime=found.id, name=found.name, base_url=base, root=root,
            models=_models(client, base, api_key), version=_version(client, root, found.id),
        )


def _candidates() -> typing.List[typing.Tuple[str, int]]:
    hosts = ["127.0.0.1"] + (["host.docker.internal"] if _in_container() else [])
    ports = sorted({port for p in profiles().values() for port in p.ports})
    return [(host, port) for host in hosts for port in ports]


def discover(timeout: float = _READ_TIMEOUT) -> typing.List[Server]:
    """Every model server answering at a usual local address.

    Checks each known runtime's default port on this machine (and, inside a
    container, on the host) in parallel. Ports nothing listens on cost one
    refused connection. Servers are returned in the order their ports are
    known, with the ones that list a model first.
    """
    candidates = _candidates()

    def check(target: typing.Tuple[str, int]) -> typing.Optional[Server]:
        host, port = target
        if not _port_open(host, port):
            return None
        try:
            return identify(f"http://{host}:{port}", timeout=timeout)
        except ServerNotRunningError:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(candidates)) + 1) as pool:
        # Reported addresses can take a command's start-up time (Foundry
        # Local); read them beside the port checks, not after.
        reported = pool.submit(reported_roots)
        found = [s for s in pool.map(check, candidates) if s is not None]
        found += _check_reported(reported.result(), found, timeout)
    return sorted(found, key=lambda s: not s.models)


def _check_reported(
    roots: typing.Sequence[typing.Tuple[str, str]], found: typing.Sequence[Server], timeout: float
) -> typing.List[Server]:
    """The servers at reported addresses that the port checks did not find."""
    seen = {_same_place(s.root) for s in found}
    more = []
    for root, _runtime in roots:
        if _same_place(root) in seen:
            continue
        seen.add(_same_place(root))
        parts = urllib.parse.urlsplit(root)
        if parts.scheme == "http" and parts.hostname and parts.port and not _port_open(parts.hostname, parts.port):
            continue
        try:
            more.append(identify(root, timeout=timeout))
        except ServerNotRunningError:
            continue
    return more


def _same_place(root: str) -> str:
    # localhost and 127.0.0.1 are one server.
    return root.replace("://localhost", "://127.0.0.1").rstrip("/")


def resolve(base_url: str, api_key: typing.Optional[str] = None) -> Server:
    """A `Server` for `base_url`; "auto" picks the first local one with a model."""
    if base_url != "auto":
        return identify(base_url, api_key)
    # A server that only speaks (no chat) is picked last, so one running
    # beside a chat server never takes its place.
    found = sorted(discover(), key=lambda s: (not s.models, s.profile.supports("chat") is False))
    if found and found[0].models:
        log.info("using %s at %s", found[0].name, found[0].base_url)
        return found[0]
    checked = ", ".join([f"{h}:{p}" for h, p in _candidates()] + [root for root, _ in env_roots()])
    if found:
        raise ServerNotRunningError(
            body=f"{found[0].name} is running at {found[0].base_url} but lists no model; "
            "load or pull one first"
        )
    raise ServerNotRunningError(
        body="no model server found on this machine (checked " + checked + "). Start one "
        "(Ollama, LM Studio, vLLM, ...), or pass its address as base_url"
    )
