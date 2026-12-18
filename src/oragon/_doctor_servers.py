"""The "servers" part of `python -m oragon doctor`.

Finds every model server on this machine (or checks the one address given),
says which runtime each is, what it lists and what it can do, and turns the
usual failures into one line saying what to do: nothing running, a container
looking at its own localhost, a model that was never pulled, an address with
the wrong path. It also says plainly when a server answers on the network
with no key, and when a model it holds has fallen back to the CPU.

Nothing here sends a prompt. Every check is a small GET with a short timeout,
and every failure becomes a line in the report, never an exception.
"""

from __future__ import annotations

import socket
import typing
import urllib.parse

import httpx

from ._logging import logger as _root_logger
from .local.errors import ServerNotRunningError
from .runtimes import Capabilities, Server, discover, identify, probe
from .runtimes._discover import _client, _get_json, _in_container, _port_open, _split
from .runtimes._probe import ENFORCED_OUTPUT, TURNS_AWAY_BUSY

log = _root_logger.getChild("doctor")

_LOOPBACK = ("127.0.0.1", "localhost", "::1")
#: Shown when a runtime's profile has no line of its own for the situation.
_GENERIC_HINTS = {
    "get_model": "load or download {model} on the server first",
    "bind_local": "bind it to 127.0.0.1, or make it ask for a key",
}
_MODELS_SHOWN = 6


def _hint(server: Server, situation: str, model: str) -> str:
    text = server.profile.hints.get(situation) or _GENERIC_HINTS[situation]
    return text.replace("{model}", model)


def _status(url: str, api_key: typing.Optional[str] = None) -> typing.Optional[int]:
    """The HTTP status a GET at `url` answers with, or None when nothing does."""
    with _client(2.0) as client:
        status, _ = _get_json(client, url, api_key)
    return status


def _lan_addresses() -> typing.List[str]:
    """This machine's address on its network, where it has one.

    Connecting a UDP socket sends nothing; it only asks the system which
    address it would send from.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe_socket:
            probe_socket.connect(("192.0.2.1", 9))
            address = probe_socket.getsockname()[0]
    except OSError:
        return []
    return [address] if address and not address.startswith("127.") else []


def _exposure(server: Server) -> typing.Optional[str]:
    """The network address where `server` answers with no key, if any."""
    parts = urllib.parse.urlsplit(server.root)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = urllib.parse.urlsplit(server.base_url).path.rstrip("/")
    if host == "host.docker.internal":
        return None
    if host in _LOOPBACK:
        # Found on loopback: is it also listening on the network address?
        # Inside a container that address is the container's own.
        if _in_container():
            return None
        addresses = [a for a in _lan_addresses() if _port_open(a, port)]
    else:
        addresses = [host]
    for address in addresses:
        where = f"[{address}]" if ":" in address else address
        status = _status(f"{parts.scheme}://{where}:{port}{path}/models")
        if status is not None and status < 400:
            return f"{where}:{port}"
    return None


def _ollama_placement(server: Server) -> typing.List[typing.Dict[str, typing.Any]]:
    with _client(2.0) as client:
        _, body = _get_json(client, server.root + "/api/ps")
    rows = []
    for entry in body.get("models", []) if isinstance(body, dict) else []:
        if not isinstance(entry, dict):
            continue
        size, on_gpu = entry.get("size"), entry.get("size_vram")
        name = entry.get("name") or entry.get("model")
        if not isinstance(name, str) or not isinstance(size, int) or size <= 0 or not isinstance(on_gpu, int):
            continue
        rows.append({"model": name, "cpu_share": round(max(0.0, min(1.0, 1 - on_gpu / size)), 2)})
    return rows


#: Where each runtime says its loaded models run, for the ones that say.
_PLACEMENT: typing.Dict[str, typing.Callable[[Server], typing.List[typing.Dict[str, typing.Any]]]] = {
    "ollama": _ollama_placement,
}


def _can(caps: Capabilities) -> typing.List[str]:
    named = (
        ("tools", "tools"), ("json_schema", "JSON schemas"), ("vision", "images"),
        ("reasoning", "reasoning"), ("embeddings", "embeddings"),
        ("transcription", "speech to text"), ("rerank", "reranking"),
    )
    return [label for field, label in named if getattr(caps, field) is True]


#: What Oragon's engine does that a server lacking it does not, in the
#: words `Capabilities.lacks()` uses for it.
_ENGINE_EXTRAS = (ENFORCED_OUTPUT, TURNS_AWAY_BUSY)
_HAS_LIVE_SPEECH = ("openai",)


def _oragon_adds(server: Server, lacks: typing.Sequence[str]) -> typing.List[str]:
    """What Oragon's engine adds over `server`: one doctor line, never more.

    Said here only, in the report a developer asked for; never on a request.
    """
    if server.runtime == "oragon":
        return []
    adds = [item for item in lacks if item in _ENGINE_EXTRAS]
    # A cloud API with a realtime route has live speech of its own.
    if server.runtime not in _HAS_LIVE_SPEECH:
        adds.append("live speech")
    return adds


def _profile_report(server: Server, caps: typing.Optional[Capabilities]) -> typing.Dict[str, typing.Any]:
    """The runtime's profile as the SDK read it, and where probing differs."""
    from .runtimes import FEATURES

    prof = server.profile
    features = {name: prof.supports(name) for name in FEATURES}
    differ = []
    if caps is not None:
        for name in FEATURES:
            found = getattr(caps, name, None)
            if isinstance(found, bool) and features[name] is not None and found != features[name]:
                differ.append({"feature": name, "profile": features[name], "observed": found, "check": "probe"})
    return {
        "profile": {
            "id": prof.id, "name": prof.name, "openai_path": prof.openai_path, "features": features,
            "reasoning_fields": list(prof.reasoning_fields), "context_source": prof.context_source,
        },
        "disagreements": differ,
    }


def _has(server: Server, model: str) -> bool:
    return model in server.models or f"{model}:latest" in server.models


def check_server(
    server: Server, *, model: typing.Optional[str] = None, api_key: typing.Optional[str] = None,
    deep: bool = False,
) -> typing.Dict[str, typing.Any]:
    """Everything doctor says about one server, as plain data."""
    entry: typing.Dict[str, typing.Any] = {
        "runtime": server.runtime,
        "name": server.name,
        "base_url": server.base_url,
        "version": server.version,
        "models": list(server.models),
        "capabilities": None,
        "can": [],
        "lacks": [],
        "oragon_adds": [],
        "placement": [],
        "exposed_without_key": None,
        "warnings": [],
        "fixes": [],
    }
    root, path, _ = _split(server.base_url)
    wanted_path = server.profile.openai_path
    if not server.models and path != wanted_path:
        # Listed nothing at the path given: is the API one path over?
        with _client(2.0) as client:
            status, body = _get_json(client, root + wanted_path + "/models", api_key)
        if status is not None and status < 400 and isinstance(body, dict):
            entry["fixes"].append(
                f"the OpenAI-compatible API is at {root}{wanted_path}, not {root}{path or '/'}; "
                f"use base_url=\"{root}{wanted_path}\""
            )
    if not server.models and not entry["fixes"]:
        entry["warnings"].append("lists no model")
        entry["fixes"].append(_hint(server, "get_model", "NAME"))
    if model and server.models and not _has(server, model):
        entry["warnings"].append(f"does not have {model}")
        entry["fixes"].append(_hint(server, "get_model", model))

    probe_model = model if model and _has(server, model) else None
    caps: typing.Optional[Capabilities] = None
    if server.models:
        try:
            caps = probe(server, probe_model, api_key=api_key, deep=deep)
            entry["capabilities"] = caps.to_dict()
            entry["can"] = _can(caps)
            entry["lacks"] = caps.lacks()
            entry["oragon_adds"] = _oragon_adds(server, entry["lacks"])
        except Exception as exc:  # a report, never a failure
            log.debug("capability check failed: %s", exc)
    entry.update(_profile_report(server, caps))

    placement = _PLACEMENT.get(server.runtime)
    if placement is not None:
        try:
            entry["placement"] = placement(server)
        except Exception as exc:
            log.debug("could not read where models run: %s", exc)

    try:
        exposed = _exposure(server)
    except Exception as exc:
        log.debug("could not check network exposure: %s", exc)
        exposed = None
    if exposed:
        entry["exposed_without_key"] = exposed
        entry["warnings"].append(
            f"answers at {exposed} with no key: anyone who can reach that address can use it"
        )
        entry["fixes"].append(_hint(server, "bind_local", ""))
    return entry


def _unreachable(base_url: str, api_key: typing.Optional[str]) -> typing.Dict[str, typing.Any]:
    """Why nothing usable answers at `base_url`, and what to do about it."""
    root, path, port = _split(base_url)
    host = urllib.parse.urlsplit(root).hostname or ""
    fixes: typing.List[str] = []
    if _in_container() and host in _LOOPBACK:
        fixes.append(
            "inside a container, localhost is the container itself: use "
            f"http://host.docker.internal:{port}{path} to reach a server on the host"
        )
    if not host or not _port_open(host, port):
        problem = f"nothing is listening at {host}:{port}"
        fixes.append("start the server, or check the address and port")
    else:
        status = _status(root + (path or "/v1") + "/models", api_key)
        if status in (401, 403):
            problem = f"{root} answers but asks for a key"
            fixes.append("pass the server's key as api_key= to Oragon()")
        else:
            problem = f"something answers at {root}, but not the OpenAI API"
            fixes.append("check the address and path; the OpenAI-compatible API is usually under /v1")
    return {"problem": problem, "fixes": fixes}


def check(
    base_url: typing.Optional[str] = None,
    *,
    model: typing.Optional[str] = None,
    api_key: typing.Optional[str] = None,
    deep: bool = False,
) -> typing.Dict[str, typing.Any]:
    """The servers section: every server found, or the one at `base_url`."""
    report: typing.Dict[str, typing.Any] = {
        "checked": base_url or "this machine",
        "in_container": _in_container(),
        "found": [],
        "problem": None,
        "fixes": [],
    }
    if base_url:
        try:
            found = [identify(base_url, api_key)]
        except ServerNotRunningError:
            report.update(_unreachable(base_url, api_key))
            return report
        except (httpx.HTTPError, OSError, ValueError) as exc:
            report["problem"] = f"could not check {base_url}: {exc}"
            return report
    else:
        try:
            found = discover()
        except Exception as exc:
            log.debug("looking for servers failed: %s", exc)
            found = []
    report["found"] = [check_server(server, model=model, api_key=api_key, deep=deep) for server in found]
    if not found:
        report["problem"] = "no model server found on this machine"
        report["fixes"] = [
            "start one (Ollama, LM Studio, ...) or Oragon's own engine (python -m oragon serve)",
            "for a server elsewhere: python -m oragon doctor --base-url URL, and base_url=URL in Oragon()",
        ]
        if report["in_container"]:
            report["fixes"].append(
                "inside a container the host is host.docker.internal; on Linux, start the "
                "container with --add-host=host.docker.internal:host-gateway"
            )
    if model and len(found) > 1 and not any(_has(server, model) for server in found):
        report["fixes"].append(f"no server found has {model}")
    return report


def _short(models: typing.Sequence[str]) -> str:
    shown = ", ".join(models[:_MODELS_SHOWN])
    more = len(models) - _MODELS_SHOWN
    return shown + (f" (+{more} more)" if more > 0 else "")


def _context(caps: typing.Optional[typing.Mapping[str, typing.Any]]) -> str:
    if not caps or not caps.get("context_length"):
        return ""
    size = int(caps["context_length"])
    return f"; context {size:,} tokens" + (" (assumed)" if caps.get("context_source") == "assumed" else "")


def lines(report: typing.Mapping[str, typing.Any]) -> typing.List[str]:
    """The servers section as report lines, for `emit`."""
    out: typing.List[str] = []
    found = report.get("found") or []
    if not found:
        out.append(f"servers    {report.get('problem') or 'none found'}")
        out.extend(f"           fix: {fix}" for fix in report.get("fixes") or [])
        return out
    out.append(f"servers    {len(found)} found" + ("" if report.get("checked") == "this machine" else f" at {report['checked']}"))
    for entry in found:
        version = f" {entry['version']}" if entry.get("version") else ""
        out.append(f"  {entry['name']}{version}   {entry['base_url']}")
        if entry["models"]:
            out.append(f"           models: {_short(entry['models'])}")
        if entry["can"] or entry.get("capabilities"):
            out.append("           can: " + (", ".join(entry["can"]) or "plain chat") + _context(entry.get("capabilities")))
        own_gaps = [item for item in entry["lacks"] if item not in _ENGINE_EXTRAS]
        if own_gaps:
            out.append("           cannot: " + "; ".join(own_gaps))
        if entry.get("oragon_adds"):
            out.append("           Oragon's engine adds: " + ", ".join(entry["oragon_adds"]))
        # Where models run is said once, in the hardware readout.
        out.extend(f"           WARNING: {warning}" for warning in entry["warnings"])
        out.extend(f"           fix: {fix}" for fix in entry["fixes"])
    out.extend(f"           {fix}" for fix in report.get("fixes") or [])
    return out


__all__ = ["check", "check_server", "lines"]
