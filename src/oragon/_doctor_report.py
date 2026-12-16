"""`python -m oragon doctor --report FILE`: a file to attach to an issue.

One JSON document about each model server found (or the one given): its
runtime and version, the runtime profile the SDK read, what probing found,
and where the two disagree. With `--deep`, also the contract checks from
`oragon.runtimes.contract` (a few one-token requests per server), so a
contributor fixing a profile can show what the server really did.

The file is written where the caller says and nowhere else. Nothing is sent
anywhere: no key, no prompt of the user's, no answer goes in it.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import typing
import urllib.parse
from pathlib import Path

from ._logging import logger as _root_logger

log = _root_logger.getChild("doctor")

#: Bumped when a field changes meaning, so a reader can tell.
REPORT_VERSION = 1


def _no_userinfo(url: typing.Any) -> typing.Any:
    if not isinstance(url, str) or "@" not in url:
        return url
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))


def _server(entry: typing.Mapping[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    return {
        "runtime": entry.get("runtime"),
        "name": entry.get("name"),
        "base_url": _no_userinfo(entry.get("base_url")),
        "version": entry.get("version"),
        "models": list(entry.get("models") or []),
        "profile": entry.get("profile"),
        "probed": entry.get("capabilities"),
        "disagreements": list(entry.get("disagreements") or []),
        "warnings": list(entry.get("warnings") or []),
    }


def build(
    servers: typing.Mapping[str, typing.Any],
    *,
    sdk_version: str,
    deep: bool = False,
    model: typing.Optional[str] = None,
    api_key: typing.Optional[str] = None,
) -> typing.Dict[str, typing.Any]:
    """The report as plain data, from doctor's servers section."""
    found = []
    for entry in servers.get("found") or []:
        row = _server(entry)
        if deep:
            row["contract"] = _contract(entry, model, api_key)
            if row["contract"] is not None:
                row["disagreements"].extend(row["contract"].get("disagreements") or [])
        found.append(row)
    return {
        "report_version": REPORT_VERSION,
        "created": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "sdk_version": sdk_version,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "checked": _no_userinfo(servers.get("checked")),
        "deep": deep,
        "servers": found,
        "problem": servers.get("problem"),
        "fixes": list(servers.get("fixes") or []),
    }


def _contract(
    entry: typing.Mapping[str, typing.Any], model: typing.Optional[str], api_key: typing.Optional[str]
) -> typing.Optional[typing.Dict[str, typing.Any]]:
    from .runtimes import contract

    models = entry.get("models") or []
    name = model if model and model in models else None
    try:
        return contract.run(str(entry.get("base_url")), model=name, api_key=api_key).to_dict()
    except Exception as exc:  # a report, never a failure
        log.warning("the contract checks could not run against %s: %s", entry.get("base_url"), exc)
        return None


def write(path: str, report: typing.Mapping[str, typing.Any]) -> Path:
    """Write `report` to `path` (atomically) and return where it went."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


__all__ = ["REPORT_VERSION", "build", "write"]
