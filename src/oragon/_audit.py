"""Audit export: the usage ledger, in a shape an audit system ingests.

The ledger the engine writes is the record of what this deployment did:
one line per finished request, when, which model, for which tenant, which
request id, how many tokens, how it finished. Never the text. Each line is
HMAC-chained to the one before it, so the file is tamper-evident to the
licence server, which holds the key. This module reads it and rewrites it in
two shapes:

- **JSON lines**, one object per record, the body fields flattened with the
  chain fields (`prev`, `mac`) kept so the export can be verified later
  against the server's copy.
- **CEF** (Common Event Format), the line shape SIEM products import: a
  fixed header, then key=value extensions using the standard field names
  where one exists.

What this does not do, stated so nobody expects it: it does not verify the
chain. The key lives in the licence server, on purpose, so
verification is the server's job at check-in. And it reads what is *here*:
check-in uploads the ledger and starts a fresh one, so the complete history
of a deployment is on the server, and this is the part since the last
check-in.
"""

from __future__ import annotations

import json
import time
import typing

from ._logging import emit, logger as _root_logger
from ._messages import warn
from ._version import __version__

log = _root_logger.getChild("audit")

_CEF_HEADER = "CEF:0|Oragon Labs|Oragon|{version}|generation|Model generation|1|"


def _records(since_days: typing.Optional[float]) -> typing.List[dict]:
    from ._licensing import _ledger_path, unsent_lines

    cutoff = time.time() - since_days * 86_400 if since_days else None
    records: typing.List[dict] = []
    # Includes any records an upload has taken aside and not yet sent.
    for line in unsent_lines(_ledger_path()):
        try:
            envelope = json.loads(line)
        except ValueError:
            warn(log, "ledger_line_unreadable", "skipped a ledger line that is not JSON")
            continue
        body = envelope.get("body") if isinstance(envelope, dict) else None
        if not isinstance(body, dict):
            warn(log, "ledger_line_empty", "skipped a ledger line with no record in it")
            continue
        if cutoff is not None and int(body.get("ts", 0) or 0) < cutoff:
            continue
        record = dict(body)
        record["prev"] = envelope.get("prev")
        record["mac"] = envelope.get("mac")
        records.append(record)
    return records


def _cef_escape(value: object) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("=", "\\=").replace("\n", " ").replace("\r", " ")


def _as_cef(record: dict) -> str:
    """One CEF line. Standard names where they fit (`rt`, `suser`, `outcome`),
    custom strings and numbers with their labels for the rest."""
    extensions = [
        ("rt", int(record.get("ts", 0) or 0) * 1000),
        ("suser", record.get("tenant") or ""),
        ("outcome", record.get("finish") or ""),
        ("cs1Label", "request"),
        ("cs1", record.get("request") or ""),
        ("cs2Label", "model"),
        ("cs2", record.get("model") or ""),
        ("cs3Label", "customer"),
        ("cs3", record.get("customer") or ""),
        ("cs4Label", "mac"),
        ("cs4", record.get("mac") or ""),
        ("cn1Label", "promptTokens"),
        ("cn1", int(record.get("prompt_tokens", 0) or 0)),
        ("cn2Label", "completionTokens"),
        ("cn2", int(record.get("completion_tokens", 0) or 0)),
    ]
    return _CEF_HEADER.format(version=__version__) + " ".join(
        f"{key}={_cef_escape(value)}" for key, value in extensions
    )


def export(fmt: str, out: typing.Optional[str], since_days: typing.Optional[float]) -> int:
    records = _records(since_days)
    if fmt == "cef":
        lines = [_as_cef(record) for record in records]
    else:
        lines = [json.dumps(record, sort_keys=True) for record in records]

    if out:
        with open(out, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line + "\n")
        log.info("wrote %d record(s) to %s", len(lines), out)
    else:
        for line in lines:
            emit(line)
    if not records:
        log.info(
            "no usage records here. A paid plan's engine keeps them and uploads them "
            "about once a day, so the full history is on the licence server; a free "
            "plan keeps none (its usage is the free check-in: python -m oragon status)"
        )
    return 0
