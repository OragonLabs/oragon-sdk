"""Oragon's messages: the wording of errors and warnings, and announcements,
published by Oragon for every installed copy, without an SDK release.

What the SDK does stays in code: which errors there are, their codes, which
are retryable. Only what a person reads comes from here, and only when Oragon
published it; otherwise the SDK's own wording is used, so a machine that never
reaches Oragon (air-gapped, offline, ORAGON_AUTO_DOWNLOAD=0) works exactly as
before.

The download service serves `GET /v1/messages`:

    {"payload": "<base64 of a UTF-8 JSON object>", "signature": "<base64 Ed25519>"}

signed with Oragon's messages key (`PUBLIC_KEY` below verifies it; the
private half never leaves Oragon). A copy that does not verify is ignored, so
nobody on the network, and no one who took over a host, can put words in
front of users. The payload:

    {"kind": "oragon_messages", "issued_at": <unix seconds>,
     "messages": {"<code>": "<text; {detail} is the SDK's own message>"},
     "announcements": [{"id": "...", "text": "...", "level": "info"|"notice",
                        "to": "everyone"|"without_account"|"with_account",
                        "sdk": "python"|"rust", "sdk_from": "0.1.8", "sdk_below": "0.2.0",
                        "platforms": ["linux", "darwin", "win32"],
                        "from": <unix seconds>, "until": <unix seconds>}]}

Nothing here ever runs on the caller's thread but a lookup in memory: reading
the copy on this machine, checking its signature, showing announcements and the
day's fetch all happen on one background thread, so a slow disk, a slow or
absent network, or a server that never answers slows nothing. Until that
thread has read the copy (a few milliseconds), the SDK's own wording is used.
The copy is read at most once a day from Oragon and kept beside the SDK's
settings; an older copy never replaces a newer one. Each announcement is logged
once per computer, at INFO (seen only where the application turned logging on)
unless Oragon marked it `"level": "notice"`, which logs a WARNING: kept for
what a developer must know. ORAGON_ANNOUNCEMENTS=0 shows none.
"""

import base64
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import typing
import urllib.request
from pathlib import Path

from ._ed25519 import verify
from ._logging import logger as _root_logger
from ._version import __version__

log = _root_logger.getChild("messages")

#: Oragon's messages key, public half: it only checks signatures.
PUBLIC_KEY = bytes.fromhex("bc81f0b52dffd2f7bbd0a61bd67047dacb18d923a7c0a2d55039a0b24c28f5e9")
_KIND = "oragon_messages"
#: Which SDK this is, for announcements meant for one of them (the Rust SDK
#: reads the same copy, and its versions are its own).
_SDK = "python"
_CHECK_EVERY_S = 24 * 60 * 60
_TIMEOUT_S = 10
_MOST_BYTES = 256 * 1024
_TEXT_MOST = 2000
_ANNOUNCEMENTS_MOST = 20
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_VERSION = re.compile(r"\d{1,6}(\.\d{1,6}){0,3}")

_lock = threading.Lock()
_payload: typing.Optional[typing.Dict[str, typing.Any]] = None
_started = False
_EMPTY: typing.Dict[str, typing.Any] = {}


def worded(code: typing.Optional[str], detail: str) -> str:
    """`detail` (the SDK's or engine's own message for `code`) as Oragon
    words it now; `detail` itself when Oragon published nothing for it."""
    text = _current().get("messages", {}).get(code) if code else None
    if not isinstance(text, str):
        return detail
    return text.replace("{detail}", detail).replace("{code}", code or "")


def warn(logger: logging.Logger, code: str, message: str, *args: typing.Any) -> None:
    """Log a warning with the stable `code`, in Oragon's current wording."""
    logger.warning("%s", worded(code, message % args if args else message))


def start() -> None:
    """Once per process, on a background thread: read the copy on this
    machine, show what is due, and fetch a newer one when the day's check is
    due. The caller's thread only starts that thread."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    try:
        threading.Thread(target=_background, name="oragon-messages", daemon=True).start()
    except RuntimeError as exc:  # no thread to be had: the SDK's own words stay
        log.debug("Oragon's messages are not read in this process: %s", exc)


def _background() -> None:
    try:
        _announce(_load())
        if _fetch_allowed() and _due():
            _refresh()
    except Exception as exc:  # whatever happens here, the SDK's own words stay
        log.debug("Oragon's messages could not be read: %s", exc)


# --- the copy on this machine ----------------------------------------------------


def _folder() -> Path:
    from ._licensing import _config_dir

    return _config_dir()


def _current() -> typing.Dict[str, typing.Any]:
    """The copy held in memory: never a disk read, never a wait."""
    return _payload or _EMPTY


def _load() -> typing.Dict[str, typing.Any]:
    """Read the copy on this machine (never under the lock) and hold it,
    unless a newer one is already held. Its signature is checked once, when
    the copy is new to this machine (in pure Python, about 15 ms of CPU);
    after that, a fingerprint of the file (microseconds) says it is the copy
    already checked."""
    global _payload
    try:
        raw = (_folder() / "messages.json").read_bytes()
    except OSError:
        raw = None
    saved = None
    if raw is not None:
        state = _state()
        known = state.get("verified") == _fingerprint(raw)
        saved = _verified(raw, checked=known)
        if saved is not None and not known:
            state["verified"] = _fingerprint(raw)
            _save_state(state)
    with _lock:
        if saved is not None and saved["issued_at"] >= (_payload or _EMPTY).get("issued_at", 0):
            _payload = saved
        return _payload or _EMPTY


def _fingerprint(raw: bytes) -> str:
    """Names a copy checked against this key: kept in the state file, so the
    signature is not checked again at every start."""
    return hashlib.sha256(PUBLIC_KEY + raw).hexdigest()


def _verified(raw: bytes, checked: bool = False) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """The payload of a signed copy, checked (unless `checked` says this very
    copy already was); None for anything else."""
    try:
        document = json.loads(raw)
        payload = base64.b64decode(document["payload"], validate=True)
        signature = base64.b64decode(document["signature"], validate=True)
    except (ValueError, TypeError, KeyError):
        return None
    if not (checked or verify(PUBLIC_KEY, payload, signature)):
        return None
    try:
        body = json.loads(payload)
    except ValueError:
        return None
    if not (isinstance(body, dict) and body.get("kind") == _KIND and isinstance(body.get("issued_at"), int)):
        return None
    messages = body.get("messages")
    announcements = body.get("announcements")
    return {
        "issued_at": body["issued_at"],
        "messages": {code: text for code, text in (messages.items() if isinstance(messages, dict) else ())
                     if isinstance(code, str) and _CODE.fullmatch(code) and _text(text)},
        "announcements": [a for a in (announcements if isinstance(announcements, list) else ())
                          if isinstance(a, dict) and isinstance(a.get("id"), str) and _ID.fullmatch(a["id"])
                          and _text(a.get("text"))][:_ANNOUNCEMENTS_MOST],
    }


def _text(value: typing.Any) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= _TEXT_MOST


# --- fetching -------------------------------------------------------------------


def _fetch_allowed() -> bool:
    from .local.download import auto_download_enabled

    return auto_download_enabled()


def _state() -> typing.Dict[str, typing.Any]:
    try:
        state = json.loads((_folder() / "messages-state.json").read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _save_state(state: typing.Dict[str, typing.Any]) -> None:
    _write(_folder() / "messages-state.json", json.dumps(state).encode())


def _write(path: Path, data: bytes) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f".{path.name}.{os.getpid()}")
        staged.write_bytes(data)
        staged.replace(path)
    except OSError as exc:
        log.debug("could not keep %s: %s", path.name, exc)


def _due() -> bool:
    checked = _state().get("checked_at")
    return not isinstance(checked, (int, float)) or time.time() - checked >= _CHECK_EVERY_S


def _fetch() -> typing.Optional[bytes]:
    """The signed copy the download service serves; None when unreachable."""
    from ._licensing import _require_transport_security, models_server

    server = models_server()
    give_up = time.monotonic() + _TIMEOUT_S
    try:
        _require_transport_security(server)
        request = urllib.request.Request(server.rstrip("/") + "/v1/messages",
                                         headers={"User-Agent": f"oragon-python/{__version__}"})
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as answer:
            chunks, size = [], 0
            # A server that trickles its answer is given up on, as one that
            # never answers is.
            while size <= _MOST_BYTES and time.monotonic() < give_up:
                chunk = answer.read1(16 * 1024)  # what has arrived, never waiting for more
                if not chunk:
                    return b"".join(chunks)
                chunks.append(chunk)
                size += len(chunk)
            return None
    except Exception as exc:  # unreachable, refused, plain HTTP: the copy here stays
        log.debug("Oragon's messages could not be read: %s", exc)
        return None


def _refresh() -> None:
    global _payload
    raw = _fetch()
    state = _state()
    state["checked_at"] = time.time()
    _save_state(state)
    fresh = _verified(raw) if raw is not None and len(raw) <= _MOST_BYTES else None
    if fresh is None:
        return
    with _lock:
        held = _payload or {}
        if fresh["issued_at"] < held.get("issued_at", 0):
            return  # an older copy, replayed: the newer one stays
        _payload = fresh
    _write(_folder() / "messages.json", raw)
    state = _state()
    state["verified"] = _fingerprint(raw)
    _save_state(state)
    _announce(fresh)


# --- announcements --------------------------------------------------------------


def _announce(payload: typing.Dict[str, typing.Any]) -> None:
    if os.environ.get("ORAGON_ANNOUNCEMENTS", "").strip().lower() in ("0", "false", "no", "off"):
        return
    due = [a for a in payload.get("announcements", ()) if _for_this_machine(a)]
    if not due:
        return
    state = _state()
    shown = [i for i in state.get("shown", ()) if isinstance(i, str)]
    for announcement in due:
        if announcement["id"] in shown:
            continue
        level = logging.WARNING if announcement.get("level") == "notice" else logging.INFO
        log.log(level, "Oragon: %s", announcement["text"].strip())
        shown.append(announcement["id"])
    state["shown"] = shown[-200:]
    _save_state(state)


def _for_this_machine(announcement: typing.Dict[str, typing.Any]) -> bool:
    now = time.time()
    starts, ends = announcement.get("from"), announcement.get("until")
    if isinstance(starts, (int, float)) and now < starts:
        return False
    if isinstance(ends, (int, float)) and now >= ends:
        return False
    platforms = announcement.get("platforms")
    if isinstance(platforms, list) and platforms and not any(sys.platform.startswith(str(p)) for p in platforms):
        return False
    sdk = announcement.get("sdk")
    if isinstance(sdk, str) and sdk != _SDK:
        return False
    this = _version(__version__)
    lowest, below = _version(announcement.get("sdk_from")), _version(announcement.get("sdk_below"))
    if this is not None and ((lowest is not None and this < lowest) or (below is not None and this >= below)):
        return False
    audience = announcement.get("to", "everyone")
    if audience in ("with_account", "without_account"):
        from ._licensing import load_credentials

        has_account = load_credentials() is not None
        return has_account == (audience == "with_account")
    return audience == "everyone"


def _version(text: typing.Any) -> typing.Optional[typing.Tuple[int, ...]]:
    if not (isinstance(text, str) and _VERSION.fullmatch(text.strip())):
        return None
    parts = [int(n) for n in text.strip().split(".")]
    return tuple(parts + [0] * (4 - len(parts)))
