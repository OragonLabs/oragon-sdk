"""Engine updates between SDK releases.

Each SDK release comes with an engine of its own version. On servers, Oragon
checks for a newer engine and tells you. It doesn't install anything on its
own. One command, ``python -m oragon update``, installs the update, and one
setting, ``ORAGON_ENGINE_UPDATES=1``, turns on automatic updates. Until you
install it, the server stays on its current version.

Where updates are automatic, a newer engine that works with this SDK is
downloaded in the background, beside the engine in use, and runs from the next
start. A running engine is never changed.

The first time a new engine starts, it is asked one short question with a
known answer. If it does not start, or gets that wrong where the engine before
it gets it right, the engine before it is used.

You stay in control:

- ``ORAGON_ENGINE_VERSION=0.1.18`` keeps exactly that engine.
- ``ORAGON_ENGINE_UPDATES=0`` keeps the engine this SDK release came with, and
  checks for nothing. ``ORAGON_ENGINE_UPDATES=tell`` checks and tells anywhere.
- ``ORAGON_AUTO_DOWNLOAD=0`` (the air-gap switch) reads and fetches nothing.
- In a container the engine is the image's: nothing is checked there unless
  ``ORAGON_ENGINE_UPDATES`` asks for it. ``RUN python -m oragon update`` puts
  the newest engine in the image.
- An engine you installed yourself (``ORAGON_SERVE_BIN``, ``/opt/oragon``, a
  package manager) is never replaced.

An update that fixes a security fault is said at every start, as a warning.

The list of engines is read at most once a day. Reading it sends the SDK
version and nothing about you, this machine or what you run on it. Only a paid
plan's engine needs an account to download, as the first download of it does.
Only engines Oragon signed are used.
"""

import base64
import functools
import hashlib
import json
import os
import re
import sys
import threading
import time
import typing
import urllib.request
import uuid
from pathlib import Path

from .._ed25519 import verify
from .._logging import logger as _root_logger
from .._messages import warn
from .._version import PROTOCOL_VERSION, __version__
from ..config import config
from . import engine_fetch

log = _root_logger.getChild("engine")

#: Public keys that check the list is Oragon's. With none, nothing is updated.
PUBLIC_KEYS: typing.Tuple[bytes, ...] = (
    bytes.fromhex("dacd6417afab5b595e00cb10e7f39790fd5b56724cc6d085fbf7cd1c54265c34"),
    bytes.fromhex("48b37facc5a54c3d70828148836311640baa704b11faab920f3aeef64c1d5d5d"),
)

_KIND = "oragon_engines"
_CHECK_EVERY_S = 24 * 60 * 60
_TIMEOUT_S = 10
_MOST_BYTES = 256 * 1024
# Shared with Oragon's other SDKs, beside the engines they share.
_COPY, _STATE = "updates.json", "updates-state.json"
_NO, _YES, _TELL = ("0", "false", "no", "off"), ("1", "true", "yes", "on"), ("tell", "check", "notify")
#: What installs the newest engine.
COMMAND = "python -m oragon update"

_lock = threading.Lock()
_started = False
#: The update this process started last; None for the SDK's own engine.
_running: typing.Optional[str] = None
#: The engine this process warned was unsafe, and when.
_warned: typing.Optional[typing.Tuple[str, float]] = None

Policy = typing.Dict[str, typing.Any]


# --- whether this machine is updated ---------------------------------------------


def _in_container() -> bool:
    return (os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")
            or bool(os.environ.get("KUBERNETES_SERVICE_HOST")) or bool(os.environ.get("container")))


def pinned() -> typing.Optional[str]:
    """The engine version the user asked to keep, if any."""
    return (config.engine_version or "").strip() or None


def mode() -> str:
    """How this machine is updated:

    - ``auto``: a newer engine is fetched, and runs from the next start;
    - ``tell``: a newer engine is said in the log, and installed when asked;
    - ``hold``: nothing is read or fetched, and an engine the user installed
      with `COMMAND` runs (a container, an air-gapped machine);
    - ``off``: the engine this SDK came with, whatever else is here.
    """
    from .download import auto_download_enabled

    said = (config.engine_updates or "").strip().lower()
    if not PUBLIC_KEYS or config.serve_bin or said in _NO:
        return "off"
    if not auto_download_enabled():
        return "hold"
    if said in _TELL:
        return "tell"
    if said in _YES or pinned() is not None:
        return "auto"
    if _in_container():
        return "hold"
    # Linux is where Oragon runs as a server, under someone's change control.
    return "auto" if sys.platform == "darwin" else "tell"


def enabled() -> bool:
    """Whether this machine reads the list of engines by itself."""
    return mode() in ("auto", "tell")


# --- the copy on this machine ------------------------------------------------------


def _folder() -> Path:
    return engine_fetch.engine_dir("free").parent


def _read(name: str) -> typing.Dict[str, typing.Any]:
    try:
        found = json.loads((_folder() / name).read_bytes())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _keep(name: str, value: typing.Dict[str, typing.Any]) -> None:
    path = _folder() / name
    staged = path.with_name(f".{name}.{os.getpid()}.{threading.get_ident()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        staged.write_text(json.dumps(value))
        staged.replace(path)
    except OSError as exc:
        log.debug("could not keep %s: %s", name, exc)


def _change_state(change: typing.Callable[[typing.Dict[str, typing.Any]], None]) -> None:
    """Read, change and keep the state file, one thread of this process at a time."""
    with _lock:
        state = _read(_STATE)
        change(state)
        _keep(_STATE, state)


def _names(state: typing.Dict[str, typing.Any], field: str) -> typing.List[str]:
    value = state.get(field)
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _number(version: typing.Any) -> typing.Optional[typing.Tuple[int, ...]]:
    parts = version.split(".") if isinstance(version, str) else []
    if len(parts) != 3 or not all(p.isascii() and p.isdigit() and len(p) <= 6 for p in parts):
        return None
    return tuple(int(p) for p in parts)


@functools.lru_cache(maxsize=4)
def _signed(keys: typing.Tuple[bytes, ...], payload: bytes, signature: bytes) -> bool:
    return any(verify(key, payload, signature) for key in keys)


def _verified(document: typing.Any) -> typing.Optional[Policy]:
    """The policy in what the server served, when Oragon signed it."""
    try:
        payload = base64.b64decode(document["payload"], validate=True)
        signature = base64.b64decode(document["signature"], validate=True)
        if not _signed(PUBLIC_KEYS, payload, signature):
            return None
        body = json.loads(payload)
    except (ValueError, TypeError, KeyError):
        return None
    if not (isinstance(body, dict) and body.get("kind") == _KIND and isinstance(body.get("issued_at"), int)):
        return None
    rollout = document.get("rollout")

    def items(field: str) -> typing.List[typing.Dict[str, typing.Any]]:
        value = body.get(field)
        return [i for i in value if isinstance(i, dict) and _number(i.get("version"))] if isinstance(value, list) else []

    return {
        "issued_at": body["issued_at"],
        "updates": sorted((u for u in items("updates") if isinstance(u.get("packages"), dict)),
                          key=lambda u: _number(u["version"]) or (), reverse=True),
        "blocked": {b["version"]: b for b in items("blocked")},
        "rollout": {v: p for v, p in (rollout.items() if isinstance(rollout, dict) else ())
                    if isinstance(p, int) and not isinstance(p, bool)},
    }


def _policy() -> typing.Optional[Policy]:
    return _verified(_read(_COPY))


# --- which engine ------------------------------------------------------------------


def _share(version: str, state: typing.Dict[str, typing.Any]) -> int:
    """This machine's place, 0 to 99, in the gradual release of `version`,
    from a random number that stays here."""
    return int(hashlib.sha256(f"{state.get('seed')}:{version}".encode()).hexdigest()[:8], 16) % 100


def _sha256(update: typing.Dict[str, typing.Any], which: str) -> typing.Optional[str]:
    where = engine_fetch.platform_name()
    sha = update["packages"].get(f"oragon-engine-{which}-{where}") if where else None
    return sha.lower() if isinstance(sha, str) and len(sha) == 64 else None


def _offers(policy: Policy, which: str, *, retry: bool = False) -> typing.Iterator[
        typing.Tuple[typing.Dict[str, typing.Any], str]]:
    """(update, SHA-256) of each engine that could run here, newest first;
    `retry` for the ones that failed here before as well."""
    failed = [] if retry else _names(_read(_STATE), "failed")
    for update in policy["updates"]:
        sha = _sha256(update, which)
        if sha is not None and update.get("protocol") == PROTOCOL_VERSION and update["version"] not in failed:
            yield update, sha


def _offered(policy: Policy, which: str, *, everyone: bool = False,
             retry: bool = False) -> typing.Optional[typing.Tuple[str, str]]:
    """(version, SHA-256) of the newest engine offered to this machine;
    `everyone` for one a person asks for, whatever this machine's turn."""
    state = _read(_STATE)
    own = _number(engine_fetch.ENGINE_VERSION) or ()
    withdrawn = engine_fetch.ENGINE_VERSION in policy["blocked"]
    for update, sha in _offers(policy, which, retry=retry):
        version = update["version"]
        # Only ever newer than the engine this SDK was made with: an older one
        # may lack what the SDK asks of it.
        if (_number(version) or ()) <= own or version in policy["blocked"]:
            continue
        percent = policy["rollout"].get(version, 0)
        if percent > 0 and (everyone or withdrawn or version == _chosen()
                            or (isinstance(state.get("seed"), str) and _share(version, state) < percent)):
            return version, sha
    return None


def _wanted(policy: Policy, which: str) -> typing.Optional[typing.Tuple[str, str]]:
    """(version, SHA-256) of the engine to have here without being asked: the
    pinned one, or the newest where updates are automatic."""
    keep = pinned()
    if keep is not None:
        return next(((keep, sha) for update, sha in _offers(policy, which) if update["version"] == keep), None)
    return _offered(policy, which) if mode() == "auto" else None


def _chosen() -> typing.Optional[str]:
    """The version a person installed with `COMMAND`, while it is newer than
    the SDK's own and speaks to this SDK."""
    chosen = _read(_STATE).get("chosen")
    if not isinstance(chosen, dict) or chosen.get("protocol") != PROTOCOL_VERSION:
        return None
    version = chosen.get("version")
    newer = (_number(version) or ()) > (_number(engine_fetch.ENGINE_VERSION) or ())
    return version if newer and version not in _names(_read(_STATE), "failed") else None


def _runs(policy: typing.Optional[Policy], which: str) -> typing.Optional[str]:
    """The version that runs in place of the SDK's own, if it is installed."""
    if mode() != "auto" and pinned() is None:
        # A person's choice stays until they change it, whatever we publish.
        return _chosen()
    wanted = _wanted(policy, which) if policy is not None else None
    return wanted[0] if wanted is not None else None


def _tier_of(engine: Path) -> str:
    return "pro" if engine.parent.name.endswith("-pro") else "free"


def _ours(engine: Path) -> bool:
    """Whether the SDK put this engine here, rather than the user."""
    engine = Path(engine)
    return engine == engine_fetch.bundled() or engine.parent.parent == _folder()


def in_place_of(engine: Path) -> Path:
    """The engine that runs instead of `engine` (the SDK's own), when an
    update is here for it; else `engine`. Fetches nothing."""
    if mode() == "off" or not _ours(engine):
        return engine
    which = _tier_of(engine)
    version = _runs(_policy(), which)
    return (engine_fetch.installed(which, version=version) if version else None) or engine


def choose(engine: Path) -> Path:
    """`in_place_of(engine)`, for a start, with what the user should know said
    in the log. A pinned engine, and where updates are automatic the one that
    replaces a withdrawn engine, is fetched now. When it cannot be, the engine
    that is here runs."""
    if mode() == "off" or not _ours(engine):
        return engine
    policy, which = _policy(), _tier_of(engine)
    keep, chosen = pinned(), in_place_of(engine)
    wanted = _wanted(policy, which) if policy is not None and enabled() else None
    if policy is not None and wanted is not None and _version_at(chosen) != wanted[0] and (
        keep is not None or engine_fetch.ENGINE_VERSION in policy["blocked"]
    ):
        try:
            chosen = engine_fetch.fetch(which=which, version=wanted[0], sha256=wanted[1])
        except Exception as problem:  # noqa: BLE001 - offline, disk full: the engine here runs, said below
            log.debug("engine %s could not be fetched now: %s", wanted[0], problem)
    version = _version_at(chosen) or engine_fetch.ENGINE_VERSION
    if keep is not None and version != keep:
        warn(log, "engine_pin_unavailable", "engine %s (ORAGON_ENGINE_VERSION) is not available, so engine %s runs",
             keep, version)
    if version != engine_fetch.ENGINE_VERSION:
        _say_updated(version)
    if policy is not None:
        _tell(policy, which, version)
    return chosen


def _once(field: str, version: str) -> bool:
    """Whether `version` was not said under `field` yet; it is now."""
    if version in _names(_read(_STATE), field):
        return False
    _change_state(lambda state: state.update({field: [*_names(state, field), version][-20:]}))
    return True


def _say_updated(version: str) -> None:
    if version != _chosen() and _once("told", version):
        warn(log, "engine_updated", "Oragon's engine was updated from %s to %s. To keep the engine this SDK came with, "
             "set ORAGON_ENGINE_UPDATES=0", engine_fetch.ENGINE_VERSION, version)


def _why(policy: Policy, running: str) -> typing.Optional[str]:
    """What is unsafe in the engine that runs, in Oragon's words; None when
    nothing newer fixes a security fault in it."""
    withdrawn = policy["blocked"].get(running)
    if withdrawn is not None and withdrawn.get("severity") == "security":
        return _text(withdrawn.get("reason")) or "a security fault was found in it"
    for update in policy["updates"]:
        if (_number(update["version"]) or ()) > (_number(running) or ()) and _text(update.get("security")) \
                and policy["rollout"].get(update["version"], 0) > 0:
            return _text(update["security"])
    return None


def _text(value: typing.Any) -> typing.Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _how(policy: Policy, which: str, running: str) -> str:
    """What to do to leave engine `running`, as a sentence."""
    offered = _offered(policy, which, everyone=True)
    if offered is None or (_number(offered[0]) or ()) <= (_number(running) or ()):
        return "Move to the newest release: pip install --upgrade oragon"
    if pinned() is not None:
        return f"To install the fix, set ORAGON_ENGINE_VERSION={offered[0]} and restart your program"
    if mode() == "auto" and engine_fetch.installed(which, version=offered[0]) is not None:
        return f"Engine {offered[0]} is downloaded: restart your program to run it"
    return f"To install engine {offered[0]}, run: {COMMAND}  and then restart your program"


def _tell(policy: Policy, which: str, running: str) -> None:
    """What to know about engine `running`: a security fault loudly, every
    time; a withdrawn engine as a warning; an ordinary update once, quietly."""
    global _warned
    unsafe = _why(policy, running)
    if unsafe is not None:
        now = time.monotonic()
        if _warned is not None and _warned[0] == running and now - _warned[1] < _CHECK_EVERY_S:
            return  # said already by this process today
        _warned = running, now
        warn(log, "engine_security_update", "SECURITY: this machine runs Oragon engine %s, and a newer engine fixes "
             "a security fault in it: %s. %s", running, unsafe.rstrip("."), _how(policy, which, running))
        return
    withdrawn = policy["blocked"].get(running)
    if withdrawn is not None:
        warn(log, "engine_withdrawn", "Oragon withdrew engine %s: %s. %s", running,
             (_text(withdrawn.get("reason")) or "a fault was found in it").rstrip("."), _how(policy, which, running))
        return
    offered = _offered(policy, which) if mode() == "tell" and pinned() is None else None
    if offered is not None and (_number(offered[0]) or ()) > (_number(running) or ()) and _once("offered", offered[0]):
        notes = next((_text(u.get("notes")) for u in policy["updates"] if u["version"] == offered[0]), None)
        log.info("Oragon engine %s is available%s. This machine stays on %s until you run: %s", offered[0],
                 f" ({notes.rstrip('.')})" if notes else "", running, COMMAND)


# --- installed by a person -----------------------------------------------------------


class UpdatesOffError(Exception):
    """Why `install` cannot install anything here, in words."""


def newest(engine: Path) -> typing.Optional[str]:
    """Ask Oragon now for the newest engine in place of `engine`: its version,
    or None when the engine here is the newest. OSError when Oragon's server
    cannot be reached; `UpdatesOffError` where nothing may be installed."""
    if config.serve_bin or (PUBLIC_KEYS and not _ours(engine)):
        raise UpdatesOffError(f"this machine runs an engine you installed yourself ({engine}), so it is yours to update")
    if (config.engine_updates or "").strip().lower() in _NO:
        raise UpdatesOffError("ORAGON_ENGINE_UPDATES=0 is set, so this machine keeps the engine its SDK came with")
    if pinned() is not None:
        raise UpdatesOffError(f"ORAGON_ENGINE_VERSION={pinned()} is set, so this machine keeps that engine")
    if not PUBLIC_KEYS:
        return None
    if not _refresh(time.time()):
        raise OSError("Oragon's server could not be reached")
    policy = _policy()
    # Asked for again, an engine that failed here before gets another try.
    offered = _offered(policy, _tier_of(engine), everyone=True, retry=True) if policy is not None else None
    running = _version_at(in_place_of(engine)) or engine_fetch.ENGINE_VERSION
    return offered[0] if offered is not None and (_number(offered[0]) or ()) > (_number(running) or ()) else None


def install(engine: Path, version: str, progress: typing.Any = None) -> Path:
    """Fetch engine `version`, which `newest` named, and run it from the next
    start until a newer one is installed."""
    policy, which = _policy(), _tier_of(engine)
    offered = _offered(policy, which, everyone=True, retry=True) if policy is not None else None
    if offered is None or offered[0] != version:
        raise UpdatesOffError(f"engine {version} is no longer offered; run the command again")
    placed = engine_fetch.fetch(which=which, version=version, sha256=offered[1], progress=progress)
    _change_state(lambda state: state.update(
        chosen={"version": version, "protocol": PROTOCOL_VERSION},
        failed=[v for v in _names(state, "failed") if v != version]))
    return placed


# --- a new engine that does not start, or answers wrongly -----------------------------


def _version_at(engine: Path) -> typing.Optional[str]:
    """The version of the update at `engine`; None for any other engine."""
    if Path(engine).parent.parent != _folder():
        return None
    version = engine.parent.name.rpartition("-")[0]
    return version if version != engine_fetch.ENGINE_VERSION and _number(version) else None


def version_of(engine: Path) -> str:
    """The version of the engine the SDK keeps at `engine`."""
    return _version_at(engine) or engine_fetch.ENGINE_VERSION


def set_aside(engine: Path, why: str = "did not start on this machine") -> bool:
    """An update that did not work: not used again on this machine. False
    when `engine` is not an update, or is the version the user pinned."""
    version = _version_at(engine)
    if version is None or version == pinned():
        return False
    _change_state(lambda state: state.update(failed=[*_names(state, "failed"), version][-20:]))
    warn(log, "engine_update_failed", "engine %s %s, so the engine before it runs", version, why)
    return True


def unusable(engine: Path) -> bool:
    """Whether `engine` is an update that was set aside on this machine."""
    return _version_at(engine) in _names(_read(_STATE), "failed")


#: One question with a known answer, asked of a new engine before it is trusted.
QUESTION: typing.Dict[str, typing.Any] = {
    "messages": [{"role": "user", "content": "What is 2 + 3? Reply with the number only."}],
    "max_tokens": 64, "temperature": 0.0, "stream": False,
}


def answered(text: typing.Any) -> bool:
    """Whether `text` answers `QUESTION`."""
    return isinstance(text, str) and re.search(r"(?<![\d.])5(?![\d]|\.\d)", text) is not None


def unproven(engine: typing.Optional[Path]) -> bool:
    """Whether `engine` is an update that has not answered `QUESTION` yet."""
    version = _version_at(engine) if engine is not None else None
    return version is not None and version not in _names(_read(_STATE), "proven")


def proven(engine: Path) -> None:
    """`engine` is trusted from now on: it answered, or the question says
    nothing of it, as the engine before it gets this model's answer wrong too."""
    version = _version_at(engine)
    if version is not None:
        _once("proven", version)


def forgive(engine: Path) -> None:
    """The engine before it did not start either: the update was not why."""
    version = _version_at(engine)
    _change_state(lambda state: state.update(failed=[v for v in _names(state, "failed") if v != version]))


# --- the daily look --------------------------------------------------------------------


def watch(engine: Path) -> None:
    """In the background, once a day: read the policy, and fetch the engine it
    gives this machine for the next start, or say that there is one."""
    global _started, _running
    if not enabled() or not _ours(engine):
        return
    with _lock:
        _running = _version_at(engine)
        if _started:
            return
        _started = True
    try:
        threading.Thread(target=_background, args=(_tier_of(engine),), name="oragon-engine-updates", daemon=True).start()
    except RuntimeError as exc:  # no thread to be had: tried again by the next process
        log.debug("engine updates are not read in this process: %s", exc)


def _background(which: str) -> None:
    while True:
        _look(which)
        # A server may run for months: its next start has the update ready.
        time.sleep(_CHECK_EVERY_S + 60)


def _look(which: str) -> None:
    try:
        checked = _read(_STATE).get("checked_at")
        now = time.time()
        due = not isinstance(checked, (int, float)) or not 0 <= now - checked < _CHECK_EVERY_S
        if due:
            _refresh(now)
        policy = _policy() if enabled() else None
        if policy is None:
            return
        wanted = _wanted(policy, which)
        if wanted is not None and engine_fetch.installed(which, version=wanted[0]) is None:
            engine_fetch.fetch(which=which, version=wanted[0], sha256=wanted[1])
        if due:
            # A server may not start again for months: it hears of a fix the
            # day it is published, not at its next start.
            _tell(policy, which, _running or engine_fetch.ENGINE_VERSION)
    except Exception as exc:  # noqa: BLE001 - whatever happens here, the engine in use stays
        log.debug("no engine update today: %s", exc)


def _refresh(now: float) -> bool:
    """Read the list now. False when it could not be read."""
    try:
        document = _fetch()
    except (OSError, ValueError) as exc:
        log.debug("the engine policy could not be read: %s", exc)
        document = None

    # After the answer, so a short command that ended first is not the day's look.
    def mark(state: typing.Dict[str, typing.Any]) -> None:
        state["checked_at"] = now
        if not isinstance(state.get("seed"), str):
            state["seed"] = uuid.uuid4().hex

    _change_state(mark)
    fresh = _verified(document)
    if fresh is None:
        return False
    held = _verified(_read(_COPY))
    # An older one, replayed, never replaces a newer; the same one may bring a
    # new rollout.
    if held is None or fresh["issued_at"] >= held["issued_at"]:
        _keep(_COPY, typing.cast(typing.Dict[str, typing.Any], document))
    return True


def _fetch() -> typing.Any:
    from .._licensing import ORAGON_SERVER, _require_transport_security

    server = os.environ.get("ORAGON_LICENSE_SERVER") or ORAGON_SERVER
    _require_transport_security(server)
    request = urllib.request.Request(server.rstrip("/") + "/v1/engines/updates",
                                     headers={"User-Agent": f"oragon-python/{__version__}"})
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as answer:
        raw = answer.read(_MOST_BYTES + 1)
    return json.loads(raw) if len(raw) <= _MOST_BYTES else None
