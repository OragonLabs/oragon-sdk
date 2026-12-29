"""The free tier's check-in, on the client: carry bytes between engine and server.

The engine makes the request and reads the reply (`serve --checkin-request` /
`--checkin-accept`), so this module decides nothing. It only chooses *when* to
check in, posts what the engine made (with the account key it runs with, to
the server that issued it), and hands back what the server said.
"""

import hashlib
import json
import os
import random
import subprocess
import threading
import time
import typing
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import _consent, _licensing
from ._licensing import (
    ORAGON_SERVER,
    SERVER_TIMEOUT_S,
    LicenseKey,
    OnePerKey,
    _config_dir,
    engine_env,
    license_path,
    run_engine,
    upload_in_background,
)
from ._core.api_error import ApiError
from ._logging import logger as _root_logger
from ._messages import warn

log = _root_logger.getChild("checkin")

# Where free check-ins go: the Oragon server (`POST /v1/free/checkin`), the
# same service that issues licences. `_server()` reads the override.
FREE_CHECKIN_SERVER = ORAGON_SERVER

_WEEK_S = 7 * 24 * 3600
# A failed check-in waits this long, doubling to the ceiling, with jitter, so
# a server having a bad day is never hit in a tight loop.
_BACKOFF_S = 60
_BACKOFF_MAX_S = 6 * 3600
# While chat waits on a check-in (a server refusing callers until one goes
# through), the watcher tries again this soon, doubling to the cap: a
# failure at start never leaves a server refusing chat for the hour.
_WAITING_S = 10
_WAITING_MAX_S = 120
# A start whose chat needs its first check-in keeps trying for this long
# while the server cannot be reached or answers 5xx (one waking up, say),
# pausing 2 s, doubling to 15 s, so the first message finds chat ready.
_FIRST_WAIT_S = 60
_FIRST_PAUSE_S = 2
_FIRST_PAUSE_MAX_S = 15
FIRST_CHECKIN = (
    "first start on this computer: checking in with Oragon so free chat can start "
    "(usually a few seconds, up to a minute)"
)
# A new computer's usage reaches Oragon once, early: about `_EARLY_SETTLE_S`
# after its first chat tokens while the process runs (looking every
# `_EARLY_LOOK_S`), or at its next start if the process ended first, instead
# of at the next regular check-in days later. Totals only, as every check-in.
# A computer that does not chat within `_EARLY_WINDOW_S` of its first
# check-in is left to the regular schedule.
_EARLY_LOOK_S = 300
_EARLY_SETTLE_S = 600
_EARLY_WINDOW_S = 7 * 24 * 3600
# On a plan whose hours or minutes are shared: how often the watcher looks for
# a share running low, so a server answering HTTP or phone calls, whose callers
# cannot check in, has its next share before this one is spent.
_SHARE_LOOK_S = 30
# While a process runs: how often it looks at the schedule and relays the
# engine's warnings (free chat nearly used up, for example), so a server never
# stops without notice.
_WATCH_S = 3600

UNKNOWN_KEY = (
    "the Oragon server does not know this licence key ($ORAGON_LICENSE_KEY, or the one "
    "`activate` stored), so this computer is not connected to an account. Copy the key "
    "from the Devices page of your dashboard."
)
UNKNOWN_KEY_IN_CODE = (
    "the Oragon server does not know the license_key given to this client, so this "
    "computer is not connected to an account. Copy the key from the Devices page of "
    "your dashboard."
)

#: Said once per machine before its first check-in, also when the agreement
#: came from a setting or an account key and nobody was at a terminal.
NOTICE = _consent.said()
#: The same for a machine whose plan's hours and minutes are shared by all its
#: computers: it checks in to count them, and is not on the free tier.
PLAN_NOTICE = (
    "Your plan's hours and minutes are shared by all of its computers, so this computer "
    "checks in with Oragon Labs to count them. It sends usage counts and a one-way hash of "
    "its machine ID, never prompts, replies, audio or transcripts."
)

# Per licence: the machine's (None) and each key given in code have their own
# background check-in and watcher, so two clients with different keys in one
# process never hold each other up.
_running = OnePerKey()
_watching = OnePerKey()
# One check-in at a time in this process. Two at once (the weekly one in the
# background, and one for speech a caller is waiting on) would send the same
# request, and whichever reply came second would be turned away.
_one_at_a_time = threading.Lock()


def _state_path(key: typing.Optional[LicenseKey] = None) -> Path:
    # A key given in code keeps its schedule in its own folder, beside its
    # licence: other Oragon SDKs read the same file for the same key.
    return (key.folder if key is not None else _config_dir()) / "free-checkin.json"


def _read_state(key: typing.Optional[LicenseKey] = None) -> typing.Dict[str, typing.Any]:
    # Our own cache, but on a disk the user controls: wrong-typed content is
    # "nothing recorded", never an exception.
    try:
        state = json.loads(_state_path(key).read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_state(state: typing.Dict[str, typing.Any], key: typing.Optional[LicenseKey] = None) -> None:
    path = _state_path(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = path.with_suffix(".tmp")
        scratch.write_text(json.dumps(state))
        os.replace(scratch, path)
    except OSError:
        log.debug("could not record the check-in schedule at %s", path)


#: Said once per computer, the first time it starts speech (or text to
#: speech) with no account, so the account is asked for later and never as a
#: surprise. The figures are the free terms the server sets.
TRIAL_NOTICES = {
    "speech": (
        "speech is free to try: 5 hours on this computer before a free Oragon account is needed. "
        "A free account then gives 10 hours a month, shared by your computers. Speech needs the "
        "internet to start; once started it keeps working offline."
    ),
    "tts": (
        "text to speech is free for an hour of audio a month on this computer, or shared by your "
        "computers once they are connected to a free Oragon account; a plan has more. It needs the "
        "internet to start."
    ),
}
SPEECH_TRIAL_NOTICE = TRIAL_NOTICES["speech"]


def tell_speech_trial_once(key: typing.Optional[LicenseKey] = None, kind: str = "speech") -> None:
    """Say `kind`'s free terms once on this computer, unless it is already
    connected to an account or the application gives its own key."""
    if key is not None:
        return
    state = _read_state()
    told = f"{kind}_trial_told"
    if state.get("connected_key") or state.get(told):
        return
    warn(log, f"{kind}_trial", "%s", TRIAL_NOTICES[kind])
    state[told] = True
    _write_state(state)


def _number(state: typing.Dict[str, typing.Any], key: str) -> float:
    value = state.get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _on_shared_plan(status: typing.Dict[str, typing.Any]) -> bool:
    """Whether this machine draws on hours or minutes its plan's computers share."""
    return any(_number(status, f"plan_{kind}_month_ms") > 0 for kind in ("speech", "tts", "voice"))


def _announce_once(state: typing.Dict[str, typing.Any], binary: Path,
                   key: typing.Optional[LicenseKey] = None) -> None:
    """The first-run notice, logged once per machine before the first check-in:
    the plan's, on a machine the engine says draws on a plan's shared hours or
    minutes, otherwise the free tier's."""
    if state.get("noticed"):
        return
    try:
        on_plan = _on_shared_plan(status(binary, key))
    except Exception as exc:  # a status that cannot be read: the free wording
        log.debug("could not read the check-in status: %s", exc)
        on_plan = False
    if on_plan:
        warn(log, "plan_checkin_notice", "%s", PLAN_NOTICE)
    else:
        warn(log, "first_run_notice", "%s", NOTICE)
    state["noticed"] = True


def _engine_json(binary: Path, args: typing.List[str], stdin: typing.Optional[str] = None,
                 env: typing.Optional[typing.Dict[str, str]] = None) -> typing.Any:
    return json.loads(run_engine(args, binary=binary, stdin=stdin, env=env))


def _engine_step(binary: Path, args: typing.List[str], key: typing.Optional[LicenseKey],
                 stdin: typing.Optional[str] = None) -> typing.Any:
    """One check-in step run as its own engine process, on this client's
    licence: with a key given in code, the key's licence file, named, and
    none of the application's licence variables (as the client's engine is
    started). Without one, exactly as the engine always ran."""
    if key is None:
        return _engine_json(binary, args, stdin=stdin)
    return _engine_json(binary, ["--license", str(license_path(key)), *args], stdin=stdin, env=engine_env(key))


def _server() -> str:
    return os.environ.get("ORAGON_CHECKIN_SERVER") or FREE_CHECKIN_SERVER


def _origin(url: str) -> typing.Tuple[str, str, typing.Optional[int]]:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme, (parsed.hostname or "").lower(), parsed.port


def _account_key(server: str, key: typing.Optional[LicenseKey] = None) -> typing.Optional[str]:
    """The account key this check-in may bring: only to the server that
    issued it, and never over plain HTTP to another machine. A key from some
    other licence server stays with that server. `key`, a key given in code,
    comes before every other."""
    # Looked up on the module each call, never bound at import: the key is
    # whatever the licensing module answers now.
    credentials = _licensing.load_credentials(key=key)
    if credentials is None or _origin(credentials["server"]) != _origin(server):
        return None
    try:
        _licensing._require_transport_security(server)
    except Exception:  # an ApiError: plain HTTP to a remote host
        return None
    return credentials["license_key"]


def _tag(key: str) -> str:
    """Which key a check-in connected, without keeping the key itself."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _back_off(state: typing.Dict[str, typing.Any], now: float, retry_after: typing.Optional[float]) -> None:
    failures = int(_number(state, "failures")) + 1
    state["failures"] = failures
    wait = retry_after if retry_after else min(_BACKOFF_S * 2 ** (failures - 1), _BACKOFF_MAX_S)
    state["retry_at"] = now + wait * random.uniform(1.0, 1.25)
    # The server's own Retry-After is kept even by a check-in someone waits on.
    state["server_wait"] = bool(retry_after)


#: A running engine's control channel (`LocalEngine.control`): one message
#: in, its one answering event out, an error event raised.
Control = typing.Callable[[typing.Dict[str, typing.Any]], typing.Dict[str, typing.Any]]


def check_in(
    binary: Path,
    reason: typing.Optional[str] = None,
    now_please: bool = False,
    control: typing.Optional[Control] = None,
    key: typing.Optional[LicenseKey] = None,
) -> bool:
    """Check in now. True when the engine now holds a fresh answer.

    `reason="speech"` is for speech a caller is waiting on: it goes even inside
    a back-off, because the server still serves those when it sheds load.
    `now_please` goes inside a back-off too, for a person waiting on the
    answer (`activate`, so a newly connected computer chats at once).
    Never raises: a check-in that cannot happen leaves things as they were.

    A request the server no longer answers (one retried after its window) is
    dropped by the engine, which says so (`stale`); a new request then goes
    at once, once.

    `control` sends the engine's two steps through a running engine instead
    of `binary` run on its own: a free sealed model's key (speech) is held by
    the engine that asked for it, so speech checks in through that engine.
    Either way this only carries the bytes.

    `key` is a key given in code: it connects this check-in, and its
    schedule is kept in the key's folder.
    """
    return _checked(binary, reason, now_please, control, key) is True


def _checked(
    binary: Path,
    reason: typing.Optional[str] = None,
    now_please: bool = False,
    control: typing.Optional[Control] = None,
    key: typing.Optional[LicenseKey] = None,
) -> typing.Any:
    """`check_in`, answering True, False, or `_TRY_AGAIN` for a server
    that could not be reached or failed (5xx) without saying when to come
    back, so a caller waiting on it can try again soon."""
    with _one_at_a_time:
        answered = _check_in(binary, reason, now_please, control, key)
        if answered is _STALE:
            answered = _check_in(binary, reason, now_please=True, control=control, key=key)
        return answered


CHECKIN_FAILED = (
    "this machine could not check in with Oragon, so free chat cannot start yet: %s. "
    "Check this machine's internet connection. Chat answers as soon as a check-in "
    "goes through; the SDK tries again on its own."
)


def _failed(loud: bool, why: str, *args: typing.Any) -> None:
    """A check-in that did not happen. Said as a warning when someone is
    waiting on it (an engine start whose chat needs it, `activate`), so a
    server that refuses chat for want of one also says why; otherwise kept
    for debugging, as the weekly one retries by itself."""
    reason = why % args if args else why
    if loud and reason not in _said_failures:
        # Once per reason a process: the watcher retries every few seconds.
        _said_failures.add(reason)
        # Never the server's address: people need what to do, not where it runs.
        warn(log, "checkin_failed", CHECKIN_FAILED, reason)
    else:
        log.debug("check-in did not happen: %s", reason)


_said_failures: typing.Set[str] = set()


def _said(error: urllib.error.HTTPError) -> str:
    """The first line of what the server said with an error, if anything."""
    try:
        body = error.read(300).decode("utf-8", "replace").strip()
    except (OSError, ValueError):
        return ""
    return f": {body.splitlines()[0]}" if body else ""


# What `_check_in` answers when the engine dropped a stale request.
_STALE = object()
# ... and when the server could not be reached or failed without a Retry-After.
_TRY_AGAIN = object()


def _engine_request(binary: Path, reason: typing.Optional[str], control: typing.Optional[Control],
                    key: typing.Optional[LicenseKey] = None) -> typing.Any:
    """The engine's check-in request, from `control`'s engine or from `binary`."""
    if control is None:
        return _engine_step(binary, ["--checkin-request", *([reason] if reason else [])], key)
    return control({"type": "checkin_request", **({"reason": reason} if reason else {})}).get("request")


def _engine_accept(binary: Path, reply: str, control: typing.Optional[Control],
                   key: typing.Optional[LicenseKey] = None) -> typing.Any:
    """Hand the server's reply, as received, to `control`'s engine or `binary`."""
    if control is None:
        return _engine_step(binary, ["--checkin-accept"], key, stdin=reply)
    return control({"type": "checkin_accept", "reply": reply}).get("result")


#: What an engine step can fail with: the engine run on its own, or a running
#: engine's error event (an `ApiError`, e.g. `checkin_failed`).
_STEP_FAILED = (OSError, RuntimeError, ValueError, subprocess.SubprocessError, ApiError)


def _check_in(
    binary: Path,
    reason: typing.Optional[str],
    now_please: bool = False,
    control: typing.Optional[Control] = None,
    key: typing.Optional[LicenseKey] = None,
) -> typing.Any:
    if not _consent.agreed(key):
        # Every check-in passes here, so none is sent that nobody agreed to.
        log.debug("not checking in: nobody has agreed to it on this machine")
        return False
    state = _read_state(key)
    now = time.time()
    if reason != "speech" and not now_please and now < _number(state, "retry_at"):
        return False
    try:
        request = _engine_request(binary, reason, control, key)
    except _STEP_FAILED as exc:
        _failed(now_please, "the engine could not make a check-in request: %s", exc)
        return False
    if not isinstance(request, dict) or request.get("metered") is False:
        # A licence covers this machine: nothing to check in for this week,
        # and nothing for a key to connect.
        state["last_ok"] = now
        account_key = _account_key(_server(), key)
        if account_key:
            state["connected_key"] = _tag(account_key)
        _write_state(state, key)
        return False

    _announce_once(state, binary, key)
    server = _server()
    account_key = _account_key(server, key)
    post = urllib.request.Request(
        f"{server.rstrip('/')}/v1/free/checkin",
        data=json.dumps({**request, "license_key": account_key} if account_key else request).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(post, timeout=SERVER_TIMEOUT_S) as response:
            reply = response.read().decode()
    except urllib.error.HTTPError as exc:
        retry_after = exc.headers.get("retry-after") if exc.headers else None
        _failed(now_please, "Oragon's server answered %s%s", exc.code, _said(exc))
        waited = float(retry_after) if retry_after and retry_after.isdigit() else None
        _back_off(state, now, waited)
        _write_state(state, key)
        return _TRY_AGAIN if exc.code >= 500 and waited is None else False
    except (OSError, ValueError) as exc:
        _failed(now_please, "Oragon's server could not be reached (%s)", exc)
        _back_off(state, now, None)
        _write_state(state, key)
        return _TRY_AGAIN

    try:
        held = _engine_accept(binary, reply, control, key)
    except _STEP_FAILED as exc:
        warn(log, "checkin_reply_refused", "the engine did not accept the check-in reply: %s", exc)
        _back_off(state, now, None)
        _write_state(state, key)
        return False
    if isinstance(held, dict) and held.get("stale") is True:
        # The engine decided: the request was dropped, nothing held changed.
        log.debug("the server no longer answers that check-in request; asking afresh")
        return _STALE
    state.update(last_ok=now, failures=0, retry_at=0, server_wait=False)
    account = _reply_field(reply, "account")
    if account_key and account == "connected":
        state["connected_key"] = _tag(account_key)
    elif account == "unknown":
        state.pop("connected_key", None)
        warn(log, "unknown_account_key", UNKNOWN_KEY_IN_CODE if key is not None else UNKNOWN_KEY)
    turned_down = _notice(_reply_field(reply, "notice"))
    state.pop("turned_down", None)
    if turned_down is not None:
        # Kept, so the error a refused request raises says it as well.
        state["turned_down"] = turned_down[1]
        warn(log, turned_down[0], "%s", turned_down[1])
    _write_state(state, key)
    log.debug("checked in; free speech held: %s ms", held.get("speech_ms") if isinstance(held, dict) else "?")
    return True


_APPEAL = "If this is a mistake, write to hello@oragonlabs.com and we will look into it"


def _notice(notice: typing.Any) -> typing.Optional[typing.Tuple[str, str]]:
    """Why Oragon turned this machine's free use down, and what to do:
    (code, what to say)."""
    if not isinstance(notice, dict):
        return None

    def said(name: str) -> str:
        value = notice.get(name)
        return value.strip().rstrip(".") if isinstance(value, str) else ""

    code = notice.get("code")
    if code == "engine_version_blocked":
        newest, why = said("update_to"), said("reason")
        update = (f"Update to engine {newest}: run python -m oragon update, or pip install --upgrade oragon" if newest
                  else "Update Oragon: pip install --upgrade oragon")
        return code, (f"{update}. Engine {said('engine') or 'in use'} no longer gets free use on a computer with no "
                      f"account{f': {why}' if why else ''}. {_APPEAL}")
    if code == "computer_blocked":
        return code, ("Free use is turned off on this computer: its usage looked like it came from a modified copy "
                      f"of the engine. {_APPEAL}, with this reference: {said('reference') or 'none'}")
    if code == "account_blocked":
        return code, ("Oragon turned off this account's free use: its usage looked like it came from a modified copy "
                      f"of the engine. {_APPEAL}")
    return None


def turned_down() -> typing.Optional[str]:
    """What the last check-in said about free use being turned down here."""
    said = _read_state().get("turned_down")
    return said if isinstance(said, str) and said else None


def _reply_field(reply: str, name: str) -> typing.Any:
    try:
        parsed = json.loads(reply)
    except ValueError:
        return None
    return parsed.get(name) if isinstance(parsed, dict) else None


def on_engine_start(binary: Path, chat: bool = True, key: typing.Optional[LicenseKey] = None) -> None:
    """What every engine start does for the free tier.

    A key this machine has not checked in with yet (`ORAGON_LICENSE_KEY` on a
    new server or container, or a key just set on a computer past its free
    chat) is connected now, before the first request, so chat works from it:
    one round trip, once per key per machine, and skipped inside a back-off.
    So is a machine whose chat needs a check-in first (a first start, or one
    back from a long time offline): chat waits for it, and a server slow to
    answer is tried again for up to a minute. Otherwise the weekly
    check-in runs in the background and never delays the start. Either way, a
    watcher keeps the schedule while the process runs and warns as the free
    chat tokens run out. A computer's first ever check-in also marks it for
    one early report of its usage, soon after its first chat (see
    `_EARLY_SETTLE_S`). A speech-only engine (`chat=False`) never waits on a
    check-in for chat. `key`, a key given in code, is connected the same way,
    on its own schedule. A machine whose free use was turned down asks again
    at each start, so what the user did about it (an update, a word with
    Oragon) counts from the next one.
    """
    account_key = _account_key(_server(), key)
    if chat and _needs_lease(binary, key):
        _arm_early_report(key)
        _first_check_in(binary, key)
    elif _read_state(key).get("turned_down") or (
        account_key and _read_state(key).get("connected_key") != _tag(account_key)
    ):
        check_in(binary, now_please=True, key=key)
    else:
        check_in_if_due(binary, key)
    if chat and _early_pending(key):
        # Used in an earlier run that ended before its early report went:
        # looked at and sent off the caller's thread, so a start never waits.
        threading.Thread(target=_report_early_if_used, args=(binary, key), name="oragon-checkin-early",
                         daemon=True).start()
    _watch(binary, chat, key)


def _report_early_if_used(binary: Path, key: typing.Optional[LicenseKey] = None) -> None:
    if _used_chat(_read_status(binary, key)):
        _report_early(binary, key)


def _arm_early_report(key: typing.Optional[LicenseKey] = None) -> None:
    """Mark a computer that has never checked in for one early report. One
    that has (any earlier release included) is never marked, so an upgrade
    sends nothing extra."""
    state = _read_state(key)
    if _number(state, "last_ok") or "early_report" in state:
        return
    state.update(early_report="pending", early_armed_at=time.time())
    _write_state(state, key)


def _early_pending(key: typing.Optional[LicenseKey] = None) -> bool:
    """Whether this computer's early report is still to go: marked, not sent,
    and within its window (past it, the regular schedule reports)."""
    state = _read_state(key)
    if state.get("early_report") != "pending":
        return False
    if time.time() - _number(state, "early_armed_at") > _EARLY_WINDOW_S:
        state["early_report"] = "expired"
        _write_state(state, key)
        return False
    return True


def _used_chat(status: typing.Optional[typing.Dict[str, typing.Any]]) -> bool:
    count = status.get("chat_tokens") if isinstance(status, dict) else None
    return isinstance(count, (int, float)) and count > 0


def _early_report_due(status: typing.Optional[typing.Dict[str, typing.Any]],
                      key: typing.Optional[LicenseKey] = None) -> bool:
    """While the process runs: due `_EARLY_SETTLE_S` after chat tokens were
    first seen, so the report carries more than the first answer."""
    if not _early_pending(key) or not _used_chat(status):
        return False
    state = _read_state(key)
    first = _number(state, "early_first_use")
    if not first:
        state["early_first_use"] = time.time()
        _write_state(state, key)
        return False
    return time.time() - first >= _EARLY_SETTLE_S


def _report_early(binary: Path, key: typing.Optional[LicenseKey] = None) -> None:
    """The early report: an ordinary check-in, at most once. Not sent (no
    connection, a back-off) leaves it to go at the next look."""
    if check_in(binary, key=key):
        state = _read_state(key)
        state["early_report"] = "done"
        _write_state(state, key)


def _first_check_in(binary: Path, key: typing.Optional[LicenseKey] = None) -> None:
    """The check-in chat waits on at start: said once, then tried again
    for up to `_FIRST_WAIT_S` while the server is slow to come up (it may
    be starting), so a slow server costs a short wait instead of a refused
    first message. A refusal or a Retry-After ends it at once; the watcher
    keeps trying after either way."""
    log.info("%s", FIRST_CHECKIN)
    deadline = time.monotonic() + _FIRST_WAIT_S
    pause = _FIRST_PAUSE_S
    while _checked(binary, now_please=True, key=key) is _TRY_AGAIN and time.monotonic() + pause <= deadline:
        time.sleep(pause)
        pause = min(pause * 2, _FIRST_PAUSE_MAX_S)


def _waiting_delay(waiting_s: float, key: typing.Optional[LicenseKey] = None) -> float:
    """How long the watcher waits before trying a check-in chat waits on:
    `waiting_s`, or longer when the server's own Retry-After says so."""
    state = _read_state(key)
    if state.get("server_wait"):
        return max(waiting_s, _number(state, "retry_at") - time.time())
    return waiting_s


def _needs_lease(binary: Path, key: typing.Optional[LicenseKey] = None) -> bool:
    """Whether chat must wait for a check-in before it can run."""
    try:
        return status(binary, key).get("chat_needs_checkin") is True
    except Exception as exc:  # a status that cannot be read asks for nothing
        log.debug("could not read the free-tier status: %s", exc)
        return False


def _watch(binary: Path, chat: bool = True, key: typing.Optional[LicenseKey] = None) -> None:
    """One thread per process (and per key given in code): say once what
    the engine warns of (chat without an account nearly spent),
    then keep the weekly check-in for a process that runs for weeks, as
    servers do."""
    if not _watching.claim(key):
        return

    def run() -> None:
        told: typing.Dict[str, str] = {}
        waiting_s = _WAITING_S
        looked_s = 0
        while True:
            state = _read_status(binary, key)
            if state is not None:
                told = _relay_warnings(state, told)
            if chat and state is not None and state.get("chat_needs_checkin") is True:
                # Chat is refused until a check-in goes through (the one at
                # start failed, or a server up for weeks offline): try again
                # soon, not in an hour, unless the server asked for longer.
                time.sleep(_waiting_delay(waiting_s, key))
                waiting_s = min(waiting_s * 2, _WAITING_MAX_S)
                check_in(binary, key=key, now_please=not _read_state(key).get("server_wait"))
                continue
            waiting_s = _WAITING_S
            if chat and _early_report_due(state, key):
                _report_early(binary, key)
            if state is not None and state.get("plan_top_up") is True:
                check_in(binary, key=key)
            # Looked at more often on a shared plan (a share running low) and
            # on a new computer (its first chat); the hourly duties below
            # still run once an hour.
            if state is not None and _on_shared_plan(state):
                look_s = _SHARE_LOOK_S
            elif chat and _early_pending(key):
                look_s = _EARLY_LOOK_S
            else:
                look_s = _WATCH_S
            time.sleep(look_s)
            looked_s += look_s
            if looked_s < _WATCH_S:
                continue
            looked_s = 0
            if chat and _needs_lease(binary, key):
                check_in(binary, key=key)
            else:
                check_in_if_due(binary, key)
            # A licensed server runs for weeks: its records go up daily too.
            upload_in_background(key=key)

    threading.Thread(target=run, name="oragon-checkin-watch", daemon=True).start()


def _read_status(binary: Path, key: typing.Optional[LicenseKey] = None) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """The engine's free-tier status, or None when it cannot be read: a
    status that cannot be read warns of nothing."""
    try:
        state = status(binary, key)
    except Exception as exc:
        log.debug("could not read the free-tier status: %s", exc)
        return None
    return state if isinstance(state, dict) else None


def _relay_warnings(state: typing.Dict[str, typing.Any], told: typing.Dict[str, str]) -> typing.Dict[str, str]:
    """Log each warning the engine words for this status (`warnings`) once,
    and again only when its text changes. Returns what has been said."""
    said = dict(told)
    for warning in state.get("warnings") or []:
        if not isinstance(warning, dict):
            continue
        kind, text = warning.get("kind"), warning.get("text")
        if isinstance(kind, str) and isinstance(text, str) and said.get(kind) != text:
            warn(log, kind, "%s", text)
            said[kind] = text
    return said


def check_in_if_due(binary: Path, key: typing.Optional[LicenseKey] = None) -> None:
    """Check in in the background if a week has passed. Never blocks the caller."""
    state = _read_state(key)
    now = time.time()
    if now - _number(state, "last_ok") < _WEEK_S or now < _number(state, "retry_at"):
        return
    if not _running.claim(key):
        return

    def run() -> None:
        try:
            check_in(binary, key=key)
        finally:
            _running.release(key)

    threading.Thread(target=run, name="oragon-checkin", daemon=True).start()


# --- what this machine has used (`python -m oragon status`) ----------------------

def status(binary: Path, key: typing.Optional[LicenseKey] = None) -> typing.Dict[str, typing.Any]:
    """This machine's free-tier status, as the engine reads it: speech held,
    chat and speech counted, whether a check-in is due. Reads only; changes
    nothing a check-in will report. `{"metered": False}` under a licence."""
    answer = _engine_step(binary, ["--checkin-status"], key)
    if not isinstance(answer, dict):
        raise ValueError("the engine gave no status")
    return answer


def describe_status(state: typing.Dict[str, typing.Any]) -> typing.List[str]:
    """`status()` as lines a person reads, as the engine words them."""
    lines = state.get("lines")
    if not isinstance(lines, list):
        return ["The engine gave no description of this machine's free tier."]
    return [line for line in lines if isinstance(line, str)]
