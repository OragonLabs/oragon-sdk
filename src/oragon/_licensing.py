"""Identity and licenses on the client: who this machine is, and its check-in.

The SDK's half of the licensing loop:

    activate(key)  ──>  license server  ──>  signed license, cached locally
                          ▲     │
        usage ledger ─────┘     └──  fresh license each check-in

The SDK never verifies or decrypts anything itself: the engine does both.
This module only fetches licenses, caches them, and uploads the usage ledger.

It does not hand the license to the engine either. The engine looks in
`license_path()` itself, so the two sides agree on the location the way they
agree on the fingerprint: by both computing it.

Check-ins happen at most once a day and only when a license is nearing expiry,
so a machine that is offline keeps working until its license expires.
"""

import contextlib
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import typing
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ._core.api_error import ApiError
from ._logging import logger as _root_logger
from ._messages import warn
from .local.errors import ModelLicenseError

log = _root_logger.getChild("license")


def _server_said(exc: urllib.error.HTTPError) -> str:
    """What the server rejected with, rather than what HTTP called it.

    The license server answers a rejection with a sentence written for the
    person reading it ("token cap reached for this license", "this email
    already has a license key"). `exc.reason` is the
    status phrase ("Forbidden", "Conflict"), which names the category and
    discards the only part that tells a customer what to do about it.

    Every shape a license server in this project answers with is read, in
    order of how deliberate it is: the bare `{"detail": ...}` of the
    SDK-facing routes, the `{"message": ...}` envelope the rest of that API
    renders, and the status line itself, which is where some servers put
    their sentence when they send no body.

    A status line is only worth quoting when it says something HTTP did not
    already: "Forbidden" is the standard phrase for 403 and tells nobody
    anything, while "token cap reached for this license" is the whole answer.
    Anything else (an HTML error page from a proxy the server never saw, an
    empty body) falls back to the code, because quoting markup at a customer
    is worse than naming a number.
    """
    try:
        body = exc.read()
    except Exception:
        body = b""
    try:
        document = json.loads(body)
        said = document.get("detail") or document.get("message")
    except Exception:
        said = None
    if isinstance(said, str) and said.strip():
        return said.strip()

    import http

    reason = (exc.reason or "").strip() if isinstance(exc.reason, str) else ""
    try:
        standard = http.HTTPStatus(exc.code).phrase
    except ValueError:
        standard = ""
    if reason and reason != standard:
        return reason
    return f"HTTP {exc.code} {standard or reason}".strip()


#: How long a one-answer engine run (a flag that prints and exits) may take.
ENGINE_ANSWER_TIMEOUT_S = 30


def run_engine(args: typing.Sequence[str], *, binary: typing.Optional[typing.Union[str, Path]] = None,
               stdin: typing.Optional[str] = None,
               env: typing.Optional[typing.Mapping[str, str]] = None) -> str:
    """Run the engine for one answer (`binary`, or the one this SDK uses) and
    return what it printed. Raises RuntimeError with the engine's own words
    when it refuses, and OSError or SubprocessError when it cannot run."""
    if binary is None:
        from .local.engine import _resolve_binary

        binary = _resolve_binary()
    done = subprocess.run([str(binary), *args], input=stdin, capture_output=True, text=True,
                          timeout=ENGINE_ANSWER_TIMEOUT_S, env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or "the engine gave no answer")
    return done.stdout


def device_fingerprint() -> str:
    """This machine's identity, as the engine works it out.

    The engine is the only place the identity is computed (`serve
    --device-id`); the SDK asks it and carries the answer to the server, which
    binds licences and device tokens to it. `ORAGON_DEVICE_ID`, when set,
    names a deployment instead of a machine; the engine reads it too.
    """
    from .local.engine import _resolve_binary

    return engine_device_id(_resolve_binary())


#: What the engine reports on a machine with no machine id and no pinned id.
#: It names no machine, so no licence is ever issued to it.
NO_MACHINE_ID = "none:no-machine-id"

NO_MACHINE_ID_MESSAGE = (
    "this machine has no machine ID, so no machine license can be bound to it. "
    "Set ORAGON_DEVICE_ID to a name for this deployment and use a license issued to that name."
)

_IDENTITY = re.compile(r"(?:fp1|pin1):[0-9a-f]{32}")
_identities: typing.Dict[typing.Tuple[str, str], str] = {}


def engine_device_id(engine: typing.Union[str, Path]) -> str:
    """The identity `engine` reports for this machine (`--device-id`), asked
    once per engine and pinned id in this process."""
    asked = (str(engine), os.environ.get("ORAGON_DEVICE_ID", "").strip())
    known = _identities.get(asked)
    if known is not None:
        return known
    try:
        said = run_engine(["--device-id"], binary=engine).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ApiError(body=f"the engine could not report this machine's ID ({exc})") from None
    except RuntimeError:
        said = ""  # an engine that does not know the flag: said below
    if said != NO_MACHINE_ID and not _IDENTITY.fullmatch(said):
        raise ApiError(body=(
            "the engine did not report this machine's ID: it is older than this SDK. "
            "Install the engine that comes with this release (`python -m oragon download engine`)."
        ))
    _identities[asked] = said
    return said


#: The Oragon server: accounts, licences and the free tier's check-in. A key
#: given alone ($ORAGON_LICENSE_KEY with no $ORAGON_LICENSE_SERVER, or
#: `activate` with no --server) is one of its keys.
ORAGON_SERVER = "https://sdk-licensing.oragonlabs.com"

#: Earlier addresses of the Oragon server, as SHA-256 digests of their origin
#: (`scheme://host[:port]`), never the addresses themselves: a key `activate`
#: stored against one is a key of the Oragon server, and goes to it now.
_EARLIER_ORAGON_SERVERS = frozenset({"65d6547ebe5ed065b97f4fa0c5bbe47d4ff497e3a14f0907f11a7d01931a2042"})


def current_server(server: str) -> str:
    """`server`, or the Oragon server's address when it is one it had before."""
    parsed = urllib.parse.urlparse(server)
    origin = f"{parsed.scheme}://{(parsed.hostname or '').lower()}" + (f":{parsed.port}" if parsed.port else "")
    return ORAGON_SERVER if hashlib.sha256(origin.encode()).hexdigest() in _EARLIER_ORAGON_SERVERS else server

#: How long a request to the Oragon server may take. Generous, so a slow
#: first answer does not fail a check-in.
SERVER_TIMEOUT_S = 90


def _config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "oragon"


# --- a key given in code (`Oragon(license_key=...)`) ----------------------------
#
# Oragon's other SDKs use the same checks and the same folder for the same
# key, so SDKs on one machine share a key's licence. The key stands in for
# $ORAGON_LICENSE_KEY for one
# client's licence and check-in calls, passed as `key=` and never through
# os.environ, so two clients with different keys in one process never meet.
# It is never written to disk, never given to the engine process (argv or
# environment), and never shown by repr(), str() or a log line.

#: The longest key or token accepted. Oragon's keys are about 50 characters,
#: its device tokens 64.
KEY_MAX_LEN = 256

_KEY_DIR_DOMAIN = b"oragon-key-dir-v1\0"

NOT_A_KEY = "license_key is not an Oragon licence key: copy it again from your Oragon account"
NOT_A_TOKEN = "device_token is not an Oragon device token: ask your backend for a new one"
NO_TOKEN_YET = ("no device token yet: the device_token function gave none, and none was given "
                "on this machine before")

#: A device token: `odt_<tag>_<secret>`. The tag is the same for every token
#: of one account and subject, and names the folder their licence is kept in.
TOKEN_PREFIX = "odt_"
#: A token is asked for again this long before it expires.
TOKEN_MARGIN_S = 60


def _well_formed(text: str) -> bool:
    return bool(text) and len(text) <= KEY_MAX_LEN and all("!" <= c <= "~" for c in text)


def _token_tag(token: str) -> typing.Optional[str]:
    """A device token's tag, when it is one."""
    if not token.startswith(TOKEN_PREFIX):
        return None
    tag, _, secret = token[len(TOKEN_PREFIX):].partition("_")
    if not tag or len(tag) > 32 or not secret or any(c not in "0123456789abcdefABCDEF" for c in tag):
        return None
    return tag


def _folder_name(identity: str) -> str:
    return hashlib.sha256(_KEY_DIR_DOMAIN + identity.encode()).hexdigest()[:32]


def _as_token(given: typing.Any) -> typing.Tuple[str, int]:
    """What a device_token function returned, as (token, expires_at): the
    server's own answer ({"token", "expires_at", ...}) or a (token,
    expires_at) pair."""
    if isinstance(given, dict):
        given = (given.get("token"), given.get("expires_at"))
    if (isinstance(given, (tuple, list)) and len(given) == 2 and isinstance(given[0], str)
            and isinstance(given[1], int) and not isinstance(given[1], bool)):
        return given[0].strip(), given[1]
    raise ValueError("a device_token function must return the server's answer "
                     "({'token': ..., 'expires_at': ...}) or a (token, expires_at) pair")


def _app_identity() -> str:
    """This application, for the remembered tag: its script and interpreter,
    so two applications on one machine never share it."""
    import sys
    return f"{os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else ''}\0{sys.executable}"


class LicenseKey:
    """What a client given credentials in code runs on: an account key
    (`license_key=`), one device token, or a function that gives them
    (`device_token=`), and the folder their licence lives in. repr(), str()
    and pickling never show any of them."""

    __slots__ = ("_key", "_source", "_held", "_lock")

    def __init__(self, key: str):
        # Every refusal here is about the value's shape and never repeats it.
        if not isinstance(key, str):
            raise TypeError("license_key must be a string: your Oragon licence key")
        key = key.strip()
        if not _well_formed(key):
            raise ValueError(NOT_A_KEY)
        self._key: typing.Optional[str] = key
        self._source: typing.Optional[typing.Callable[[], typing.Any]] = None
        self._held: typing.Optional[typing.Tuple[str, int]] = None
        self._lock = threading.Lock()

    @classmethod
    def device_token(cls, given: typing.Union[str, typing.Callable[[], typing.Any]]) -> "LicenseKey":
        """A device token, used as given, or a function the SDK asks for one
        whenever it needs a token that is not within a minute of expiring."""
        self = cls.__new__(cls)
        self._held, self._lock = None, threading.Lock()
        if callable(given):
            self._key, self._source = None, given
            return self
        if not isinstance(given, str):
            raise TypeError("device_token must be a token from your backend, or a function that returns one")
        given = given.strip()
        if not _well_formed(given) or _token_tag(given) is None:
            raise ValueError(NOT_A_TOKEN)
        self._key, self._source = given, None
        return self

    def expose(self) -> typing.Optional[str]:
        """The key or token to send now, for the body of a request to the
        server that issued it. None when a token function fails: its error is
        logged (never a token) and nothing is sent."""
        if self._source is None:
            return self._key
        with self._lock:
            if self._held is not None and self._held[1] > time.time() + TOKEN_MARGIN_S:
                return self._held[0]
            try:
                given = self._source()
            except Exception as exc:  # the application's own function: its type only, never its text
                warn(log, "device_token_raised", "no device token: the device_token function raised %s", type(exc).__name__)
                return None
            try:
                token, expires_at = _as_token(given)
            except ValueError as exc:
                warn(log, "device_token_failed", "no device token: %s", exc)
                return None
            if not _well_formed(token) or _token_tag(token) is None:
                warn(log, "device_token_invalid", "the device_token function gave something that is not a device token")
                return None
            self._held = (token, expires_at)
            return token

    @property
    def is_token(self) -> bool:
        return self._source is not None or (self._key is not None and self._key.startswith(TOKEN_PREFIX))

    @property
    def name(self) -> str:
        """The folder's name: a hash of the key, or of a token's tag, never the
        key or token itself. Raises ValueError for a token function that has
        never given a token on this machine."""
        if self._source is None:
            tag = _token_tag(self._key) if self.is_token else None
            return _folder_name(f"{TOKEN_PREFIX}{tag}" if tag else self._key)
        return _folder_name(f"{TOKEN_PREFIX}{self._source_tag()}")

    def _source_tag(self) -> str:
        """The tag of a token function's tokens: from a token it gives now,
        else the one it last gave on this machine for this application, so a
        start with its backend out of reach still finds the licence fetched
        before. Only the tag, which is no secret, is written down."""
        remembered = _config_dir() / "keys" / f"device-tokens-{_folder_name(_app_identity())}"
        token = self.expose()
        tag = _token_tag(token) if token else None
        if tag is not None:
            with contextlib.suppress(OSError):
                if not remembered.is_file() or remembered.read_text() != tag:
                    remembered.parent.mkdir(parents=True, exist_ok=True)
                    remembered.write_text(tag)
            return tag
        with contextlib.suppress(OSError):
            kept = remembered.read_text().strip()
            if _token_tag(f"{TOKEN_PREFIX}{kept}_x") is not None:
                return kept
        raise ValueError(NO_TOKEN_YET)

    @property
    def folder(self) -> Path:
        """Where this key's licence, records and check-in schedule are kept:
        a folder of its own that the machine's licence and other keys never
        share."""
        return _config_dir() / "keys" / self.name

    def redact(self, text: str) -> str:
        """`text` with this key, or any token sent, never in it."""
        for secret in filter(None, (self._key, self._held[0] if self._held else None)):
            text = text.replace(secret, "<device token>" if secret.startswith(TOKEN_PREFIX) else "<licence key>")
        return text

    def __repr__(self) -> str:
        return "LicenseKey(..)"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LicenseKey) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __reduce__(self) -> typing.NoReturn:
        raise TypeError("a licence key is not copied or pickled")


def engine_env(
    key: typing.Optional[LicenseKey],
    base: typing.Optional[typing.Dict[str, str]] = None,
) -> typing.Optional[typing.Dict[str, str]]:
    """The environment for an engine process run with `key`'s licence: `base`
    (else this process's), without $ORAGON_LICENSE_KEY (the engine needs no
    key) or $ORAGON_LICENSE (it must read the key's licence, not the
    machine's). Without a key, `base` as it is: None inherits the environment
    as the engine always has."""
    if key is None:
        return base
    return {name: value for name, value in (base if base is not None else os.environ).items()
            if name not in ("ORAGON_LICENSE_KEY", "ORAGON_LICENSE")}


def license_path(key: typing.Optional[LicenseKey] = None) -> Path:
    """Where the cached license lives: the same path the engine computes.

    Both sides work it out, as with the fingerprint; neither is told.
    With a key given in code, its own folder's, which the engine is named.
    """
    if key is not None:
        return key.folder / "license.json"
    explicit = os.environ.get("ORAGON_LICENSE")
    return Path(explicit) if explicit else _config_dir() / "license.json"


def _credentials_path() -> Path:
    return _config_dir() / "credentials.json"


def _write_private(path: Path, text: str) -> None:
    """Write `text` to `path` atomically, owner-readable from birth.

    Both files written this way are secrets: the credentials hold the license
    key, and the license is one machine's entitlement. Created 0600 rather
    than chmodded after, since a chmod leaves an instant where another local user
    can read the file. Written beside and renamed over, because the resident
    engine re-reads the license the moment the file changes and must never
    see half of one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(scratch, path)
    except BaseException:
        try:
            os.unlink(scratch)
        except OSError:
            pass
        raise


def _require_transport_security(server: str) -> None:
    """Refuse plain HTTP to a remote host: for the license key, and for any
    answer that names a file to download and its SHA-256.

    On plaintext, any on-path box reads the key and owns the account, or
    rewrites the answer and swaps the file. Loopback stays
    allowed (development, a same-host proxy), and ORAGON_ALLOW_HTTP=1 is the
    explicit opt-out for trusted private networks.
    """
    from urllib.parse import urlparse

    parsed = urlparse(server)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" or host in ("localhost", "127.0.0.1", "::1"):
        return
    if os.environ.get("ORAGON_ALLOW_HTTP") == "1":
        return
    raise ModelLicenseError(
        body=(
            f"declining to use plain HTTP to {server}: anyone on the way could read or change it\n"
            "Use an https:// server URL, or set ORAGON_ALLOW_HTTP=1 if this "
            "is a trusted private network."
        ),
        code="license",
    )


# There is no signup call here on purpose. A license key is issued only on
# the account page, where an email address is verified first, so the SDK's
# part is to send people there (`python -m oragon signup` opens it) and to
# store the key they come back with.


def save_credentials(license_key: str, server: str) -> Path:
    """Store the customer's key and server: what `activate` writes."""
    path = _credentials_path()
    _write_private(
        path, json.dumps({"license_key": license_key, "server": server}, indent=2)
    )
    return path


def activate(license_key: str, server: str) -> typing.Optional[Path]:
    """Store a key and fetch this machine's license with it: what `activate` does.

    The key is kept only if the server issues a license for it, so a mistyped
    or rotated key never replaces one that works. Raises ModelLicenseError
    with the server's reason when it does not.
    """
    path = _credentials_path()
    try:
        previous: typing.Optional[str] = path.read_text()
    except OSError:
        previous = None
    save_credentials(license_key, server)
    try:
        return check_in(force=True, activating=True)
    except Exception:
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            _write_private(path, previous)
        raise


def load_credentials(key: typing.Optional[LicenseKey] = None) -> typing.Optional[typing.Dict[str, str]]:
    """The account key this machine runs with, and its server: a key given
    in code first, then the environment (a server or container sets
    $ORAGON_LICENSE_KEY once, and every machine running with it is
    connected), else what `activate` stored. A key given in code never falls
    back to the others: its folder holds no stored key."""
    if key is not None:
        # A key or token given in code never falls back to the others; a
        # token function that gives none sends nothing.
        given = key.expose()
        return {"license_key": given, "server": os.environ.get("ORAGON_LICENSE_SERVER") or ORAGON_SERVER} if given else None
    given = os.environ.get("ORAGON_LICENSE_KEY", "").strip()
    if given:
        return {"license_key": given, "server": os.environ.get("ORAGON_LICENSE_SERVER") or ORAGON_SERVER}
    try:
        stored = json.loads(_credentials_path().read_text())
        # Valid JSON of the wrong type is still a broken credentials file: a
        # list or a bare string parses fine and then has no .get, which would
        # leave this as an AttributeError the caller never hears about as
        # "not activated". Anything that is not an object means the same
        # thing a missing file means.
        if isinstance(stored, dict) and stored.get("license_key") and stored.get("server"):
            return {**stored, "server": current_server(stored["server"])}
    except (OSError, ValueError):
        pass
    return None


_statuses: typing.Dict[typing.Tuple[str, int, int, str], dict] = {}
_NO_LICENCE = {"valid": False, "expires_at": None, "paid": False, "renew": True, "fault": "missing"}


def license_status(path: Path, *, binary: typing.Optional[Path] = None) -> dict:
    """The engine's judgement of the licence at `path` (`serve
    --license-status`): `valid`, `expires_at`, `paid`, `renew` and `fault`.
    The SDK never reads a licence itself; it asks the engine that will use
    it (or `binary`), once per version of the file and identity (a pinned
    `ORAGON_DEVICE_ID` changes which machine the licence must name)."""
    try:
        stat = path.stat()
    except OSError:
        return dict(_NO_LICENCE)
    asked = (str(path), stat.st_mtime_ns, stat.st_size, os.environ.get("ORAGON_DEVICE_ID", "").strip())
    known = _statuses.get(asked)
    if known is not None:
        return dict(known)
    try:
        status = json.loads(run_engine(["--license-status", str(path)], binary=binary))
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        log.debug("the engine could not judge the licence: %s", exc)
        return dict(_NO_LICENCE, fault="unknown")
    if not isinstance(status, dict):
        return dict(_NO_LICENCE, fault="unknown")
    _statuses[asked] = status
    return dict(status)


_REFUSALS = {
    "bad_signature": ("the engine trusts a different signing key than the server that issued "
                      "the licence. Fix: run an engine built for this licence server, or activate "
                      "against the server this engine was built for."),
    "wrong_device": ("the licence was issued to a different machine (or a different "
                     "ORAGON_DEVICE_ID), and no licence for this one could be fetched yet."),
    "unreadable": "the licence file could not be read; activate again to fetch a new one.",
    "no_machine_id": NO_MACHINE_ID_MESSAGE,
}


def licence_refusal(path: Path) -> typing.Optional[str]:
    """Why the engine will refuse the licence at `path`, in words a person can
    act on; None when it accepts it, there is none, or it has only expired
    (renewal handles that)."""
    return _REFUSALS.get(license_status(path).get("fault"))


def buys_paid_plan(path: Path) -> bool:
    """Whether the licence is a valid one for a paid plan, as an engine already
    on this machine judges it; used only to know what to expect from the
    engine. Asked before anyone has agreed to anything, so it never fetches an
    engine: with none here yet, the answer is no."""
    from .local.engine import _found_binary

    engine = _found_binary()
    return engine is not None and bool(license_status(path, binary=engine).get("paid"))


def license_expiry(path: Path) -> typing.Optional[int]:
    """When the licence ends, if the engine verified it for this machine
    (also once it has ended); None otherwise."""
    expires_at = license_status(path).get("expires_at")
    return expires_at if isinstance(expires_at, int) and not isinstance(expires_at, bool) else None


def _ledger_path(key: typing.Optional[LicenseKey] = None) -> Path:
    return license_path(key).parent / "usage.jsonl"


def _telemetry_path(key: typing.Optional[LicenseKey] = None) -> Path:
    return license_path(key).parent / "telemetry.jsonl"


#: How often a licensed machine sends its usage and deployment records apart
#: from renewal: daily, so the dashboard is at most a day behind.
UPLOAD_EVERY_S = 86_400

#: One check-in carries at most this many usage lines, this many telemetry
#: periods (the server keeps no more per request), and this many bytes of
#: each; a busy machine's day goes in several check-ins. The server's body
#: allowance for /license is sized to these.
UPLOAD_BATCH_LINES = 5_000
UPLOAD_BATCH_PERIODS = 2_000
UPLOAD_BATCH_BYTES = 2 * 1024 * 1024
#: The server stores no record longer than this, so none is sent.
UPLOAD_LINE_MAX_BYTES = 8 * 1024


class OnePerKey:
    """At most one of a background job running per licence in this process:
    the machine's (None) and each key given in code have their own, so two
    clients with different keys never hold each other up."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: typing.Set[typing.Optional[LicenseKey]] = set()

    def claim(self, key: typing.Optional[LicenseKey]) -> bool:
        with self._lock:
            if key in self._held:
                return False
            self._held.add(key)
            return True

    def release(self, key: typing.Optional[LicenseKey]) -> None:
        with self._lock:
            self._held.discard(key)


_uploading = OnePerKey()


# A record file is moved aside before it is read, then left this long: an
# engine that opened it just before the move finishes its one short append in
# microseconds, so nothing it writes is read half-way or deleted unsent.
_SETTLE_S = 0.25


def _aside(path: Path) -> Path:
    """Where records taken for sending wait until the server has them."""
    return path.with_name(path.name + ".sending")


def unsent_lines(path: Path) -> typing.List[str]:
    """Every record of `path` not yet sent: any a failed upload kept aside,
    then the engine's current file. Reads only; moves nothing."""
    lines: typing.List[str] = []
    for source in (_aside(path), path):
        try:
            lines += source.read_text().splitlines()
        except OSError:
            pass
    return lines


#: The suffix of a record file moved aside for sending: `.<pid>.<ns>`.
_MOVED = re.compile(r"\.\d+\.\d+")


def _take_for_sending(path: Path) -> typing.List[str]:
    """Move `path`'s records aside and return everything waiting to be sent.

    The engine opens the file for each record it appends, so after the move
    its next record simply starts a new file: it never waits, and nothing it
    writes during an upload is deleted with what was sent. Records a failed
    upload left aside are sent first, in the order they were written."""
    moved = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}")
    try:
        os.replace(path, moved)
    except OSError:
        moved = None
    if moved is not None:
        time.sleep(_SETTLE_S)
    # This move, and any a process that stopped during its pause left behind
    # (only one process takes records at a time, so none is still settling).
    for stray in sorted(path.parent.glob(f"{path.name}.*.*")):
        if not _MOVED.fullmatch(stray.name[len(path.name):]):
            continue
        try:
            with open(_aside(path), "a") as out:
                out.write(stray.read_text())
            stray.unlink()
        except OSError:
            pass
    try:
        return _aside(path).read_text().splitlines()
    except OSError:
        return []


@contextlib.contextmanager
def _sending_records(key: typing.Optional[LicenseKey] = None) -> typing.Iterator[bool]:
    """Whether this process may take and send the records: true for one
    process on the machine at a time, so workers that start together never
    send or delete the same file. Never waited for: a process that finds it
    taken checks in without records, and the holder is sending them."""
    try:
        import fcntl
    except ImportError:  # no flock: the engine is not built for this platform either
        yield True
        return
    try:
        handle = os.open(license_path(key).parent / "records.lock", os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        yield False
        return
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            mine = True
        except OSError:
            mine = False
        yield mine
    finally:
        os.close(handle)


def upload_due(now: typing.Optional[float] = None, key: typing.Optional[LicenseKey] = None) -> bool:
    """Records are waiting and the last check-in was a day or more ago. The
    licence file is rewritten by every check-in that succeeds, so its age is
    how long ago that was."""
    now = time.time() if now is None else now
    try:
        waiting = any(p.stat().st_size > 0 for record in (_ledger_path(key), _telemetry_path(key))
                      for p in (record, _aside(record)) if p.exists())
        return waiting and now - license_path(key).stat().st_mtime >= UPLOAD_EVERY_S
    except OSError:
        return False


def upload_in_background(key: typing.Optional[LicenseKey] = None) -> None:
    """Send waiting records once a day, on a thread of its own: never in front
    of a start or a request, and an offline machine simply tries again later."""
    if load_credentials(key=key) is None or not upload_due(key=key) or not _uploading.claim(key):
        return

    def run() -> None:
        try:
            check_in(force=True, key=key)
        except Exception as problem:  # noqa: BLE001 - a missed upload is retried, never raised
            log.debug("usage upload deferred: %s", problem)
        finally:
            _uploading.release(key)

    threading.Thread(target=run, name="oragon-usage-upload", daemon=True).start()


_renewals: typing.Dict[typing.Optional[LicenseKey], threading.Event] = {}
_renewals_lock = threading.Lock()

# Set on a thread while it checks in. A check-in asks the engine for this
# machine's identity, and finding the engine may wait for a licence
# (`engine_fetch.for_this_machine`): this keeps that wait from waiting on
# the check-in it is part of.
_checking_in = threading.local()


def in_check_in() -> bool:
    """Whether this thread is checking in now."""
    return getattr(_checking_in, "depth", 0) > 0


def renew_in_background(key: typing.Optional[LicenseKey] = None,
                        force: bool = False) -> typing.Optional[threading.Event]:
    """Renew the licence if it is due (or now, with `force`), then send
    waiting records, on a thread of its own, so a slow or silent licence
    server never holds up the caller. Returns an event set when the renewal
    has finished (the one already running, if there is one), or None when
    this machine has no key to renew with."""
    if load_credentials(key=key) is None:
        return None
    with _renewals_lock:
        running = _renewals.get(key)
        if running is not None and not running.is_set():
            return running
        done = _renewals[key] = threading.Event()

    def run() -> None:
        try:
            check_in(force=force, key=key)
        except Exception as problem:  # noqa: BLE001 - a missed renewal is retried at the next start
            log.debug("licence not renewed: %s", problem)
        finally:
            done.set()
        upload_in_background(key=key)

    threading.Thread(target=run, name="oragon-licence-renewal", daemon=True).start()
    return done


def _parse_period(line: str) -> typing.Optional[dict]:
    """One of the engine's per-period figures, parsed leniently: a line that
    is not a JSON object is None, never uploaded."""
    try:
        period = json.loads(line)
    except ValueError:
        return None
    return period if isinstance(period, dict) else None


def _batches(lines: typing.List[str], most: int) -> typing.List[typing.Tuple[int, typing.List[str]]]:
    """`lines` in runs of at most `most` lines and UPLOAD_BATCH_BYTES, each
    with how many of `lines` are sent once it and every run before it are.

    A line over UPLOAD_LINE_MAX_BYTES is left out, since the server could
    not store it, and the next line starts a new run: an upload's first line
    may chain from anything before it, so the gap is no chain break.
    O(n) over the lines."""
    runs: typing.List[typing.Tuple[int, typing.List[str]]] = []
    run: typing.List[str] = []
    size = 0
    for index, line in enumerate(lines):
        length = len(line.encode("utf-8", "surrogatepass"))
        over = length > UPLOAD_LINE_MAX_BYTES
        if run and (over or len(run) >= most or size + length > UPLOAD_BATCH_BYTES):
            runs.append((index, run))
            run, size = [], 0
        if not over:
            run.append(line)
            size += length
    if run:
        runs.append((len(lines), run))
    elif runs:  # lines left out at the end go with the last run
        runs[-1] = (len(lines), runs[-1][1])
    return runs


def _record_customer(line: str) -> typing.Optional[str]:
    """The customer a usage record was written under, if it says."""
    try:
        record = json.loads(line)
        body = record.get("body") if isinstance(record, dict) else None
        customer = body.get("customer") if isinstance(body, dict) else None
    except ValueError:
        return None
    return customer if isinstance(customer, str) and customer else None


def _record_time(line: str, field: str) -> typing.Optional[int]:
    try:
        record = json.loads(line)
        if field == "ts":
            record = record.get("body") if isinstance(record, dict) else None
        value = record.get(field) if isinstance(record, dict) else None
    except ValueError:
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _for_this_licence(path: Path, usage: typing.List[str], telemetry: typing.List[str],
                      key: typing.Optional[LicenseKey] = None
                      ) -> typing.Tuple[typing.List[str], typing.List[str], typing.Set[str]]:
    """The records this check-in may send: those written under the licence it
    renews, since a licence carries only its own. Records of another
    customer (from an account this machine used before) are set aside beside
    the originals, never sent, and said once; telemetry periods that ended by
    the last of them go with them. With no valid licence the customer is
    unknown, so everything is offered as before (`_renew`). An engine that
    names no customer sends everything, as before.
    Returns what to send, and the lines set aside."""
    if not usage and not telemetry:
        return usage, telemetry, set()
    status = license_status(path)
    customer = status.get("customer") if status.get("valid") else None
    if not isinstance(customer, str) or not customer:
        return usage, telemetry, set()
    other = [line for line in usage if _record_customer(line) not in (None, customer)]
    if not other:
        return usage, telemetry, set()
    times = (_record_time(line, "ts") for line in other)
    until = max((t for t in times if t is not None), default=None)
    old_periods = [line for line in telemetry
                   if until is not None and (_record_time(line, "period_end") or until + 1) <= until]
    for lines, record in ((other, _ledger_path(key)), (old_periods, _telemetry_path(key))):
        if lines:
            try:
                with open(record.with_name(record.name + ".other-licence"), "a") as out:
                    out.write("".join(line + "\n" for line in lines))
            except OSError:
                pass
    warn(log, "records_of_another_licence",
         "%d usage record(s) on this machine were written under another Oragon licence, so they "
         "cannot be sent with this one. They were set aside in %s and are not sent.",
         len(other), _ledger_path(key).with_name(_ledger_path(key).name + ".other-licence"))
    set_aside = set(other) | set(old_periods)
    return ([line for line in usage if line not in set_aside],
            [line for line in telemetry if line not in set_aside], set_aside)


def _still_held(held: typing.List[str], taken: typing.List[str], set_aside: typing.Set[str]) -> typing.List[str]:
    """What stays aside for the next check-in: everything held except what
    the server took and what was set aside as another licence's."""
    gone = set(taken) | set_aside
    return [line for line in held if line not in gone]


def _keep_unsent(sent: Path, unsent: typing.List[str]) -> None:
    """Leave only `unsent` aside for the next check-in: what the server took
    is deleted, never what it did not."""
    try:
        if unsent:
            _write_private(sent, "".join(line + "\n" for line in unsent))
        else:
            sent.unlink(missing_ok=True)
    except OSError:
        pass


def check_in(force: bool = False, activating: bool = False,
             key: typing.Optional[LicenseKey] = None) -> typing.Optional[Path]:
    """Fetch a fresh license if the cached one is missing or nearing expiry.

    Also uploads the usage ledger: check-in is the one moment the SDK and the
    server are guaranteed to be talking, so billing rides along with renewal.
    Returns the license path if a valid license is in place afterwards.

    `activating` is for a key being tried for the first time: a license still
    on disk proves nothing about the new key, so a rejection or an outage
    raises instead of riding on that license's window.

    `key` is a key given in code: its own licence and records, in its folder.
    """
    _checking_in.depth = getattr(_checking_in, "depth", 0) + 1
    try:
        return _check_in(force, activating, key)
    finally:
        _checking_in.depth -= 1


def _check_in(force: bool, activating: bool, key: typing.Optional[LicenseKey]) -> typing.Optional[Path]:
    path = license_path(key)
    now = int(time.time())
    # The engine judges the licence and says when to renew it: a licence for
    # another identity is no licence here, and one near its end is renewed
    # early enough for an outage to clear.
    status = license_status(path)
    expiry = license_expiry(path)
    if not force and status.get("valid") and not status.get("renew"):
        return path

    creds = load_credentials(key=key)
    if creds is None:
        return path if expiry is not None and expiry > now else None
    # A licence for this machine could never open here: say what to do
    # instead of fetching one.
    if device_fingerprint() == NO_MACHINE_ID:
        raise ModelLicenseError(body=NO_MACHINE_ID_MESSAGE, code="license")

    _require_transport_security(creds["server"])

    from . import _consent

    with _sending_records(key) as mine:
        # The licence itself renews either way; the records wait on the
        # machine until someone has agreed to them.
        return _renew(path, creds, now, expiry, activating, mine and _consent.records_agreed(key), key=key)


def _post_checkin(creds: typing.Dict[str, str], payload: typing.Dict[str, typing.Any]
                  ) -> typing.Tuple[typing.Optional[bytes], typing.Optional[str], typing.Optional[str]]:
    """One POST to /v1/license: (the licence issued, or the server's refusal,
    or why the server could not be heard). Exactly one is not None.

    A server that *answered* is not an outage, and saying "unreachable"
    about a rejection sends the reader to their firewall instead of to the
    sentence that tells them what happened."""
    request = urllib.request.Request(
        creds["server"].rstrip("/") + "/v1/license",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
            return response.read(), None, None
    except urllib.error.HTTPError as exc:
        # The server's sentence is quoted to the customer and the log; the
        # key is never, even if a server repeats it back.
        said = _server_said(exc).replace(
            creds["license_key"], "<device token>" if creds["license_key"].startswith(TOKEN_PREFIX) else "<licence key>")
        if exc.code < 500:
            # A decision about this license: a cap, a revocation, a ledger
            # that failed verification. The customer can act on it.
            return None, said, None
        # 5xx: the server broke rather than decided. Nothing for the customer
        # to act on, and the right move is the same as for an outage.
        return None, None, f"the license server failed: {said}"
    except (urllib.error.URLError, OSError) as exc:
        return None, None, f"the license server is unreachable: {exc}"


def _renew(path: Path, creds: typing.Dict[str, str], now: int, expiry: typing.Optional[int],
           activating: bool, mine: bool, key: typing.Optional[LicenseKey] = None) -> typing.Optional[Path]:
    """The check-in itself; `mine` says whether this process sends the records.

    The records go in batches (`_batches`), oldest first, one check-in each,
    so a busy machine's day never makes one request too large to take. Each
    check-in renews the licence; the first that fails ends the round, and
    what it and later batches carried waits for the next check-in."""
    usage = _take_for_sending(_ledger_path(key)) if mine else []
    # Telemetry rides along with usage: counts and maxima per period, never
    # content, written by the engine beside the ledger and uploaded on the
    # same trips. Sent only when there is some; a free deployment writes
    # none, and the payload is unchanged for it.
    telemetry = _take_for_sending(_telemetry_path(key)) if mine else []
    held_usage, held_telemetry = usage, telemetry
    usage, telemetry, set_aside = _for_this_licence(path, usage, telemetry, key)
    usage_runs = _batches(usage, UPLOAD_BATCH_LINES)
    telemetry_runs = _batches(telemetry, UPLOAD_BATCH_PERIODS)
    usage_sent = telemetry_sent = 0
    renewed = False
    refused = outage = None
    for index in range(max(len(usage_runs), len(telemetry_runs), 1)):
        usage_end, usage_run = usage_runs[index] if index < len(usage_runs) else (len(usage), [])
        telemetry_end, telemetry_run = (telemetry_runs[index] if index < len(telemetry_runs)
                                        else (len(telemetry), []))
        payload: typing.Dict[str, typing.Any] = {
            "license_key": creds["license_key"],
            "device_fingerprint": device_fingerprint(),
            "usage": usage_run,
        }
        periods = [period for period in map(_parse_period, telemetry_run) if period is not None]
        if periods:
            payload["telemetry"] = periods
        issued, refused, outage = _post_checkin(creds, payload)
        if issued is None:
            break
        _write_private(path, issued.decode())
        renewed = True
        usage_sent, telemetry_sent = usage_end, telemetry_end

    if not renewed and refused is not None and (usage or telemetry):
        # Refused with records on board, and no licence yet to say whose they
        # are: they may be another account's. Renew without them; they stay
        # here, and the next check-in, with this licence's customer known,
        # sends only its own.
        issued, refused, outage = _post_checkin(creds, {
            "license_key": creds["license_key"], "device_fingerprint": device_fingerprint(), "usage": []})
        if issued is not None:
            _write_private(path, issued.decode())
            renewed = True

    # The server has what it took; only that is deleted, never the files the
    # engine went on writing. Uploading and deleting in this order means a
    # crash between the two double-reports rather than losing records; the
    # server discards duplicates.
    if mine and (renewed or set_aside):
        _keep_unsent(_aside(_ledger_path(key)), _still_held(held_usage, usage[:usage_sent], set_aside))
        _keep_unsent(_aside(_telemetry_path(key)), _still_held(held_telemetry, telemetry[:telemetry_sent], set_aside))

    if renewed:
        if refused is not None:
            warn(log, "usage_upload_refused",
                 "the license server refused part of this machine's usage records: %s. "
                 "The license was renewed; the records are kept and sent again at the next check-in.",
                 refused)
        elif outage is not None:
            log.debug("%s; the rest of the records go at the next check-in", outage)
        return path

    if refused is not None:
        if expiry is not None and expiry > now and not activating:
            # ...but not by breaking software that is still inside the
            # window it already holds. The rejection is about the *next*
            # window; warn now so the expiry is not the first anyone
            # hears of it, and keep serving until then.
            warn(log, "licence_renewal_refused",
                "license renewal rejected: %s. This machine keeps working "
                "until the current license expires (in %d day(s)); after "
                "that it stops until the rejection is resolved.",
                refused,
                max(0, (expiry - now) // 86_400),
            )
            return path
        raise ModelLicenseError(
            body=f"the license server rejected this: {refused}\nserver: {creds['server']}",
            code="license",
        ) from None

    if expiry is not None and expiry > now and not activating:
        log.debug("%s; still inside the license window", outage)
        return path  # offline, but still inside the license window
    raise ModelLicenseError(
        body=f"no valid license and {outage}\nserver: {creds['server']}",
        code="license",
    ) from None


#: Where a free model's download links come from: Oragon's model link
#: service. $ORAGON_MODELS_SERVER overrides it.
FREE_MODELS_SERVER = "https://model.oragonlabs.com"


def models_server() -> str:
    """The model download service's address: $ORAGON_MODELS_SERVER, else ours."""
    return os.environ.get("ORAGON_MODELS_SERVER") or FREE_MODELS_SERVER


def model_download_links(model: str, free: bool = False) -> typing.List[typing.Dict[str, typing.Any]]:
    """Short-lived download links for a sealed model (`model_release`'s files)."""
    return model_release(model, free=free)[0]


def model_release(
    model: str, free: bool = False
) -> typing.Tuple[typing.List[typing.Dict[str, typing.Any]], typing.Dict[str, typing.Any]]:
    """Download links for a model, one per file, with each file's size and
    SHA-256, and what the service says about the release.

    A licensed sealed model comes from the licence server and needs this
    machine's licence. A free one (`free=True`) comes from the model download
    service with no credentials: a sealed free model (speech), whose files
    only the engine can open, or an open model from Oragon's catalogue, whose
    files are its publisher's own.

    Returns `([{"name", "url", "bytes", "sha256"}, ...], about)`, each entry
    checked for shape: a server answer is untrusted input like any other.
    `about` holds `version`, `notes`, `license`, `gpu_repo` and `save_as`
    (None when not given) and `sampling` (the publisher's recommended
    settings, `{}` when none).
    """
    if free:
        # No credentials read, none sent: nothing about this machine's account,
        # if it has one, goes to the service that hands out free models.
        server = models_server()
        body = {"model": model}
        # The engine's version, so the service hands out a release this
        # engine opens: a model sealed a newer way goes only to engines that
        # open it. Nothing about the machine or its account.
        from .local.engine import engine_version

        version = engine_version()
        if version is not None:
            body["engine"] = version
    else:
        creds = load_credentials()
        if creds is None:
            raise ModelLicenseError(
                body=(
                    f"{model} is delivered through your Oragon licence, and this "
                    "machine has not been activated.\nSign up (free) with "
                    "`python -m oragon signup`, then activate once with:\n"
                    "  python -m oragon activate --server <url>"
                ),
                code="license",
            )
        server = creds["server"]
        # The licence must be current first: it carries the key that opens
        # what is about to be downloaded.
        check_in()
        body = {
            "license_key": creds["license_key"],
            "device_fingerprint": device_fingerprint(),
            "model": model,
        }
    _require_transport_security(server)
    # Named for what was asked, so a failure points at the right service.
    source = "the model download service" if free else "the license server"
    request = urllib.request.Request(
        server.rstrip("/") + "/v1/models/download",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
            answer = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise ModelLicenseError(
            body=f"{source} would not provide {model}: {_server_said(exc)}",
            code="license",
        ) from None
    except (urllib.error.URLError, OSError) as exc:
        raise ModelLicenseError(
            body=f"could not reach {source} to download {model}: {exc}",
            code="license",
        ) from None
    except ValueError:
        raise ModelLicenseError(
            body=f"{source}'s answer for {model} was not readable; try again",
            code="license",
        ) from None

    files = answer.get("files") if isinstance(answer, dict) else None
    links: typing.List[typing.Dict[str, typing.Any]] = []
    for entry in files if isinstance(files, list) else []:
        if not isinstance(entry, dict):
            continue
        name, url, size, sha = (entry.get(k) for k in ("name", "url", "bytes", "sha256"))
        # A name is a plain file name: nothing that could climb out of the
        # model's directory.
        if (
            isinstance(name, str)
            and name
            and "/" not in name
            and "\\" not in name
            and name not in (".", "..")
            and isinstance(url, str)
            and url.startswith("https://")
            and isinstance(size, int)
            and size >= 0
            and isinstance(sha, str)
            and len(sha) == 64
        ):
            links.append({"name": name, "url": url, "bytes": size, "sha256": sha.lower()})
    if not links:
        raise ModelLicenseError(
            body=f"{source} offered no files for {model}; contact support if this persists",
            code="license",
        )

    def text(field: str) -> typing.Optional[str]:
        value = answer.get(field)
        return value[:2000] if isinstance(value, str) and value else None

    sampling = answer.get("sampling")
    if not isinstance(sampling, dict):
        sampling = {}
    about: typing.Dict[str, typing.Any] = {field: text(field) for field in ("version", "notes", "license",
                                                                         "gpu_repo", "save_as")}
    # Numbers only: what a publisher recommends sampling at, shown, never applied.
    about["sampling"] = {k: v for k, v in sampling.items()
                         if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)}
    return links, about


def ensure_licensed(model_path: str, key: typing.Optional[LicenseKey] = None) -> None:
    """Make sure a sealed model's license is cached and current, before launch.

    Renews if due and raises `LicenseError` with instructions a human can
    follow. Plain models skip all of this.

    It hands nothing to the engine: the engine finds the license file itself
    and declines a sealed model without a valid one. This check exists so the
    person gets a message they can act on, raised before a process exists,
    rather than a failed engine start and a log line.
    """
    sealed_dir = os.path.isdir(model_path) and os.path.isfile(
        os.path.join(model_path, "sealed-manifest.json")
    )
    if not (model_path.endswith(".agm") or sealed_dir):
        return

    path = check_in(key=key)
    if path is not None and (license_expiry(path) or 0) > time.time():
        return

    if key is not None:
        raise ModelLicenseError(
            body=(
                "this model is sealed and the Oragon server issued no valid licence for "
                "the license_key given to this client. Check the key and its plan in "
                "your Oragon account."
            ),
            code="license",
        )
    raise ModelLicenseError(
        body=(
            "this model is sealed and this machine has no valid license.\n"
            "Activate once with:\n"
            "  python -m oragon activate --server <url>\n"
            "or set $ORAGON_LICENSE_KEY and $ORAGON_LICENSE_SERVER."
        ),
        code="license",
    )
