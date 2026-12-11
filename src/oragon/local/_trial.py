# A free account trying a sealed model on its own machine: the client side,
# which carries bytes between the engine and Oragon's server and decides
# nothing.
#
# The engine (`serve --trial`) makes every request and judges every reply:
# the session's model key arrives encrypted to a one-time key only the engine
# holds, and every chat request needs a ticket the server signed. This module
# only posts what the engine wrote, with the account's key, to the server that
# issued it, and hands back what the server said. Every decision is made by
# the engine or the server, not here.
#
# Which models are offered for trial is the server's and the download
# service's business: a sealed folder the download service hands out free,
# holding one sealed chat model, is a trial copy. Nothing here names a model.

import json
import threading
import typing
import urllib.error
import urllib.request
from pathlib import Path

from .._logging import logger as _root_logger

if typing.TYPE_CHECKING:
    from .._licensing import LicenseKey

log = _root_logger.getChild("trial")

_MANIFEST = "sealed-manifest.json"
OFFLINE = "This model's free trial needs an internet connection. Your other models still work offline."
_SEALED_SUFFIX = ".agm"


def _server() -> str:
    from .. import _checkin

    return _checkin._server()


def post(path: str, envelope: typing.Dict[str, typing.Any], with_key: bool = False,
         key: typing.Optional["LicenseKey"] = None) -> typing.Optional[dict]:
    """POST `envelope` to the server's `path`; its JSON answer, or None when
    the server could not be reached or did not answer usably (offline: the
    engine then refuses, which is the point). `with_key` brings the account
    key: `key`, a key given in code, before the machine's."""
    from .. import _checkin
    from .._licensing import SERVER_TIMEOUT_S

    server = _server()
    body = dict(envelope)
    if with_key:
        account_key = _checkin._account_key(server, key)
        if account_key:
            body["license_key"] = account_key
    request = urllib.request.Request(
        f"{server.rstrip('/')}{path}",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
            answer = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        log.debug("the trial server declined (%s)", exc.code)
        return None
    except (OSError, ValueError) as exc:
        log.debug("could not reach the trial server: %s", exc)
        return None
    return answer if isinstance(answer, dict) else None


def is_trial_copy(model_path: typing.Optional[str]) -> bool:
    """Whether `model_path` is a trial copy: one sealed file in a sealed
    folder the download service handed out, as `trial_copy` installs it."""
    if not model_path or not model_path.endswith(_SEALED_SUFFIX):
        return False
    folder = Path(model_path).parent
    return (folder / _MANIFEST).is_file() and _sealed_names(folder) == [Path(model_path).name]


def _sealed_names(folder: Path) -> typing.Optional[typing.List[str]]:
    try:
        manifest = json.loads((folder / _MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list):
        return None
    names = [f.get("sealed") for f in files if isinstance(f, dict)]
    return names if all(isinstance(n, str) for n in names) else None


def _chat_file(folder: Path) -> typing.Optional[str]:
    names = _sealed_names(folder)
    if names is None or len(names) != 1 or not names[0].endswith(".gguf" + _SEALED_SUFFIX):
        return None
    path = folder / names[0]
    return str(path) if path.is_file() else None


def trial_copy(model: str) -> typing.Optional[str]:
    """The trial copy of `model`: installed, or fetched now from the download
    service where downloads are allowed. None when the service offers no such
    model (it decides what exists) or the name is not a plain one."""
    from .download import auto_download_enabled, download_speech, model_cache_dir, _PLAIN_NAME
    from .._core.api_error import ApiError

    if not _PLAIN_NAME.fullmatch(model):
        return None
    installed = model_cache_dir() / model
    if (installed / _MANIFEST).is_file():
        return _chat_file(installed)
    if not auto_download_enabled():
        return None
    try:
        folder = download_speech(model)
    except ApiError:
        return None
    return _chat_file(folder)


def open_session(reader: typing.BinaryIO, writer: typing.BinaryIO,
                 key: typing.Optional["LicenseKey"] = None) -> None:
    """The engine's first line asks for a session: post it with the
    account's key, and write the server's answer back (or that it could not
    be reached). The engine judges it and either loads the model or says why
    not, which the caller reads as the engine's first event."""
    line = reader.readline()
    try:
        event = json.loads(line)
    except ValueError:
        return  # not a trial handshake: the caller reads whatever it was as a startup failure
    if not isinstance(event, dict) or event.get("type") != "trial_session":
        return
    reply = post("/v1/trial/session", event.get("request") or {}, with_key=True, key=key)
    answer = {"type": "trial_session", "offline": True} if reply is None else {"type": "trial_session",
                                                                              "reply": reply}
    writer.write(json.dumps(answer).encode() + b"\n")
    writer.flush()


def ticket(control: typing.Callable[[dict], dict], request_id: str) -> None:
    """Get the ticket the next request will use: the engine writes the
    request, the server signs the ticket, the engine holds it. Raises the
    engine's typed refusal (offline, allowance used, ...) when there is none."""
    from .errors import error_for

    asked = control({"type": "trial_ticket_request", "id": request_id})
    reply = post("/v1/trial/ticket", asked.get("request") or {})
    if reply is None:
        # Nothing reached the engine: it still waits on this request, and the
        # next try asks the server the same, which charges it once.
        raise error_for("trial_ticket_required", OFFLINE)
    control({"type": "trial_ticket", "id": request_id + "-reply", "reply": reply})


def end(control: typing.Callable[[dict], dict], request_id: str) -> None:
    """Settle the last ticket and close the session, best effort: a session
    not ended here is ended by the server at its expiry, and its last ticket
    charged in full."""
    try:
        asked = control({"type": "trial_end", "id": request_id})
    except Exception:  # noqa: BLE001 - closing must never raise
        return
    post("/v1/trial/ticket", asked.get("request") or {})


def settle_in_background(request: typing.Any) -> None:
    """Post the engine's wind-down request (it settles the last ticket) on a
    thread: the engine has already exited, so nothing waits on this."""
    if isinstance(request, dict):
        threading.Thread(target=post, args=("/v1/trial/ticket", request), daemon=True).start()
