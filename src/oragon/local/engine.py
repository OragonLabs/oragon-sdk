"""Process manager for the resident Rust inference server.

Python's only job here is transport: serialise a request to one line of JSON,
write it to a pipe, and read lines back. Tokenization, prefill, sampling and
detokenization all happen in native code inside the Rust process, so the
interpreter is never on the critical path of inference itself.

The server is started once and kept alive. That is the entire performance
argument: loading a multi-GB GGUF takes seconds, and a design that reloads it
per call would be dominated by that cost no matter how fast the kernels are.
"""

import atexit
import contextlib
import json
import os
import queue
import random
import re
import shutil
import signal
import socket
import stat
import functools
import subprocess
import sys
import threading
import time
import typing
import uuid
import warnings
import weakref
from collections import deque
from pathlib import Path

# Windows has no fcntl, and a top-level import would take the whole module
# (and every command that touches it) down with it. Only the shared-engine
# autostart uses the lock, and it degrades without one: racing starters all
# try to bind, the engine declines to steal a live socket, one wins.
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

from .. import _banner, _consent
from .._core.api_error import ApiError
from . import _trial, engine_fetch, engine_updates
from .._logging import logger as _root_logger
from .._messages import warn, worded
from .._version import PROTOCOL_VERSION
from ..config import config
from ..types.local_models import EmbeddingModels, LocalModels
from .errors import (
    EngineBusyWarning,
    AmbiguousModelError,
    EngineNotFoundError,
    ModelNotFoundError,
    CheckinRequiredError,
    EngineBusyError,
    EngineDiedError,
    EngineTimeoutError,
    InsufficientMemoryError,
    LocalEngineError,
    MalformedRequestError,
    ModelLicenseError,
    _BY_CODE,
    error_for,
    PaidPlanRequiredError,
)

if typing.TYPE_CHECKING:
    from .._licensing import LicenseKey

log = _root_logger.getChild("engine")

# Enough of a log to explain a failure, and no more. Bounded in *bytes* rather
# than lines because the point is to be O(1) in the size of the file: an engine
# that has been serving for a week has a log nothing should read whole to
# answer "why did this one start fail".
_LOG_TAIL_BYTES = 64 * 1024


def _warn_unused_gpu(ready: typing.Dict[str, typing.Any]) -> None:
    """Say once per start that an NVIDIA card is present and unused.

    On a GPU server, running quietly on the CPU looks like a slow engine
    rather than an install problem, so the engine's reason goes out at
    WARNING. Older engines
    omit the field, and then there is nothing to say.
    """
    unused = ready.get("unused_gpu")
    if not isinstance(unused, dict) or not unused.get("card"):
        return
    warn(log, "gpu_unused",
        "%s found but not used: %s. Running on %s. See `python -m oragon doctor`.",
        unused["card"],
        unused.get("reason") or "no reason given",
        ready.get("device") or "the CPU",
    )


def _device_name(device: str) -> str:
    """A greeting's device as a person reads it: `Apple M4 [MTL0] via MTL
    (11.8 GiB)` is `Apple M4, 11.8 GiB`."""
    name = re.sub(r"\s*\[[^\]]*\]", "", device)
    name = re.sub(r"\s+via\s+\S+", "", name)
    memory = re.search(r"\(([^()]*\d[^()]*)\)\s*$", name)
    name = re.sub(r"\s*\([^()]*\)\s*$", "", name).strip()
    return f"{name}, {memory.group(1)}" if memory else name


def _say_where_it_runs(ready: typing.Dict[str, typing.Any]) -> None:
    """Say once per start where the engine computes, so nobody has to guess
    whether their GPU is in use. An NVIDIA card left unused is said by
    `_warn_unused_gpu` instead, with its reason."""
    if isinstance(ready.get("unused_gpu"), dict) and ready["unused_gpu"].get("card"):
        return
    device = ready.get("device")
    if not isinstance(device, str) or not device.strip():
        return
    if device.strip().lower() == "gpu-server":
        warn(log, "running_on_gpu_server", "Oragon: running on the GPU, through its GPU model server.")
    elif _runs_on_gpu(device):
        warn(log, "running_on_gpu", "Oragon: running on the GPU (%s).", _device_name(device))
    elif device.strip() == "CPU":
        cores = os.cpu_count()
        warn(log, "running_on_cpu", "Oragon: running on the CPU%s. No GPU found.",
             f" ({cores} cores)" if cores else "")
    elif "forced" in device.lower():
        warn(log, "running_on_cpu_asked", "Oragon: running on the CPU, as asked (cpu=True).")
    # A speech-only engine (`cpu`) runs on the CPU by design: nothing to say.
@functools.lru_cache(maxsize=None)
def engine_shares_its_model(binary: str) -> bool:
    """Whether this engine build has `--listen`, the shared engine's socket.

    The free engine is built without it (the shared engine is part of the
    paid plans), and passed `--listen` it refuses the unknown argument and
    dies, so ask the binary rather than assume.
    """
    try:
        shown = subprocess.run(
            [binary, "--help"], capture_output=True, text=True, timeout=15
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return re.search(r"^\s+--listen(\s|$)", shown, re.M) is not None


def shared_engine_running(model: typing.Optional[str] = None) -> bool:
    """Whether a shared engine for `model` is already answering on its
    socket. A second engine asked to listen there would refuse to start."""
    path = default_socket_path(model)
    if not path.exists():
        return False
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(1)
    try:
        sock.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _failure(event: typing.Dict[str, typing.Any]) -> LocalEngineError:
    """The typed exception an engine's error event stands for."""
    return error_for(
        event.get("code"),
        event.get("message", "unknown local engine error"),
        event.get("retry_after_ms"),
    )


def _startup_refusal(event: typing.Any) -> typing.Optional[LocalEngineError]:
    """The typed error an engine's refusal to start stands for, or None.

    An engine that will not start says why in an error event: `lane_limit`
    for `slots=` past the plan, `paid_plan_required` for a shared engine
    without one. A known code is raised as its own type, so the caller sees
    the reason and the way past it rather than "the engine died".
    """
    if not isinstance(event, dict) or event.get("type") != "error":
        return None
    code = event.get("code")
    if code not in _BY_CODE or code == EngineDiedError.code:
        return None
    return error_for(code, str(event.get("message", "")))


def _refusal_in_log(path: Path) -> typing.Optional[LocalEngineError]:
    """The refusal a detached engine wrote on its way out, if that was why.

    Only the last line counts: the refusal is the final thing the engine
    writes before exiting, and the log is appended to across starts, so an
    earlier line may be an old start's reason rather than this one's.
    """
    lines = log_tail(path, lines=1).splitlines()
    if not lines:
        return None
    try:
        event = json.loads(lines[-1])
    except ValueError:
        return None
    return _startup_refusal(event)


def log_tail(path: Path, lines: int = 20) -> str:
    """The end of an engine log, or `""` if there is nothing to read. The
    engine cleans everything it writes (its own output passes through its
    redactor), so the file holds nothing to redact here."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - _LOG_TAIL_BYTES))
            raw = handle.read()
    except OSError:
        return ""
    # A byte-bounded read can land mid-line and mid-codepoint; `replace` keeps
    # the decode from raising, and the first line is dropped as possibly partial
    # only when the window really did start mid-file.
    kept = raw.decode("utf-8", "replace").splitlines()
    if len(raw) == _LOG_TAIL_BYTES and kept:
        kept = kept[1:]
    return "\n".join(kept[-lines:]).strip()


# Without the suffix the binary is simply never found on Windows.
_EXE = "serve.exe" if os.name == "nt" else "serve"

# A wheel may ship the engine alongside the Python package.
_BUNDLED = Path(__file__).resolve().parent.parent / "_bin"


_BUILD_HINT = (
    "The SDK fetches its engine from Oragon the first time it is needed. Without\n"
    "internet (or with ORAGON_AUTO_DOWNLOAD=0), provide it in any one of these ways:\n"
    "  - install it from an offline bundle, or an OS package that puts it under\n"
    "    /opt/oragon or /usr/local\n"
    "  - put it anywhere and set $ORAGON_SERVE_BIN to its path\n"
    "  - on a machine with internet:  python -m oragon download engine"
)


def _install_prefixes() -> typing.List[Path]:
    """Conventional install roots, most specific first."""
    prefixes = [Path("/opt/oragon"), Path("/usr/local"), Path("/usr")]
    if os.name == "nt":
        program_files = os.environ.get("ProgramFiles")
        if program_files:
            prefixes.insert(0, Path(program_files) / "Oragon")
    return prefixes


def _data_home() -> Path:
    """Per-user data directory, where a downloaded model would land."""
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg)
    if os.name == "nt":
        appdata = os.environ.get("LOCALAPPDATA")
        if appdata:
            return Path(appdata)
    return Path.home() / ".local" / "share"


def _binary_candidates() -> typing.List[Path]:
    """Every place an engine binary might live, in priority order.

    The order is deliberate: a bundled copy beats an installed one, which
    beats the one fetched on first use. `$ORAGON_SERVE_BIN` beats them all
    (`_resolve_binary`).
    """
    candidates = [_BUNDLED / _EXE]

    # A name of its own on PATH: a bare `serve` is far too generic to claim.
    on_path = shutil.which("oragon-serve")
    if on_path:
        candidates.append(Path(on_path))

    for prefix in _install_prefixes():
        candidates.extend(
            (prefix / _EXE, prefix / "bin" / _EXE, prefix / "libexec" / "oragon" / _EXE)
        )

    # The engine fetched for this release on first use (engine_fetch).
    candidates.append(engine_fetch.engine_dir() / engine_fetch.ENGINE_FILE)
    return candidates


def _model_dir_candidates() -> typing.List[Path]:
    """Every place GGUF files might live. Mirrors the engine's own order, so a
    client's error messages name the same models the engine would find."""
    candidates: typing.List[Path] = []

    binary = _found_binary()
    if binary is not None:
        # A self-contained install: /opt/oragon/{serve,models/}
        candidates.append(binary.parent / "models")
        # FHS: /usr/local/bin/serve -> /usr/local/share/oragon/models
        candidates.append(binary.parent.parent / "share" / "oragon" / "models")

    # The writable cache leads: with models downloaded on demand, this is where
    # they arrive, and it is the only candidate the SDK can create.
    candidates.insert(0, _data_home() / "oragon" / "models")
    candidates.extend(
        prefix / "share" / "oragon" / "models" for prefix in _install_prefixes()
    )
    return candidates


# What `serve --version` prints, and the only reliable way to tell our engine
# from something else wearing the same filename. `serve` is a name other
# programs claim too, and starting one of those would mean speaking the
# engine's protocol to an unrelated program.
_ENGINE_MARKER = "oragon-engine"


@functools.lru_cache(maxsize=32)
def _says_version(path: str) -> str:
    """What the file at `path` prints for `--version`, lower-cased; "" when it
    cannot be run. Cached: a handful of candidates are asked once per process,
    and the answer cannot change while a process runs."""
    try:
        finished = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        # Not executable, wrong architecture, hung: not something to start.
        return ""
    return f"{finished.stdout or ''}{finished.stderr or ''}".lower()


def _is_engine(path: str) -> bool:
    """Is the file at `path` our engine?

    Asked by running it, because nothing about the filename answers it. That
    is the same thing the caller was about to do anyway; the alternative is
    spawning an unknown program and speaking a protocol to it.
    """
    return _ENGINE_MARKER in _says_version(path)


def engine_version() -> typing.Optional[str]:
    """The version the engine this SDK would start reports ("0.1.7"), or None
    with no engine found. The download service hands each engine the newest
    release of a model it can open."""
    found = _found_binary()
    if found is None:
        return None
    words = _says_version(str(found)).split()
    if len(words) < 2 or words[0] != _ENGINE_MARKER:
        return None
    return words[1]


def _found_binary() -> typing.Optional[Path]:
    """The engine binary, or None. Never raises: used for error messages too."""
    if config.serve_bin:
        path = Path(config.serve_bin).expanduser()
        return path if path.exists() else None
    for candidate in _binary_candidates():
        if candidate.exists() and _is_engine(str(candidate)):
            return engine_updates.in_place_of(candidate)
    return None


# The engine's own fallback when no model is named. Mirrors the engine's
# default; the two must agree, because the socket path is built from it and a mismatch means client and engine look in different places.
DEFAULT_MODEL = "qwen2.5-1.5b"

#: What starts each line of the engine's start-up banner (`BANNER_MARK` in the
#: engine's HTTP door), so `oragon serve` shows the block as it is.
BANNER_MARK = "\u258f"


def default_socket_path(model: typing.Optional[str] = None) -> Path:
    """Where the shared engine for `model` listens when nobody names a path.

    Computed identically on the Rust side, so an engine started with `--listen`
    and a client asking for the shared engine find each other without either
    being configured.

    The path carries the model name because one machine may legitimately want
    several models resident at once. A single well-known path would make them
    fight over it, and whichever lost would answer with the wrong weights.
    Per-user, because the socket grants full use of the model, and short,
    because `AF_UNIX` paths are capped near 104 bytes. In lower case, so
    `qwen3-4b` finds the engine that loaded `Qwen3-4B-Q4_K_M.gguf`.
    """
    if config.socket:
        return Path(config.socket).expanduser()

    name = model or config.model or DEFAULT_MODEL
    # A path was given rather than a name; the engine names its socket after
    # what the file turns out to hold.
    if os.sep in str(name):
        name = _public_name(Path(str(name)))

    return _default_socket_dir() / f"oragon-{str(name).lower()}.sock"


def _default_socket_dir() -> Path:
    """The per-user directory default sockets live in.

    XDG_RUNTIME_DIR where the OS provides one (owner-only by specification).
    Otherwise a per-user directory under /tmp rather than a bare file in it:
    a flat /tmp path can be squatted by any local user, and whoever binds the
    name first receives every prompt sent to it. The directory is created
    0700 and ownership-verified (here and in the engine) before anything
    binds or connects inside it.
    """
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir)
    if not hasattr(os, "getuid"):
        # Windows: no uids, and no shared-engine lanes to bind here either,
        # but doctor and client construction still ask for the path. The
        # temp directory there is already per-user.
        import tempfile

        return Path(tempfile.gettempdir()) / "oragon"
    sandboxed = _macos_sandbox_temp_dir()
    if sandboxed is not None:
        return sandboxed / "oragon"
    return Path(f"/tmp/oragon-{os.getuid()}")


# <unistd.h>; missing from os.confstr_names, so passed by number.
_CS_DARWIN_USER_TEMP_DIR = 65537


@functools.lru_cache(maxsize=1)
def _macos_sandbox_temp_dir() -> typing.Optional[Path]:
    """The app's temp folder when running in a macOS App Sandbox, else None.

    The sandbox refuses writes to /tmp. Mirrors the engine's `sandbox_temp_dir`.
    """
    if sys.platform != "darwin":
        return None
    try:
        temp = os.confstr(_CS_DARWIN_USER_TEMP_DIR)
    except (OSError, ValueError):
        return None
    return Path(temp) if temp and "/Library/Containers/" in temp else None


def _ensure_private_socket_dir(directory: Path) -> None:
    """Create the default socket directory, declining one somebody else owns.

    /tmp is sticky and world-writable, so a directory already sitting at our
    per-user path could be anyone's, and its owner controls everything in
    it, including swapping a socket for their own. Mirrors the check the
    engine makes before binding.
    """
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(directory)
    if not stat.S_ISDIR(st.st_mode):
        raise EngineDiedError(
            body=f"{directory} is not a directory; declining to use it for engine sockets",
            code="engine_died",
        )
    if st.st_uid != os.getuid():
        raise EngineDiedError(
            body=(
                f"{directory} is owned by uid {st.st_uid}, not this user "
                f"(uid {os.getuid()}); someone else created it first. Remove it "
                f"or point ORAGON_SOCKET at a directory you own."
            ),
            code="engine_died",
        )


def _refuse_untrusted_socket(path: Path) -> None:
    """Refuse a default-path socket that this user does not own.

    The socket file is the engine: connecting sends it every prompt, and in a
    world-writable /tmp anybody could have planted a listener at a guessable
    name. Only paths this SDK derives are policed: an explicitly configured
    socket (ORAGON_SOCKET, socket_path=) is the operator's own trust
    decision, and group-shared deployments are legitimate there.
    """
    if path.parent != _default_socket_dir():
        return
    try:
        st = os.lstat(path)
    except OSError:
        return  # Absent: connecting will fail with the ordinary error.
    if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
        raise EngineDiedError(
            body=(
                f"the socket at {path} is owned by uid {st.st_uid}, not this "
                f"user (uid {os.getuid()}). Refusing to connect: prompts sent "
                f"there would go to whoever created it."
            ),
            code="engine_died",
        )


def model_cache_dir() -> Path:
    """Where downloaded models are written.

    Always a per-user, writable location. The places an *installed* engine lives
    (/opt, /usr/local) are read-only to the process that would be downloading,
    so they can be searched but never written to.
    """
    if config.model_dir:
        return Path(config.model_dir).expanduser()
    return _data_home() / "oragon" / "models"


def _model_dirs() -> typing.List[Path]:
    """Every directory that currently holds models.

    All of them, not the first: a model downloaded into the user cache and one
    baked into a container image are both legitimately present, and resolving
    against only one of them would hide the other.
    """
    if config.model_dir:
        return [Path(config.model_dir).expanduser()]
    seen, dirs = set(), []
    for candidate in _model_dir_candidates():
        resolved = candidate.expanduser()
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            dirs.append(resolved)
    return dirs


def _engine_to_start() -> Path:
    """The engine a start uses: `_resolve_binary`'s, after an engine Oragon
    withdrew is replaced or refused. Also keeps updates coming."""
    engine = engine_updates.choose(_resolve_binary())
    engine_updates.watch(engine)
    return engine


def prove_update(engine: Path, model: typing.Optional[str], **settings: typing.Any) -> None:
    """Before an updated engine serves anyone: start it once on `model` and ask
    it a question whose answer is known, so a wrong one is set aside and the
    engine before it serves. For the starts `LocalEngine` does not make
    itself. Nothing happens for an engine that has answered before."""
    if not model or not engine_updates.unproven(engine):
        return
    log.info("engine %s is new on this machine: checking it before it serves", engine_updates.version_of(engine))
    trying = LocalEngine(model=typing.cast(typing.Any, model), speech=False, **settings)
    try:
        trying.start()
    except ApiError as problem:
        # The start that follows meets the same, and says it better.
        log.debug("the new engine was not checked: %s", problem.body)
    finally:
        trying.close()


def _resolve_binary() -> Path:
    """Locate the engine binary, or explain every place that was looked."""
    if config.serve_bin:
        path = Path(config.serve_bin).expanduser()
        if not path.exists():
            raise EngineNotFoundError(body=f"$ORAGON_SERVE_BIN points at a missing file: {path}")
        if not _is_engine(str(path)):
            raise EngineNotFoundError(body=
                f"$ORAGON_SERVE_BIN points at something that is not the Oragon "
                f"engine: {path}\n(`{path} --version` does not identify it as one.)"
            )
        return path

    # The free engine this package carries: no download on a first run. A
    # machine on a paid plan still gets the paid engine.
    carried = engine_fetch.bundled()
    if carried is not None and _is_engine(str(carried)):
        return engine_updates.in_place_of(engine_fetch.for_this_machine(carried))

    candidates = _binary_candidates()
    impostors = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        if _is_engine(str(candidate)):
            if candidate == engine_fetch.engine_dir("free") / engine_fetch.ENGINE_FILE:
                # The free engine fetched earlier: a plan bought since then
                # gets the paid one.
                return engine_updates.in_place_of(engine_fetch.for_this_machine(candidate))
            return engine_updates.in_place_of(candidate)
        # `serve` is a filename other programs use. Starting one of those and
        # speaking our protocol at it produces a usage message and no clue
        # why, so it is skipped, and named in the error.
        impostors.append(candidate)

    fetched = _fetch_engine()
    if fetched is not None:
        return engine_updates.in_place_of(fetched)

    looked = "\n  ".join(str(p) for p in candidates)
    wrong = (
        "\n\nSkipped, because these exist but are some other program named "
        "`serve`:\n  " + "\n  ".join(str(p) for p in impostors)
        if impostors
        else ""
    )
    raise EngineNotFoundError(
        body=f"No Oragon engine found. Looked in:\n  {looked}{wrong}\n\n{_BUILD_HINT}"
    )


def _fetch_engine() -> typing.Optional[Path]:
    """This release's engine, fetched now because none is installed; None when
    fetching is switched off or fails (said once, in the log)."""
    from .download import auto_download_enabled

    if not auto_download_enabled():
        return None
    try:
        return engine_fetch.fetch_for_machine()
    except (ApiError, OSError) as exc:
        warn(log, "engine_fetch_failed", "%s", getattr(exc, "body", None) or exc)
        return None


_PACKAGING_SUFFIX = re.compile(r"-(?:instruct|chat|it)?-?(?:[fqi]\d+[_a-z0-9]*|bf16)$", re.IGNORECASE)


def _warn_if_under_pressure(event: typing.Dict[str, typing.Any]) -> None:
    """Pass on the engine's "next one might be declined", once per request.

    Emitted on a request that *succeeded*, because that is the only moment
    early enough for a caller to act: by the time they are being declined, the
    shedding this would have prompted is overdue. A warning rather than a log
    line so it can be filtered, counted, or escalated to an exception by the
    deployment that cares.
    """
    note = event.get("pressure")
    if not note or not isinstance(note, str):
        return
    warnings.warn(
        f"the engine is under pressure: {note}. This request was served; "
        "consider queueing or shedding work before the next one is declined.",
        EngineBusyWarning,
        stacklevel=4,
    )


def _public_name(path: Path) -> str:
    """The name a caller passes, recovered from a filename.

    Strips the packaging a caller never chose (the quantization, the
    `-instruct` tag), so errors offer back names in the form they take as input.
    """
    return _PACKAGING_SUFFIX.sub("", path.stem)


def _model_in(directory: Path, model: str, ignore_case: bool) -> typing.Optional[str]:
    """The file in `directory` that `model` names, or None.

    `ignore_case` finds `Qwen3-4B-Q4_K_M.gguf` for `qwen3-4b`: publishers
    capitalise their files, and a disk that ignores capitals (the default on
    macOS and Windows) already treats the two spellings as one file.
    """
    fold = str.lower if ignore_case else str
    wanted = fold(model)
    # Sealed and plain models are both models; a sealed one just needs a
    # license at load time. Plain wins a tie so development trees keep
    # loading instantly.
    matches = [
        path
        for pattern in ("*.gguf", "*.agm")
        for path in sorted(directory.glob(pattern))
        if fold(path.name).startswith(wanted)
    ]
    # An exact stem wins outright: a file named for the model asked for
    # is not ambiguous just because longer siblings share its prefix.
    matches = [path for path in matches if fold(path.stem) == wanted] or matches
    # A name is a prefix, so several files can answer to it, and picking
    # one of them quietly is the worst available option: the symptom is
    # "the model got worse", which sends the reader to the prompt or the
    # quantization, anywhere but file resolution.
    #
    # Two files are not a conflict when they are the same model twice:
    # `x.gguf` beside `x.agm` is the plain and sealed copy, and the rule
    # above already decides that. Distinct stems are a real ambiguity.
    if len({path.stem for path in matches}) > 1:
        names = "\n  ".join(sorted(path.name for path in matches))
        raise AmbiguousModelError(
            body=f"the name {model!r} matches more than one model in "
            f"{directory}:\n  {names}\n"
            "Names are matched as a filename prefix, so this one cannot "
            "say which you meant. Pass the fuller name (or a full path), "
            "or move the ones you did not mean out of that directory."
        )
    return str(matches[0]) if matches else None


def _find_model(model: str) -> typing.Optional[str]:
    """The on-disk path for a model name or path, or None if nowhere.

    The search half of `_resolve_model`, separated so callers can ask "is it
    here already?" without triggering the not-found handling. The daemon
    autostart path uses exactly that to fetch only what is genuinely absent.
    """
    path = Path(model).expanduser()
    if path.exists():
        return str(path)

    # An upstream reference ("org/repo:quant") is not a filename prefix, so
    # prefix matching below would never find it. Translate it to the file it
    # was fetched as, from the index written at download time: offline, so
    # naming a repo never costs a network round trip for a model already here.
    if "/" in model:
        from .download import _recall_repo, is_repo_ref

        if is_repo_ref(model):
            remembered = _recall_repo(model)
            if remembered:
                for directory in _model_dirs():
                    candidate = directory / remembered
                    if candidate.exists():
                        return str(candidate)
            return None

    # The name as typed first, in every directory; only then with capitals
    # ignored, so a name that matches exactly never changes its answer.
    directories = _model_dirs()
    for ignore_case in (False, True):
        for directory in directories:
            found = _model_in(directory, str(model), ignore_case)
            if found is not None:
                return found
    return None


def _callable_name(path: Path) -> str:
    """The shortest name that loads exactly `path`.

    The public name when it resolves back to this file; otherwise the full
    stem, which an exact match always wins. Without the check, importing a
    model beside a sibling that shares its prefix (`mymodel-q4_k_m.gguf` next
    to a third-party `mymodel.Q4_K_M.gguf`) advises a name that is refused as
    ambiguous on first use.
    """
    name = _public_name(path)
    try:
        found = _find_model(name)
    except AmbiguousModelError:
        found = None
    if found and Path(found).resolve() == path.resolve():
        return name
    return path.stem


def _resolve_model(model: typing.Optional[LocalModels]) -> typing.Optional[str]:
    """Turn a friendly model name into a GGUF path.

    An explicit path is used as-is. A bare name like "qwen2.5-1.5b" is matched as
    a prefix against the model directories. Returning None lets the engine
    apply its own default.
    """
    model = model or config.model
    if not model:
        return None

    found = _find_model(str(model))
    if found is not None:
        return found

    dirs = _model_dirs()

    # A shipped model that is simply not here yet fetches itself: disk
    # pre-check, progress, hash verification, atomic write; then resolution
    # proceeds as if it had always been present. ORAGON_AUTO_DOWNLOAD=0
    # forbids this for air-gapped deployments.
    from .download import auto_download_enabled, catalogue, catalogue_unreachable, maybe_download  # not at module top: download imports us

    fetched = maybe_download(str(model))
    if fetched is not None:
        return str(fetched)
    # A sealed model the download service offers free accounts to try,
    # online only: the service decides what exists.
    trial_copy = _trial.trial_copy(str(model))
    if trial_copy is not None:
        return trial_copy

    available = sorted(
        {
            _public_name(p)
            for directory in dirs
            for pattern in ("*.gguf", "*.agm")
            for p in directory.glob(pattern)
        }
    )
    searched = ", ".join(str(d) for d in dirs) or str(model_cache_dir())

    if not auto_download_enabled():
        # Nothing goes online then, not even to look a name up; name the
        # manual way.
        fix = f"Fetch it with:  python -m oragon download {model}"
    elif catalogue_unreachable():
        # The name may well be one Oragon offers: this machine could not ask.
        fix = (
            "Oragon's model list could not be reached, so it was not fetched "
            "(is this machine online?). Connect and try again, or place a "
            f".gguf file in {model_cache_dir()}"
            + (f". On this machine: {', '.join(available)}" if available else "")
        )
    elif available:
        fix = f"Available: {', '.join(available)}"
    else:
        names = ", ".join(sorted(catalogue())) or "`python -m oragon models` lists them"
        fix = (
            f"No models present. Fetch one with "
            f"`python -m oragon download <name>` (names: {names}), "
            f"or place a .gguf file in {model_cache_dir()}"
        )
    raise ModelNotFoundError(
        body=f"No GGUF model matching {model!r}. Searched: {searched}\n{fix}"
    )


#: Lanes every build serves without a licence. Used only to know whether a
#: start must wait for a licence; the engine decides what it grants.
_FREE_LANES = 16

#: The longest a start waits for a missing or expired licence before it goes
#: ahead on the free tier, the renewal carrying on behind it. The Rust SDK
#: waits the same (`licence::RENEWAL_WAIT`).
_LICENCE_WAIT_S = 10.0


def _refresh_licence(key: typing.Optional["LicenseKey"] = None, waits_in_full: bool = True) -> typing.Optional[str]:
    """Renew this machine's licence if it is due, and say why the engine will
    refuse it, if it will (`licence_refusal`).

    Fetching is the SDK's half of licensing and stays here, because it is
    network work. The engine resolves the licence file itself and judges it;
    this only renews, and passes on the engine's verdict for a log line.

    A licence that is still valid is renewed in the background: the engine
    runs on it now and reads the new file when it lands. One that is missing
    or has run out is waited for, so the engine starts licensed, but no more
    than `_LICENCE_WAIT_S` unless the start depends on it (`waits_in_full`:
    more lanes than the free four, asked for by number). Past that wait the
    start goes ahead on the free tier, the renewal carries on, and the
    engine takes the licence up when it lands. So a licence server that is
    slow, down or silently blocked holds a start up for seconds, never for
    the server timeout. The Rust SDK does the same (`licence::prepare`).

    Only when this machine has credentials or a cached licence at all; a
    machine that never activated does not go looking for a server. Any licence
    fault is a log line, never an error: plain models are free. `key`, a key
    given in code, has its own licence in its own folder.
    """
    from .. import _licensing

    try:
        path = _licensing.license_path(key)
        if _licensing.load_credentials(key=key) is None and not path.exists():
            return None
        status = _licensing.license_status(path)
        if status.get("valid"):
            if key is None and not status.get("paid") and _plan_check_due(path):
                _follow_plan_change()
            else:
                _licensing.renew_in_background(key=key)
            return _licensing.licence_refusal(path)
        if not waits_in_full:
            done = _licensing.renew_in_background(key=key)
            if done is not None and not done.wait(_LICENCE_WAIT_S):
                warn(log, "licence_renewal_pending",
                     "the licence server has not answered in %.0f s, so this start goes ahead on up "
                     "to %d lanes; the licence is used as soon as it arrives, and its lanes from the "
                     "next start", _LICENCE_WAIT_S, _FREE_LANES)
            return _licensing.licence_refusal(path)
        renewed = _licensing.check_in(key=key)
        # Renewal waits for the end of the window; the records do not.
        _licensing.upload_in_background(key=key)
        return _licensing.licence_refusal(renewed if renewed is not None else path)
    except Exception as problem:  # noqa: BLE001 - metering must never stop a plain model
        log.debug("licence not renewed: %s", problem)
    return None


#: How often a machine whose licence is not a paid plan's asks the server
#: whether its account has bought one since: a plan bought on the website
#: then reaches machines already set up within the hour, not at the end of
#: the licence's window.
_PLAN_CHECK_EVERY_S = 3600


def _plan_check_due(licence: Path) -> bool:
    """Whether the hourly plan check is due; marks it taken when it is."""
    mark = licence.with_name(".plan-checked")
    try:
        if time.time() - mark.stat().st_mtime < _PLAN_CHECK_EVERY_S:
            return False
    except OSError:
        pass
    try:
        mark.touch()
    except OSError:  # a folder that cannot be written: checked at every start
        pass
    return True


def _follow_plan_change() -> None:
    """Renew the licence now, off the caller's thread. When it comes back a
    paid plan's, fetch the paid engine for the next start and say so once;
    with downloads switched off, say the command instead."""

    def run() -> None:
        from .. import _licensing
        from .download import auto_download_enabled

        try:
            done = _licensing.renew_in_background(force=True)
            if done is None:
                return
            done.wait()
            if engine_fetch.installed("pro") is not None:
                return
            # Judged by the free engine itself: asking through the usual
            # route would fetch the paid engine on the way, unannounced.
            judge = engine_fetch.installed("free") or engine_fetch.bundled()
            if judge is None or not _licensing.license_status(_licensing.license_path(),
                                                               binary=judge).get("paid"):
                return
            if not auto_download_enabled():
                warn(log, "plan_now_paid_offline", "this machine's plan is now a paid one; get its "
                     "engine with: python -m oragon download engine")
                return
            engine_fetch.fetch(which="pro")
            warn(log, "plan_now_paid", "this machine's plan is now a paid one: its engine is ready "
                 "and runs from the next start")
        except Exception as problem:  # noqa: BLE001 - tried again at the next hourly check
            log.debug("plan change not followed: %s", problem)

    threading.Thread(target=run, name="oragon-plan-check", daemon=True).start()


def _is_sealed_artifact(model: str) -> bool:
    """A sealed file, or a sealed checkpoint directory (the GPU tier's shape)."""
    if model.endswith(".agm"):
        return True
    return os.path.isdir(model) and os.path.isfile(os.path.join(model, "sealed-manifest.json"))


def _preflight_memory(
    model_path: typing.Optional[str],
    n_ctx: int,
    draft_path: typing.Optional[str] = None,
    slots: int = 1,
) -> None:
    """Refuse to load a model the machine does not have room for.

    The failure this prevents is worse than an exception: a model bigger than
    available RAM does not error, it swaps, and on a laptop that reads as
    "the SDK froze my machine". So before any load: model file size, plus a
    KV-cache/runtime allowance scaled by the requested context, plus a fixed
    headroom the rest of the system keeps (on Apple Silicon the GPU shares
    this memory with everything else, so taking the last byte is the crash).

    Deliberately conservative and deliberately escapable: the numbers are
    estimates, so `ORAGON_MEMORY_CHECK=0` turns the check off for the
    operator who knows better. When free memory cannot be determined the
    check does not block: this is a guard rail, not a security boundary,
    and guessing "no" on unknown hardware would strand legitimate users.
    """
    raw = (getattr(config, "memory_check", None) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return
    if not model_path:
        return  # engine-side default model; the engine owns that decision
    try:
        model_bytes = Path(model_path).stat().st_size
    except OSError:
        return
    # A draft model is resident alongside the main one, so it counts too.
    if draft_path:
        try:
            model_bytes += Path(draft_path).stat().st_size
        except OSError:
            pass

    from .._doctor import _ram_bytes

    total, available = _ram_bytes()

    # KV cache priced from the model's own attention geometry: the header
    # names layers, KV heads and head widths, and the cost per token follows
    # arithmetically. This matters because the models differ by an order of
    # magnitude (qwen2.5's aggressive GQA runs ~28 KB/token where phi-4-14b
    # runs ~205 KB), so one worst-case constant would price a 4 GB load as
    # 21 GB at large windows. Sealed weights and unreadable headers fall back
    # to that worst-case allowance: coarse, never under. Every lane holds its own
    # context (the engine allocates ctx x slots), so the bill scales with
    # the lane count; runtime and compute buffers ride on top.
    from .gguf import read_geometry

    geometry = read_geometry(model_path)
    per_token = (
        geometry.cache_bytes_per_token() if geometry is not None else 256 * 1024
    )
    kv_bytes = n_ctx * max(slots, 1) * per_token
    overhead = max(1024**3, kv_bytes + 512 * 1024**2)
    headroom = 2 * 1024**3
    needed = model_bytes + overhead
    gb = 1024**3

    # The hard decline keys on TOTAL memory: a model that cannot fit beside
    # the OS will swap-freeze the machine no matter what closes. Instantaneous
    # "available" is deliberately NOT a decline signal: macOS reports file
    # cache as used, so an idle 16 GB laptop can look like it has 3 GB free
    # and a check keyed on that declines models the machine runs comfortably.
    if total is not None and needed > total - headroom:
        raise InsufficientMemoryError(
            body=(
                f"loading this model needs about {needed / gb:.1f} GB, and "
                f"this machine has {total / gb:.1f} GB in total (the system "
                f"keeps ~{headroom / gb:.0f} GB of that).\n"
                "Try a smaller model or a smaller n_ctx. If you know this "
                "machine can take it, set ORAGON_MEMORY_CHECK=0."
            ),
            code="out_of_memory",
        )

    # Fits the machine but memory looks tight right now: warn, don't block.
    # The OS can usually reclaim cache, and a false decline strands the user.
    if available is not None and needed > available:
        warn(log, "memory_low",
            "model needs ~%.1f GB and only ~%.1f GB looks free right now; "
            "loading may be slow, so close some applications if the machine stalls",
            needed / gb,
            available / gb,
        )


# The engine most recently constructed in this process, weakly held. This is
# what lets `EngineRetriever()` need no arguments: an application that made a
# client already named its engine, and asking again is ceremony. Weak, so the
# registry never keeps a closed client's engine alive.
_current: typing.Optional["weakref.ref[LocalEngine]"] = None


def current_engine() -> typing.Optional["LocalEngine"]:
    """The most recently constructed engine still alive, or None.

    "Most recent" is the right tie-break for the common case of exactly one;
    a process juggling several engines should pass the one it means
    explicitly rather than lean on construction order.
    """
    return _current() if _current is not None else None


def _check_protocol(greeting: typing.Dict[str, typing.Any]) -> None:
    """Refuse to talk across an incompatible wire protocol.

    The greeting may carry the engine's protocol number. Absent means an engine
    from before the field existed: protocol 1, which every SDK speaks. Present
    and different means one side must be upgraded, and saying which beats every
    downstream symptom of a silent mismatch (hung requests, misparsed events).
    """
    spoken = greeting.get("protocol")
    if spoken is None or not isinstance(spoken, int) or spoken == PROTOCOL_VERSION:
        return
    version = greeting.get("version", "unknown")
    if spoken > PROTOCOL_VERSION:
        fix = "upgrade the SDK:  pip install --upgrade oragon"
    else:
        fix = "upgrade the engine, or pin an older SDK that speaks its protocol"
    raise EngineDiedError(
        body=(
            f"engine (version {version}) speaks wire protocol {spoken}; this SDK "
            f"speaks {PROTOCOL_VERSION}. They cannot talk safely: {fix}."
        ),
        code="engine_died",
    )


def _key_given_in_code(
    license_key: typing.Optional[str],
    socket_path: typing.Optional[typing.Union[str, Path]],
    extra_args: typing.Optional[typing.Sequence[str]],
    device_token: typing.Any = None,
) -> typing.Optional["LicenseKey"]:
    """The licence key a client was given in code, checked, or None.

    It stands in for $ORAGON_LICENSE_KEY for that client alone: its licence
    is fetched into a folder of its own and the engine is named that file, so
    the machine's licence and other keys' are never read or replaced. Checked
    before anything is resolved or downloaded, and every refusal says what is
    wrong without repeating the key.
    """
    if license_key is None and device_token is None:
        return None
    if license_key is not None and device_token is not None:
        raise ValueError("give the client a licence key or a device token, not both")
    from .._licensing import LicenseKey, _config_dir

    key = LicenseKey(license_key) if license_key is not None else LicenseKey.device_token(device_token)
    if socket_path:
        raise ValueError(
            "license_key and device_token apply to an engine this client starts itself; a shared or "
            "remote engine runs on the licence of the machine it runs on. Activate that "
            "machine with `python -m oragon activate`, or set ORAGON_LICENSE_KEY "
            "where it starts."
        )
    if any(arg == "--license" or arg.startswith("--license=") for arg in extra_args or ()):
        raise ValueError("give the client a licence key or a licence file, not both")
    try:
        _config_dir()
    except (RuntimeError, KeyError):  # Path.home() with no home directory
        raise ValueError(
            "no home directory to keep the licence for license_key in: set "
            "XDG_CONFIG_HOME to a folder this user can write"
        ) from None
    # A token function that has never given a token here has no licence folder:
    # asking for it now says so here, not at the engine's first start.
    _ = key.folder
    return key


# How long a private engine may take to become ready. Loading a model is
# unbounded in principle (a cold multi-GB file on a slow disk).
_STARTUP_TIMEOUT = 600.0
# How long a new engine may take over each part of its test question.
_QUESTION_TIMEOUT = 120.0


# The signals a process dies of when its own code faults: an abort (the
# accelerator's driver or the engine giving up on an error it cannot handle),
# a bad memory access, a trap. Deliberately not SIGKILL, SIGTERM or SIGINT:
# those come from outside (an operator, a service manager, the system's
# out-of-memory killer), and a fresh start on the CPU is no answer to any of
# them. Nor SIGILL, which points at the processor, not the GPU.
_CRASH_SIGNALS = frozenset(
    getattr(signal, name)
    for name in ("SIGABRT", "SIGSEGV", "SIGBUS", "SIGTRAP")
    if hasattr(signal, name)
)


def _crashed(code: typing.Optional[int]) -> bool:
    """Whether an engine's exit status is a crash rather than an exit.

    POSIX reports death by signal as a negative code. Windows has no signals:
    an abort exits with 3, and a fault with an NTSTATUS error (0xC0000000 and
    up). The engine's own exits are 0 and 1, so neither is mistaken for one.
    """
    if code is None:
        return False
    if os.name == "nt":
        return code == 3 or (code & 0xFFFFFFFF) >= 0xC0000000
    return code < 0 and -code in _CRASH_SIGNALS


def _exit_text(code: int) -> str:
    """An exit status, written the way Rust's `ExitStatus` displays it."""
    if code < 0:
        try:
            return f"signal: {-code} ({signal.Signals(-code).name})"
        except ValueError:
            return f"signal: {-code}"
    if os.name != "nt":
        return f"exit status: {code}"
    return f"exit code: {code:#x}" if code >= 0x80000000 else f"exit code: {code}"


def _runs_on_gpu(device: typing.Any) -> bool:
    """Whether a greeting's `device` is a GPU: not the CPU (`CPU`, `CPU
    (forced)`, a speech-only engine's `cpu`) and not the forwarding backend,
    whose model runs in a model server of its own."""
    name = device.strip().lower() if isinstance(device, str) else ""
    return bool(name) and not name.startswith("cpu") and name != "gpu-server"


def _end_process_group(group: int, wait: float = 10.0) -> None:
    """End whatever is left of a private engine's process group once the engine
    has gone: politely, then outright. A GPU model server's own processes can
    outlive the engine that started them and hold the card's memory, so the
    next start would find it full. Returns once the group is empty, or after
    `wait` plus a few seconds more for the outright kill."""
    if not hasattr(os, "killpg"):
        return
    for sig, limit in ((signal.SIGTERM, wait), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(group, sig)
        except (ProcessLookupError, PermissionError):
            return  # nothing left, or no longer ours
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            try:
                os.killpg(group, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.1)


class LocalEngine:
    """Owns one resident Rust server process and talks JSONL to it.

    Concurrency contract, stated once so callers can rely on it:

    - Concurrent requests are all accepted and forwarded; the engine batches
      them. Nothing on the Python side serialises requests, and each thread
      reads only its own request's events.
    - Past the engine's queue depth, a request fails fast with
      `EngineBusyError`; nothing was started, so retrying is safe. The SDK
      already retries transient pressure itself; this is what sustained
      saturation looks like.
    - This class is thread-safe. Many threads (or asyncio tasks via the async
      client) may share one engine; several processes may share one via
      `engine="shared"`.

    Crash contract: if the engine process dies, the in-flight request raises
    `EngineDiedError` with the engine's last stderr attached. The next call
    starts a replacement automatically (`starts` counts how many times that
    has happened, because a silent crash loop is a real problem), and the
    reason for the previous death is logged once at WARNING when the
    replacement comes up. An engine that crashed or stopped answering on the
    GPU is replaced on the CPU, and every start after it too
    (`fell_back_to_cpu`; off with `cpu_fallback=False`); one that fails to
    start on the GPU is started again on the CPU at once.
    """

    def __init__(
        self,
        *,
        model: typing.Optional[LocalModels] = None,
        gpu_server: typing.Optional[str] = None,
        reproducible: bool = False,
        answer_cache: typing.Optional[str] = None,
        answer_cache_entries: typing.Optional[int] = None,
        answer_cache_memory: typing.Optional[int] = None,
        answer_cache_ttl: typing.Optional[float] = None,
        kv_pool: typing.Optional[typing.Union[int, str]] = None,
        n_ctx: int = 4096,
        slots: typing.Optional[int] = None,
        max_queue: typing.Optional[int] = None,
        max_queue_wait: typing.Optional[float] = None,
        gpu_memory_warn: typing.Optional[float] = None,
        gpu_memory_refuse: typing.Optional[float] = None,
        threads: typing.Optional[int] = None,
        threads_batch: typing.Optional[int] = None,
        ubatch: typing.Optional[int] = None,
        numa: typing.Optional[str] = None,
        kv_type: typing.Optional[str] = None,
        mlock: bool = False,
        verbose: bool = False,
        cpu: bool = False,
        cpu_fallback: bool = True,
        heartbeat: float = 30.0,
        unresponsive_after: float = 10.0,
        timeout: typing.Optional[float] = 900.0,
        socket_path: typing.Optional[typing.Union[str, Path]] = None,
        token: typing.Optional[str] = None,
        autostart: bool = True,
        idle_timeout: float = 900.0,
        autostart_timeout: float = 300.0,
        draft_model: typing.Optional[LocalModels] = None,
        draft_tokens: typing.Optional[int] = None,
        draft_p_min: typing.Optional[float] = None,
        draft_max_batch: typing.Optional[int] = None,
        draft_force: bool = False,
        warm_prompt: typing.Optional[typing.Union[str, typing.Sequence[str]]] = None,
        state_cache_gb: typing.Optional[float] = None,
        embed_model: typing.Optional[EmbeddingModels] = None,
        extra_args: typing.Optional[typing.Sequence[str]] = None,
        speech_only: bool = False,
        speech: bool = True,
        defer_default_model: bool = False,
        license_key: typing.Optional[str] = None,
        device_token: typing.Any = None,
    ):
        self._license_key = _key_given_in_code(license_key, socket_path, extra_args, device_token)
        # The split a client with no chat model named runs as (client.py,
        # `_build_local_engines`): `speech_only` starts an engine with no chat
        # model at all; `speech=False` leaves speech out of the chat engine,
        # which has its own; `defer_default_model` resolves (and if need be
        # downloads) the default chat model when this engine first starts,
        # which is the first chat call, never before.
        self._speech_only = speech_only
        self._speech = speech
        self._defer_default_model = defer_default_model and not speech_only and model is None
        # With a socket, this process attaches to a daemon that already holds
        # the model; without one it spawns a private engine and loads its own
        # copy. Four workers on one box is the difference between one set of
        # weights in memory and four.
        # `tcp://host:port` reaches an engine on another machine; anything else
        # is a socket file on this one. The scheme is required rather than
        # guessed: mistaking one for the other only shows up as a failure to
        # connect, long after the mistake.
        # The GPU backend: `host:port` of a model server that already holds
        # the weights. The engine still runs in front of it and still owns
        # authentication, admission, the error codes, licensing and the
        # ledger; only generation happens over there.
        # $ORAGON_GPU_SERVER is how a caller who cannot change the code (a
        # benchmark runner, an existing script) points the same program at a
        # model server.
        gpu_server = gpu_server or config.gpu_server
        self._gpu_server = gpu_server
        self._reproducible = bool(reproducible or config.reproducible)
        # The answer cache: off unless asked for, here as on the command line.
        # Checked in Python rather than left to the engine because a typo
        # ("exect") would otherwise be a dead process with a log, and because
        # the failure a caller most needs protecting from is believing the
        # cache is on when it is not.
        answer_cache = answer_cache if answer_cache is not None else config.answer_cache
        if answer_cache is not None and answer_cache not in ("off", "auto", "measure"):
            raise ValueError(
                f"answer_cache must be 'off', 'auto' or 'measure', not "
                f"{answer_cache!r}. 'auto' answers a question this engine has "
                "already answered without generating it again, and only when it "
                "is certain; 'off' (the default) always generates; 'measure' "
                "always generates too, and reports how many requests a cache "
                "would have answered, so the saving can be measured on your own "
                "traffic before anything is cached."
            )
        self._answer_cache = answer_cache
        self._answer_cache_entries = answer_cache_entries
        self._answer_cache_memory = answer_cache_memory
        self._answer_cache_ttl = answer_cache_ttl
        self._kv_pool = kv_pool
        self._endpoint = str(socket_path) if socket_path else None
        self._tcp = (
            self._endpoint[len("tcp://") :]
            if self._endpoint and self._endpoint.startswith("tcp://")
            else None
        )
        self._token = token or config.auth_token
        self._socket_path = (
            None
            if self._tcp
            else (Path(self._endpoint).expanduser() if self._endpoint else None)
        )
        # A remote engine is somebody else's process: this SDK cannot start it,
        # and pretending otherwise would fail confusingly on a machine that has
        # no model and no binary.
        if self._tcp:
            autostart = False
        if self._private():
            # Before a model or an engine is fetched for it.
            _consent.require(self._license_key)
        # Model selection belongs to whoever started the daemon, so resolving a
        # local GGUF path here would be meaningless, and misleading if it
        # disagreed with what the daemon actually loaded.
        # Same reasoning for the GPU backend, for a different reason: there
        # the weights are already resident in a model server, and `model` is
        # the name that server answers to rather than a file this machine is
        # expected to hold. Resolving it here would fail on a perfectly valid
        # name, and would be looking on the wrong computer if it succeeded.
        if gpu_server:
            # A catalogue alias names a quantized file on this machine; a
            # model server wants the repository that file was made from. Any
            # other name is the caller's and passes through untouched.
            from .download import gpu_server_repo

            self._model = (
                str(model)
                if model and _is_sealed_artifact(str(model))
                else gpu_server_repo(str(model) if model else None)
            )
        elif self._speech_only or self._defer_default_model:
            self._model = None
        else:
            self._model = None if self._socket_path else _resolve_model(model)
        # Kept unresolved for the shared path: the engine resolves names against
        # its own model directory, which on a server is not necessarily this
        # process's view of the filesystem.
        self._requested_model = model
        # Speculative decoding: a small same-family model drafts tokens the
        # main model verifies, so answers arrive faster without changing what
        # they say. Entirely opt-in: no draft model, no extra memory or work.
        # Resolved (including auto-download) only when this process spawns the
        # engine itself; a daemon resolves names against its own filesystem.
        self._draft_model = (
            _resolve_model(draft_model)
            if draft_model and self._socket_path is None and self._tcp is None
            else None
        )
        self._requested_draft = draft_model
        self._draft_tokens = draft_tokens
        # Confidence floor for proposing, on the draft taken *as a whole*:
        # drafting stops once the running product of the proposals'
        # probabilities falls below this. Drafting pays only when the main
        # model agrees often enough to cover the draft's own decodes, so this
        # is the knob that decides whether it pays at all: raise it and the
        # draft speaks only where it is sure. A floor on each token in
        # isolation would miss the case that matters: a run of individually
        # plausible tokens whose joint chance of surviving verification is
        # nil.
        self._draft_p_min = draft_p_min
        # Widest decode batch, in tokens across every lane, that may carry
        # drafted tokens. Drafting widens the batch, which is free only while
        # decode is memory-bound; past that the proposals are compute the main
        # model's own token waits behind. Left unset the engine derives it
        # from the machine it is on, which is the right answer for anyone who
        # has not measured their own.
        self._draft_max_batch = draft_max_batch
        # Draft even where the engine's measurement says it will not pay.
        # Two gates normally decide (a probe at startup and the per-step
        # arithmetic), and both decline unless they predict a win, which is
        # right for nearly everyone. This is for the operator who has measured
        # their own workload and disagrees, and for reproducing a drafted run
        # on a machine where drafting would otherwise switch itself off.
        #
        # Deliberately not folded into draft_max_batch. That one is a ceiling
        # on the verification batch; reading "forced" off it would override
        # the startup probe but not the per-step gate, so a run asked to draft
        # could still propose nothing.
        self._draft_force = draft_force
        # System prompts to prefill before the engine accepts anyone, so the
        # first request is as fast as the second. The prefix cache already
        # makes a repeated system prompt nearly free from request two onwards;
        # this moves request one's share of that into startup, where nobody is
        # waiting. Pass one text or several (each may be `@path` to read a
        # file); several spread across the lanes so a deployment with a few
        # personas or tool headers can pin each of them. Worth it exactly when
        # requests carry the same long preamble (agent system prompts,
        # retrieved context, a runbook) and worth nothing otherwise, which is
        # why it is opt-in. The engine also saves the computed state to disk,
        # so starts after the first restore it instead of recomputing it.
        self._warm_prompts = (
            [warm_prompt]
            if isinstance(warm_prompt, str)
            else list(warm_prompt or [])
        )
        # Disk budget for that saved state (and for paged-out sessions), in
        # GB. None keeps the engine default; 0 turns the disk tier off.
        self._state_cache_gb = state_cache_gb
        # The embedding model behind semantic and hybrid retrieval. Resolved
        # (and downloaded if missing) only when this process starts the
        # engine; a daemon resolves the name against its own filesystem.
        # Left unset, the engine loads any `embed-*` model already installed
        # and stays lexical if there is none, so this is how a caller
        # *insists*, not how the feature is switched on.
        self._embed_model = (
            _resolve_model(embed_model)
            if embed_model and self._socket_path is None and self._tcp is None
            else None
        )
        self._requested_embed = embed_model
        # An engine nobody asked for should not outlive its usefulness, so an
        # implicitly started one is given an idle timeout. One started
        # deliberately keeps the engine default of staying up.
        self._autostart = autostart
        self._idle_timeout = idle_timeout
        self._autostart_timeout = autostart_timeout
        self._n_ctx = n_ctx
        # How many requests may generate at once in this engine. Every tier
        # gets up to 16 lanes, sized from the model's memory (the engine
        # enforces anything past that against the licence), so the
        # concurrency the product is built on is what a first evaluation
        # sees, not a hidden setting. Each lane holds its own n_ctx of KV
        # cache, so memory scales with it: pass 1 to run lean.
        if slots is not None and slots < 1:
            raise ValueError(f"slots must be at least 1, got {slots}")
        self._slots = slots
        # Admission. A caller who knows their latency budget is the only
        # one who can set it: `max_queue_wait` is that budget in seconds,
        # past which a request is told `overloaded` instead of served
        # late. `max_queue` bounds how many may wait at all.
        self._max_queue = max_queue
        self._max_queue_wait = max_queue_wait
        # The same contract applied to memory rather than to time. Past
        # `gpu_memory_refuse` new work is answered `overloaded` while everything
        # already running finishes, which is why there is no out-of-memory kill
        # to restart from. A decline is a promise kept; being killed is not.
        # Unset means the engine's own defaults (warn 0.9, refuse 0.97), so the
        # guarantee holds whether or not a caller knows these exist.
        self._gpu_memory_warn = gpu_memory_warn
        self._gpu_memory_refuse = gpu_memory_refuse
        self._threads = threads if threads is not None else config.threads
        self._threads_batch = (
            threads_batch if threads_batch is not None else config.threads_batch
        )
        self._ubatch = ubatch
        self._numa = numa
        # Quantizing the KV cache changes numerical output, so it is never
        # enabled implicitly: the caller has to ask for it by name.
        self._kv_type = kv_type
        self._mlock = mlock
        self._verbose = verbose
        self._cpu = cpu
        # Start on the CPU from now on once an engine this client started on
        # the GPU crashed or hung there (`_gpu_fault`). A driver fault comes
        # back on every start on the same GPU; the CPU answers, slower. Never
        # for a decline: the engine turns work away before memory fills, so
        # there is no out-of-memory death for this to recover from.
        self._cpu_fallback = cpu_fallback
        self._fell_back_to_cpu = False
        # How the last engine failed, when it failed in a way the GPU can
        # cause: it crashed, it stopped answering, it never became ready.
        # Read and cleared at the next start.
        self._fault: typing.Optional[str] = None
        self._extra_args = list(extra_args or [])

        # Silence is not the same as death. After `heartbeat` seconds without an
        # event the engine is probed with a ping; only if no pong comes back
        # within `unresponsive_after` is it declared wedged. A 400-token
        # non-streaming generation is silent for its whole duration and must not
        # be mistaken for a hang.
        self._heartbeat = heartbeat
        self._unresponsive_after = unresponsive_after
        # A request with no ceiling waits forever on an answer that may never
        # come, and "my server hung" is a worse failure than "my request timed
        # out after 15 minutes". Workloads that legitimately run longer pass
        # timeout=None deliberately.
        self._timeout = timeout

        # A resident engine refuses work once its license expires, and revives
        # the moment a renewal lands in the license file. One forced check-in
        # per refusal, debounced across threads, is what turns that into "the
        # request just works" instead of an error surfacing mid-subscription.
        self._license_renewal_lock = threading.Lock()
        self._license_renewal_at = float("-inf")
        self._license_renewal_ok = False
        self._free_checkin_lock = threading.Lock()
        self._free_checkin_at = float("-inf")
        self._free_checkin_ok = False

        self._proc: typing.Optional[subprocess.Popen] = None
        # The engine program this client last started itself.
        self._started_binary: typing.Optional[Path] = None
        self._sock: typing.Optional["socket.socket"] = None
        self._reader: typing.Optional[typing.IO[bytes]] = None
        self._writer: typing.Optional[typing.IO[bytes]] = None
        # Guards connecting and spawning, so several threads arriving at once
        # produce one engine rather than each replacing the others' socket.
        self._start_lock = threading.RLock()
        # Guards the write side. Requests are not serialised (the engine
        # batches them), so this only keeps two writers from interleaving bytes
        # mid-line.
        self._write_lock = threading.Lock()
        # A trial answers one request at a time, each on its own ticket.
        self._trial = False
        self._trial_lock = threading.Lock()
        # Bounded so a chatty server can never grow this without limit; it only
        # exists to attach real diagnostics to an error.
        self._stderr: typing.Deque[str] = deque(maxlen=100)
        # Events are read by a background thread and routed to whoever is
        # waiting on that request id. One queue for everyone would mean a thread
        # could dequeue another thread's answer, so the protocol's ids are used
        # for what they are for.
        self._waiters: typing.Dict[str, "queue.Queue"] = {}
        self._waiters_lock = threading.Lock()
        # Events with no id (the `ready` greeting) and the death sentinel.
        self._unrouted: "queue.Queue[typing.Optional[typing.Dict[str, typing.Any]]]" = queue.Queue()
        # Pongs travel separately: a health check must not consume an event some
        # other thread is waiting on, and vice versa.
        self._pongs: "queue.Queue[str]" = queue.Queue()
        # Monotonic time of the last byte from the engine, of any kind. This is
        # the liveness signal a probe checks against.
        self._last_seen = 0.0
        self.starts = 0
        """How many times the server process has been spawned.

        Greater than 1 means an engine died and was replaced. Restarting is
        deliberate (a crashed engine should not take the application down with
        it), but a silently crash-looping one is a real problem, so the count is
        exposed rather than hidden.
        """
        # Crash-loop breaker. A dead engine is replaced on the next request,
        # but an engine that dies on every start would otherwise be respawned
        # (and pay a model-load attempt) on every request forever. Three
        # failures inside a minute trip the breaker; while tripped, requests
        # fail fast instead of burning a load each.
        self._start_failures = 0
        self._last_start_failure = float("-inf")
        self._breaker_until = float("-inf")
        self._atexit_registered = False
        # `stats` replies carry no request id, so concurrent callers take
        # turns rather than reading each other's answer.
        self._stats_lock = threading.Lock()
        self.info: typing.Dict[str, typing.Any] = {}
        # Why the previous connection ended, surfaced exactly once: logged at
        # WARNING when the replacement engine comes up, then cleared. Callers
        # saw the same text on the request that died; this line is for the ones
        # that swallowed it and are wondering why the next call was slow.
        self._last_death: typing.Optional[str] = None

        global _current
        _current = weakref.ref(self)

    # -- lifecycle ---------------------------------------------------------

    @property
    def socket_path(self) -> typing.Optional[Path]:
        """The shared engine this is attached to, or None for a private one."""
        return self._socket_path

    @property
    def n_ctx(self) -> int:
        """The context window this engine was started with, in tokens.

        Read by the client to size a generation against the window it has to
        fit back into: a reply is not free once it exists, because a second
        round carries it as history.
        """
        return self._n_ctx

    @property
    def fell_back_to_cpu(self) -> bool:
        """True once the engine failed on the GPU (it crashed or stopped
        answering) and this client started it on the CPU instead, as it does
        from then on. Off with `cpu_fallback=False`."""
        return self._fell_back_to_cpu

    def _note_exit(self) -> typing.Optional[int]:
        """The private engine's exit status, waiting a moment for it (its
        output closes just before it is reaped), noting a crash as a fault."""
        proc = self._proc
        if proc is None:
            return None
        try:
            code = proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            return None
        if _crashed(code):
            self._fault = f"it crashed, {_exit_text(code)}"
        return code

    def _gpu_fault(self, device: typing.Optional[str]) -> typing.Optional[str]:
        """Why the last engine failed on the GPU, when that moves this client
        to the CPU; clears the note either way.

        `device` is where it ran, from its greeting, or None for an engine
        that failed while starting: then it was on the GPU if it was loading
        a chat model without `--cpu` (a speech-only engine runs on the CPU).
        Only private engines are noted, and never the forwarding backend,
        whose model server is its own to answer for.
        """
        fault, self._fault = self._fault, None
        if (
            fault is None
            or not self._cpu_fallback
            or self._fell_back_to_cpu
            or self._cpu
            or "--cpu" in self._extra_args
            or self._gpu_server
        ):
            return None
        on_gpu = _runs_on_gpu(device) if device is not None else bool(self._model) and not self._speech_only
        return fault if on_gpu else None

    def _fall_back_to_cpu(self, why: typing.Optional[str]) -> bool:
        """Start on the CPU from now on, said once, if `why` says to."""
        if why is None:
            return False
        self._fell_back_to_cpu = True
        warn(log, "gpu_failed_cpu_used", "the engine failed on the GPU (%s); it runs on the CPU from now on", why)
        return True

    def _connected(self) -> bool:
        if self._socket_path is not None or self._tcp is not None:
            return self._sock is not None
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        """Connect to the engine, replacing a dead one, and block until ready.

        Two transports, one handshake. Under `socket=` this attaches to a daemon
        that already holds the model; otherwise it spawns a private child. The
        rest of this class cannot tell the difference.
        """
        # Double-checked: the common case is already connected and pays nothing,
        # and the race that matters is two threads both finding it dead.
        if self._connected():
            return
        with self._start_lock:
            if self._connected():
                return
            self._start_locked()

    def _start_locked(self) -> None:
        now = time.monotonic()
        if now < self._breaker_until:
            raise EngineDiedError(
                body=(
                    f"the local engine failed to start {self._start_failures} times in a row; "
                    f"holding off for another {self._breaker_until - now:.0f}s rather than "
                    "paying a model load per request. Run `python -m oragon doctor` to see "
                    "what is wrong, then try again."
                ),
                code="engine_died",
            )
        try:
            try:
                self._start_updated()
            except LocalEngineError:
                # Failed on the GPU while starting (it crashed or never became
                # ready): started again at once on the CPU, since nothing was
                # running yet that a retry could repeat.
                if not self._fall_back_to_cpu(self._gpu_fault(None)):
                    raise
                self._start_inner()
        except LocalEngineError:
            if now - self._last_start_failure > 60.0:
                self._start_failures = 0
            self._last_start_failure = now
            self._start_failures += 1
            if self._start_failures >= 3:
                self._breaker_until = time.monotonic() + 30.0
            raise
        self._start_failures = 0
        self._breaker_until = float("-inf")

    def _start_updated(self) -> None:
        """Start, and when an updated engine does not come up, or answers a
        question with a known answer wrongly, start the one before it."""
        failed: typing.List[Path] = []
        doubted: typing.Optional[Path] = None
        while True:
            self._started_binary = None
            try:
                self._start_inner()
            except LocalEngineError as failure:
                # A refusal (no memory, a licence, a missing model) has a type
                # of its own and is no fault of the update; nor is a shared
                # engine still loading when its client stopped waiting.
                private = self._socket_path is None and self._tcp is None
                blamed = type(failure) is EngineDiedError or (type(failure) is EngineTimeoutError and private)
                used = self._started_binary
                if used is None or not blamed or not engine_updates.set_aside(used):
                    for engine in failed:
                        engine_updates.forgive(engine)
                    raise
                failed.append(used)
            else:
                used = self._started_binary
                if doubted is not None:
                    if self._answers_right() is not True:
                        # So does the engine before it: the model gets the
                        # question wrong, not the update.
                        engine_updates.forgive(doubted)
                        engine_updates.proven(doubted)
                    return
                if not engine_updates.unproven(used):
                    return
                right = self._answers_right()
                if right is not False:
                    if right:
                        engine_updates.proven(typing.cast(Path, used))
                    return
                if not engine_updates.set_aside(typing.cast(Path, used), "answered a test question wrongly"):
                    warn(log, "engine_update_failed", "engine %s (ORAGON_ENGINE_VERSION) answered a test question "
                         "wrongly", self.info.get("version"))
                    engine_updates.proven(typing.cast(Path, used))
                    return
                doubted = used
                failed.append(typing.cast(Path, used))
            # Forgotten, or the engine before it would be started on the
            # CPU, as if the GPU had failed.
            self.close()
            self._fault = None

    def _answers_right(self) -> typing.Optional[bool]:
        """Whether the engine that just started answers a question whose
        answer is known. None when that says nothing: no chat model, a trial
        copy, or an engine that turns chat away (a licence, a check-in)."""
        if not self.info.get("model") or self._trial or not self._private():
            return None
        asked = {**engine_updates.QUESTION, "id": f"check-{uuid.uuid4().hex[:12]}"}
        try:
            # Not through `generate`: it may start the engine again, and this
            # is part of a start.
            with self._waiting_on(asked["id"]) as inbox:
                self._send(asked)
                while True:
                    event = self._next_event(inbox, time.monotonic() + _QUESTION_TIMEOUT)
                    if event.get("type") == "done":
                        return engine_updates.answered(event.get("text"))
                    if event.get("type") == "error":
                        log.debug("the test question was turned away: %s", event.get("code"))
                        return None
        except (EngineDiedError, EngineTimeoutError) as problem:
            log.debug("the test question was not answered: %s", problem)
            return False

    def _start_inner(self) -> None:
        if self._last_death is not None:
            # The one place a swallowed crash is guaranteed to surface: the
            # moment its replacement is being started.
            warn(log, "engine_restarting", "restarting local engine after: %s", self._last_death)
            self._last_death = None

        if self._proc is not None:
            # Replacing a private engine that stopped: if it failed on the
            # GPU, this one starts on the CPU.
            self._note_exit()
            self._fall_back_to_cpu(self._gpu_fault(self.info.get("device")))

        # Once per process, in the log, before the model starts loading.
        _banner.show()
        if self._socket_path is not None or self._tcp is not None:
            self._connect()
        else:
            self._spawn()
            if self._trial:
                # Before the model loads: the engine's session request,
                # carried to the server and its answer carried back.
                _trial.open_session(self._reader, self._writer, key=self._license_key)

        # Authenticate before anything else is sent. The engine answers nothing
        # but liveness until it has seen a valid token, so a request sent first
        # would simply be refused.
        if self._token and self._tcp is not None:
            self._send({"type": "auth", "token": self._token})

        # Fresh queues per connection: events from a previous, dead engine must
        # never be read as answers from this one.
        with self._waiters_lock:
            self._waiters = {}
        self._unrouted = queue.Queue()
        self._pongs = queue.Queue()
        self._last_seen = time.monotonic()
        self.starts += 1

        threading.Thread(target=self._drain_stdout, args=(self._reader, self._unrouted), daemon=True).start()
        # Once per instance, not once per start: handlers registered on every
        # restart would accumulate for the life of the process.
        if not self._atexit_registered:
            self._atexit_registered = True
            atexit.register(self.close)

        # Model load is unbounded in principle (a cold multi-GB GGUF on a slow
        # disk), so startup gets its own generous ceiling rather than the
        # per-request one. A daemon answers immediately; it loaded long ago.
        # A private engine reads nothing, pings included, until it greets, so
        # it is waited on without probing: probed, a load longer than one
        # heartbeat would be taken for a hang.
        private = self._socket_path is None and self._tcp is None
        try:
            event = self._next_event(
                self._unrouted, deadline=time.monotonic() + _STARTUP_TIMEOUT, probe=not private
            )
        except EngineTimeoutError:
            if not private:
                raise
            self._fault = f"it did not start within {_STARTUP_TIMEOUT:.0f} s"
            self.close()
            raise EngineTimeoutError(
                body=(
                    f"the local engine did not become ready within {_STARTUP_TIMEOUT:.0f} s "
                    f"and was stopped: {self._stderr_text()}"
                ),
                code="timeout",
            ) from None
        if event.get("type") != "ready":
            self.close()
            refusal = _startup_refusal(event)
            if refusal is not None:
                raise refusal
            raise EngineDiedError(
                body=f"local engine failed to start: {self._stderr_text()}",
                code="engine_died",
            )
        _check_protocol(event)
        self.info = event
        # A licence is there but the engine refuses it (its own verdict,
        # asked before it started). The model still runs; the usage and
        # telemetry a licensed deployment expects on its dashboard will not
        # appear. Said once, at WARNING, because silence here looks like a
        # dashboard bug.
        refused = getattr(self, "_licence_refused", None)
        if refused:
            warn(log, "licence_not_accepted",
                "the engine did not accept this machine's licence, so usage is not "
                "being metered or reported. The model runs normally. Why: %s", refused
            )
        _warn_unused_gpu(event)
        _say_where_it_runs(event)
        log.info(
            "engine ready: model=%s engine_version=%s start #%d",
            event.get("model") or "none (speech only)",
            event.get("version", "?"),
            self.starts,
        )

    def _connect(self) -> None:
        """Attach to an engine already serving on a Unix socket.

        If none is, one is started: once, however many processes ask at the
        same moment.
        """
        try:
            self._attach()
            return
        except OSError as exc:
            first_failure = exc

        if not self._autostart:
            raise EngineDiedError(
                body=self._how_to_start(str(self._socket_path), first_failure),
                code="engine_died",
            ) from None

        self._start_shared_engine()
        try:
            self._attach()
        except OSError as exc:
            raise EngineDiedError(
                body=(
                    f"started an engine for {self._socket_path} but could not reach it: {exc}\n"
                    f"{self._autostart_log_hint()}"
                ),
                code="engine_died",
            ) from None

    def _attach(self) -> None:
        """One connection attempt. Raises OSError if nothing is listening."""
        if self._tcp is not None:
            host, _, port = self._tcp.rpartition(":")
            sock = socket.create_connection(
                (host.strip("[]"), int(port)), timeout=self._unresponsive_after
            )
            # The timeout was for connecting; reads block on the reader thread
            # and are bounded by the heartbeat instead.
            sock.settimeout(None)
            # Otherwise small writes are held back waiting for company, which on
            # a request/response protocol is latency for nothing.
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        else:
            # Before a single byte is sent: a socket at the default path that
            # this user does not own is somebody else's listener, not ours.
            _refuse_untrusted_socket(self._socket_path)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(str(self._socket_path))
            except OSError:
                sock.close()
                raise

        self._sock = sock
        # makefile gives the same readline/write interface the pipe path uses,
        # which is what lets one set of transport code serve both.
        self._reader = sock.makefile("rb")
        self._writer = sock.makefile("wb")

    def _autostart_log_hint(self) -> str:
        """Why the engine failed, quoted from its log, not merely where to look.

        The embedded engine attaches its last output to the exception, and a
        shared one has no reason to be less helpful: the operator is holding a
        failure either way. The path stays in the message because the file is
        still there and an operator may want all of it; the SDK never
        *requires* them to open it.
        """
        path = self._autostart_log()
        tail = log_tail(path)
        if not tail:
            return f"Its output is in {path}"
        return f"Its last output was:\n{tail}\nThe full log is in {path}"

    def _autostart_log(self) -> Path:
        """Where an implicitly started engine writes its diagnostics.

        A detached process has no terminal to complain to, so without this a
        failed model load would be a silent one.
        """
        return self._socket_path.with_suffix(".log")

    def _start_shared_engine(self) -> None:
        """Start the shared engine, once, across every process that wants it.

        Several workers booting together all find no engine and all try to start
        one. They are serialised by an exclusive lock on a file beside the
        socket: the winner spawns, the losers wait for the socket to appear.
        Without it, N workers race to bind and N-1 fail: the exact stampede a
        shared engine exists to avoid.
        """
        lock_path = self._socket_path.with_suffix(".lock")
        if lock_path.parent == _default_socket_dir():
            _ensure_private_socket_dir(lock_path.parent)
        else:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self._autostart_timeout

        with open(lock_path, "w") as lock:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                # Whoever held the lock before us may already have started it.
                try:
                    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    probe.connect(str(self._socket_path))
                    probe.close()
                    return
                except OSError:
                    pass

                # A shipped model that is nowhere on disk is fetched before
                # the daemon spawns against it, inside the lock on purpose,
                # so N workers racing here produce one download. Only shipped
                # names, only when genuinely absent, and only as a favour:
                # anything else is left for the daemon to resolve against its
                # own filesystem view, and its startup failure still points
                # at its log.
                if self._requested_model and _find_model(str(self._requested_model)) is None:
                    from .download import maybe_download

                    maybe_download(str(self._requested_model))
                if self._requested_draft and _find_model(str(self._requested_draft)) is None:
                    from .download import maybe_download

                    maybe_download(str(self._requested_draft))

                # Same guard the private engine gets: a daemon that loads a
                # too-big model swap-freezes the machine for every client.
                # A daemon started with --listen sizes its lanes from memory
                # unless told otherwise; the preflight prices the model.
                if self._requested_model:
                    _preflight_memory(
                        _find_model(str(self._requested_model)),
                        self._n_ctx,
                        _find_model(str(self._requested_draft))
                        if self._requested_draft
                        else None,
                        slots=self._slots if self._slots is not None else 4,
                    )

                command = self._shared_engine_command()
                if self._requested_model and not self._gpu_server and engine_updates.unproven(Path(command[0])):
                    # Before every process depends on it.
                    found = _find_model(str(self._requested_model))
                    prove_update(Path(command[0]), str(found) if found else None, n_ctx=self._n_ctx)
                    command = self._shared_engine_command()
                if not engine_shares_its_model(command[0]):
                    raise PaidPlanRequiredError(body=worded("paid_plan_required", (
                        'the shared engine (engine="shared": one engine and one copy of the model for every '
                        "process on this machine) is part of the paid plans, and this is the free engine. "
                        'Use engine="embedded" (up to 16 requests at once, free), or activate a paid plan.'
                    )))
                log.debug("starting shared engine: %s", " ".join(command))
                from .cuda import env_for

                env = env_for(command)
                logfile = open(self._autostart_log(), "ab")
                try:
                    proc = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=logfile,
                        stderr=logfile,
                        env=env,
                        # Detached: this engine outlives the process that
                        # happened to start it, which is the whole point of
                        # sharing. Without a new session it would take a
                        # terminal SIGINT with it.
                        start_new_session=True,
                    )
                finally:
                    logfile.close()

                while time.monotonic() < deadline:
                    if self._socket_path.exists():
                        return
                    if proc.poll() is not None:
                        refusal = _refusal_in_log(self._autostart_log())
                        if refusal is not None:
                            raise refusal
                        raise EngineDiedError(
                            body=(
                                f"the engine exited while starting (code {proc.returncode}).\n"
                                f"{self._autostart_log_hint()}"
                            ),
                            code="engine_died",
                        )
                    time.sleep(0.05)

                raise EngineTimeoutError(
                    body=(
                        f"engine did not start within {self._autostart_timeout}s.\n"
                        f"{self._autostart_log_hint()}"
                    ),
                    code="timeout",
                )
            finally:
                if fcntl is not None:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def _renamed_model_args(self) -> typing.List[str]:
        """The speech, voice and end-of-turn models this machine keeps under
        an older name, named to the engine: it finds each by its current
        name, so a copy installed before a rename would otherwise go unused
        (a voice call refused for want of a speech model that is right there).
        Nothing is passed for a model under its own name, or not installed."""
        from ..types.local_models import SpeechModel
        from ..voice._call import TURN_FALLBACK
        from .audio import TTS_FALLBACK
        from .download import installed_under_older_name

        args: typing.List[str] = []
        for flag, model in (("--speech-model", str(SpeechModel.ENGLISH_V2)),
                            ("--tts-model", TTS_FALLBACK), ("--turn-model", TURN_FALLBACK)):
            found = installed_under_older_name(model)
            if found is not None:
                args += [flag, str(found)]
        return args

    def _refusal_args(self) -> typing.List[str]:
        """How this engine refuses rather than breaks, when the caller says so.

        Two resources, one contract. Admission bounds *time* (how many may
        wait and for how long), and the memory guard bounds *space*: past the
        refusal fraction new work is answered `overloaded` while everything
        running finishes, which is the reason there is no out-of-memory kill to
        recover from.

        Silence means the engine's own defaults, which is the right behaviour
        for settings the engine measures and the SDK does not. A caller who
        passes nothing still gets the guarantee.
        """
        args: typing.List[str] = []
        if self._max_queue is not None:
            args += ["--max-queue", str(self._max_queue)]
        if self._max_queue_wait is not None:
            args += ["--max-queue-wait", str(self._max_queue_wait)]
        if self._gpu_memory_warn is not None:
            args += ["--gpu-memory-warn", str(self._gpu_memory_warn)]
        if self._gpu_memory_refuse is not None:
            args += ["--gpu-memory-refuse", str(self._gpu_memory_refuse)]
        return args

    def _draft_tokens_args(self) -> typing.List[str]:
        """The drafting cap, when the caller set one.

        It caps every kind of drafting, not only a draft model's: the engine
        also drafts from each request's own text by default and decides per
        step whether that pays. So it goes to the engine whether or not a draft
        model is named, and `draft_tokens=0` switches drafting off on its own,
        touching nothing else. Unset leaves the engine to decide.
        """
        if self._draft_tokens is None:
            return []
        return ["--draft-tokens", str(self._draft_tokens)]

    def _answer_cache_args(self) -> typing.List[str]:
        """The answer-cache flags, or nothing at all.

        Nothing is the common case and the safe one: an engine started
        without these behaves exactly as it did before the cache existed.
        Sizing is only passed when the caller named it, so the engine's own
        defaults stay the single place they are written down.
        """
        if not self._answer_cache or self._answer_cache == "off":
            return []
        args = ["--cache", self._answer_cache]
        if self._answer_cache_entries is not None:
            args += ["--cache-entries", str(int(self._answer_cache_entries))]
        if self._answer_cache_memory is not None:
            args += ["--cache-memory", str(int(self._answer_cache_memory))]
        if self._answer_cache_ttl is not None:
            args += ["--cache-ttl", str(int(self._answer_cache_ttl))]
        return args

    def _shared_engine_command(self) -> typing.List[str]:
        """The command line for an implicitly started engine.

        It gets an idle timeout because nobody asked for it explicitly: a
        process started as a side effect should not outlive its usefulness.
        An engine started deliberately keeps the default of never exiting.
        """
        self._started_binary = _engine_to_start()
        command = [
            str(self._started_binary),
            "--listen",
            str(self._socket_path),
            "--ctx",
            str(self._n_ctx),
            "--idle-timeout",
            str(int(self._idle_timeout)),
        ]
        # Only when asked: a daemon already sizes its lanes under
        # --listen, and the operator who starts one deliberately may have
        # sized it; the SDK should not override a default it agrees with.
        if self._slots is not None:
            command += ["--slots", str(self._slots)]
        command += self._refusal_args()
        command += self._answer_cache_args()
        if self._requested_model:
            command += ["--model", str(self._requested_model)]
        command += self._draft_tokens_args()
        if self._requested_draft:
            command += ["--draft-model", str(self._requested_draft)]
            if self._draft_p_min is not None:
                command += ["--draft-p-min", str(self._draft_p_min)]
            if self._draft_max_batch is not None:
                command += ["--draft-max-batch", str(self._draft_max_batch)]
            if self._draft_force:
                command += ["--draft-force"]
        for prompt in self._warm_prompts:
            command += ["--warm-prompt", prompt]
        if self._state_cache_gb is not None:
            command += ["--state-cache-gb", str(self._state_cache_gb)]
        if self._requested_embed:
            command += ["--embed-model", str(self._requested_embed)]
        command += self._renamed_model_args()
        if self._threads:
            command += ["--threads", str(self._threads)]
        if self._threads_batch:
            command += ["--threads-batch", str(self._threads_batch)]
        if self._numa:
            command += ["--numa", self._numa]
        if self._cpu:
            command.append("--cpu")
        return command

    def _how_to_start(self, path: str, exc: OSError) -> str:
        """The command that fixes this, with the real binary in it.

        Naming a bare `serve` would be a broken instruction: the binary lives in
        the build directory and is not on anyone's PATH. `--listen` is shown
        without a path when the default is in use, because that is how it should
        be started: both sides derive it.
        """
        try:
            command = str(_resolve_binary())
        except FileNotFoundError:
            return (
                f"no engine listening on {path}: {exc}\n"
                f"There is no compiled engine to start, either.\n{_BUILD_HINT}"
            )

        listen = "--listen" if self._socket_path == default_socket_path() else f"--listen {path}"
        # Every directory, not the first: `_find_model` resolves across all of
        # them, so listing one would offer a shorter menu than the engine will
        # actually accept, and which one comes first depends on whether the
        # download cache exists yet. Sealed models are listed too,
        # for the same reason: `--model` takes them.
        available = sorted(
            {
                _public_name(path)
                for directory in _model_dirs()
                for pattern in ("*.gguf", "*.agm")
                for path in directory.glob(pattern)
            }
        )
        example = available[0] if available else "<name>"
        return (
            f"no engine listening on {path}: {exc}\n\n"
            f"Start the shared engine with:\n"
            f"  {command} {listen} --model {example}\n\n"
            + (f"Models available here: {', '.join(available)}\n\n" if available else "")
            + 'Or use engine="embedded" to run a private engine inside this process.'
        )

    def _refuse_unsupported_on_gpu_server(self) -> None:
        """Refuse settings the GPU backend cannot honour, by name.

        Silently ignoring them is the worse failure: a caller who passed
        `threads=16` and saw it do nothing would reasonably conclude the
        setting works and the machine is slow. Each of these describes
        decoding inside this process, and on this backend there is none.
        """
        unsupported = {
            "threads": self._threads,
            "threads_batch": self._threads_batch,
            "numa": self._numa,
            "draft_model": self._draft_model,
            "state_cache_gb": self._state_cache_gb,
        }
        named = sorted(name for name, value in unsupported.items() if value)
        if self._cpu:
            named.append("cpu")
        if not named:
            return
        raise LocalEngineError(
            "these settings describe generating on this machine, which the GPU "
            "backend does not do: " + ", ".join(sorted(named)) + ".\n"
            "Remove them, or drop gpu_server= to run the model here instead."
        )

    def _private(self) -> bool:
        """Whether this client runs an engine of its own, rather than
        connecting to one somebody else started."""
        return self._socket_path is None and self._tcp is None

    def _spawn(self) -> None:
        """Start a private engine as a child process."""
        # Again at every start: the answer can change while a program runs.
        _consent.require(self._license_key)
        # Unset means the engine sizes the lane count itself, and that only
        # works if we say nothing: a fixed default here would hold a paid plan
        # on a large machine to the free count. With no licence the engine still
        # lands on the free entitlement of up to 16 lanes; a paid plan gets what
        # it pays for without the caller having to know a flag exists.
        auto_slots = self._slots is None
        if self._defer_default_model and self._model is None:
            # First chat use of a client that named no model: the default
            # model, fetched now if it is not here, and never for audio.
            self._model = _resolve_model(DEFAULT_MODEL)
        if self._gpu_server:
            # Nothing is loaded into this machine's memory, so a preflight
            # against this machine's memory would be measuring the wrong
            # computer and refusing for the wrong reason.
            self._refuse_unsupported_on_gpu_server()
        else:
            # One lane for the check when the engine is sizing itself: the
            # weights still have to fit, but the lane count no longer can
            # be wrong, because the engine clamps it to what the memory
            # holds instead of allocating past it.
            _preflight_memory(
                self._model,
                self._n_ctx,
                self._draft_model,
                slots=1 if auto_slots else self._slots,
            )
        self._started_binary = _engine_to_start()
        cmd = [
            str(self._started_binary),
            "--ctx",
            str(self._n_ctx),
        ]
        if not auto_slots:
            cmd += ["--slots", str(self._slots)]
        cmd += self._refusal_args()

        # Sealed models are gated *here*, before the process exists: a license
        # problem raised in Python can say how to fix it, where the same
        # problem at engine startup is just a dead process with a log.
        # No `--license` here, deliberately. The engine finds this machine's
        # licence on its own and applies it itself (sealed weights, the lane
        # entitlement, metering). All that is left to do here is renew, which
        # is a fetch.
        # The one exception is a key given in code: the engine is named the
        # key's own licence file (below), which it verifies as it would any.
        from .._licensing import engine_env, ensure_licensed, licence_refusal, license_path

        key = self._license_key
        # A free account's trial of a sealed model: no licence;
        # the engine asks Oragon's server for the session before it loads and
        # for a ticket before every request, which this SDK only carries.
        self._trial = _trial.is_trial_copy(str(self._model)) if self._model else False
        if self._trial:
            cmd.append("--trial")
            self._licence_refused = None
        elif self._model and _is_sealed_artifact(str(self._model)):
            # Raises with instructions a person can act on. Redundant with the
            # engine's own refusal, and kept for the message, not the gate.
            ensure_licensed(str(self._model), key=key)
            self._licence_refused = licence_refusal(license_path(key))
        else:
            # A plain model needs no licence to run, but on an *activated*
            # machine the engine still meters it (the usage ledger) and
            # reports (telemetry beside it), both uploaded at check-in. Here
            # that only means keeping the licence fresh, and saying so when
            # the engine will not accept it.
            self._licence_refused = _refresh_licence(
                key, waits_in_full=self._slots is not None and self._slots > _FREE_LANES)
        # And once more: a new key's licence, fetched just now, may be a paid
        # plan's, which its key alone does not agree for.
        _consent.require(key)
        if key is not None:
            # Named even before the file exists (offline at the first start):
            # the engine then runs as the free tier and reads the licence
            # once it is fetched. Never the key itself: the engine needs none.
            cmd += ["--license", str(license_path(key))]
        if self._reproducible:
            cmd += ["--reproducible"]
        cmd += self._answer_cache_args()
        if self._kv_pool is not None and not self._gpu_server:
            cmd += ["--kv-pool", str(self._kv_pool)]
        if self._gpu_server:
            cmd += ["--gpu-server", self._gpu_server]
            if self._gpu_server == "auto":
                # Which interpreter starts the model server decides which
                # environment it loads from. This process's own is the right
                # default (it is the one the caller installed into), and the
                # variable is the override for a separate environment holding
                # the GPU packages.
                import sys

                cmd += [
                    "--gpu-server-python",
                    os.environ.get("ORAGON_GPU_SERVER_PYTHON") or sys.executable,
                ]
        if self._model:
            cmd += ["--model", self._model]
        cmd += self._draft_tokens_args()
        if self._draft_model:
            cmd += ["--draft-model", self._draft_model]
            if self._draft_p_min is not None:
                cmd += ["--draft-p-min", str(self._draft_p_min)]
            if self._draft_max_batch is not None:
                cmd += ["--draft-max-batch", str(self._draft_max_batch)]
            if self._draft_force:
                cmd += ["--draft-force"]
        for prompt in self._warm_prompts:
            cmd += ["--warm-prompt", prompt]
        if self._state_cache_gb is not None:
            cmd += ["--state-cache-gb", str(self._state_cache_gb)]
        if self._embed_model:
            cmd += ["--embed-model", self._embed_model]
        cmd += self._renamed_model_args()
        if self._threads:
            cmd += ["--threads", str(self._threads)]
        if self._threads_batch:
            cmd += ["--threads-batch", str(self._threads_batch)]
        if self._ubatch:
            cmd += ["--ubatch", str(self._ubatch)]
        if self._numa:
            cmd += ["--numa", self._numa]
        # Standard engine only, like --kv-pool above: the GPU backend's cache
        # is the model server's own, sized and typed by its profile (the
        # same split the CLI makes). Forwarding it
        # would make Oragon(kv_type=..., gpu_server=...) mean something the
        # flag never promises.
        if self._kv_type and not self._gpu_server:
            cmd += ["--kv-type", self._kv_type]
        if self._mlock:
            cmd.append("--mlock")
        if self._verbose:
            cmd.append("--verbose")
        if self._cpu or self._fell_back_to_cpu:
            cmd.append("--cpu")
        if self._speech_only:
            cmd.append("--no-chat-model")
        elif not self._speech:
            cmd.append("--no-speech")
        cmd += self._extra_args

        log.debug("spawning private engine: %s", " ".join(cmd))
        from .cuda import env_for

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # NVIDIA support's library paths where a card needs them
            # (cuda.env_for); with a key given in code, without the
            # application's licence variables; otherwise inherited, as always.
            env=engine_env(key, env_for(cmd)),
            # Otherwise a console window flashes on every start when the parent
            # is a GUI app or pythonw.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            # Its own process group, so close() can end everything the engine
            # started, including a GPU model server's own processes, which
            # can outlive it and keep the card's memory (ignored on Windows).
            start_new_session=True,
        )
        self._reader = self._proc.stdout
        self._writer = self._proc.stdin
        # The free tier's check-in: in the background, except once for a key
        # this machine has not connected yet, so chat works from the first
        # request (`_checkin.on_engine_start`).
        from .._checkin import on_engine_start

        on_engine_start(Path(cmd[0]), chat="--no-chat-model" not in cmd, key=key)

        # Drain stderr on a background thread. If nobody reads it, the OS pipe
        # fills at ~64KB and the server blocks forever mid-generation.
        threading.Thread(target=self._drain_stderr, args=(self._proc,), daemon=True).start()

    def close(self) -> None:
        """Disconnect. Only a private engine is shut down; a daemon is left up.

        Closing a shared daemon because one of its clients went away would be a
        denial of service against the others.
        """
        sock, self._sock = self._sock, None
        if self._trial and self._proc is not None and self._proc.poll() is None and self._writer is not None:
            # Settle the last ticket and end the session before the engine goes.
            _trial.end(self.control, f"end-{uuid.uuid4().hex[:12]}")
        proc, self._proc = self._proc, None
        self._reader = None
        self._writer = None

        if sock is not None:
            # shutdown() rather than close(): the makefile wrappers hold their
            # own references to the descriptor, so closing the socket object
            # alone would leave the connection open and the engine would go on
            # counting this client as attached, and an engine with a client
            # attached never considers itself idle.
            #
            # Closing those wrappers directly is not the answer either: the
            # drain thread is blocked inside readline() holding the buffer lock,
            # and close() waits for it. shutdown() sidesteps both: it acts on
            # the connection immediately, the peer sees EOF, and the drain
            # thread's readline returns cleanly.
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # already gone
            try:
                sock.close()
            except Exception:
                pass
            return

        if proc is None:
            return
        if proc.poll() is None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                # Politely first: SIGTERM reaches the engine's signal handler, which
                # drains in-flight work and unlinks its socket. Only a process that
                # ignores that gets killed outright.
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()
                    proc.wait()
        _end_process_group(proc.pid)

    def __enter__(self) -> "LocalEngine":
        self.start()
        return self

    def __exit__(self, *exc: typing.Any) -> None:
        self.close()

    # -- transport ---------------------------------------------------------

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        if proc.stderr is None:
            return
        for raw in iter(proc.stderr.readline, b""):
            self._stderr.append(raw.decode("utf-8", "replace").rstrip())

    def _drain_stdout(
        self,
        reader: typing.Optional[typing.IO[bytes]],
        unrouted: "queue.Queue",
    ) -> None:
        """Route events to whoever is waiting on them, until output closes.

        Reading here rather than at the call site is what lets every wait in
        this class carry a timeout: `readline` cannot be interrupted, but
        `Queue.get(timeout=...)` can. Routing here is what lets many requests
        share one connection: each thread reads only its own answers.
        """
        if reader is not None:
            for raw in iter(reader.readline, b""):
                if not raw.strip():
                    continue
                self._last_seen = time.monotonic()
                try:
                    event = json.loads(raw)
                except ValueError:
                    # Something wrote non-JSON to stdout. Report it rather than
                    # silently desynchronising the stream.
                    unrouted.put(
                        {
                            "type": "error",
                            "id": "",
                            "code": "malformed_event",
                            "message": f"non-JSON on engine stdout: {raw[:200]!r}",
                        }
                    )
                    continue

                if event.get("type") == "trial_end":
                    # The trial wound down (idle): post what settles its last
                    # ticket. The engine exits next; the next request starts it again.
                    _trial.settle_in_background(event.get("request"))
                    continue
                if event.get("type") == "pong":
                    self._pongs.put(str(event.get("id", "")))
                    continue

                waiter = None
                request_id = event.get("id")
                if request_id:
                    with self._waiters_lock:
                        waiter = self._waiters.get(request_id)
                # No waiter means the request was abandoned, or this is the
                # greeting. Either way it goes to the unrouted queue rather
                # than to a thread that did not ask for it.
                (waiter or unrouted).put(event)

        # None is the sentinel for "this engine will never speak again". Every
        # waiter needs it, or a thread mid-request would wait out its timeout
        # for an answer that can never come.
        unrouted.put(None)
        with self._waiters_lock:
            waiters = list(self._waiters.values())
        for waiter in waiters:
            waiter.put(None)

    def _stderr_text(self) -> str:
        return "\n".join(self._stderr) or "(no stderr output)"

    @contextlib.contextmanager
    def _waiting_on(self, request_id: typing.Optional[str]):
        """Claim this request's events for the duration of the call."""
        if request_id is None:
            yield self._unrouted
            return
        inbox: "queue.Queue" = queue.Queue()
        with self._waiters_lock:
            self._waiters[request_id] = inbox
        try:
            yield inbox
        finally:
            with self._waiters_lock:
                self._waiters.pop(request_id, None)

    def _died(self) -> EngineDiedError:
        if self._tcp is not None:
            error = EngineDiedError(
                body=(
                    f"lost the connection to the engine at tcp://{self._tcp}; "
                    "check that engine's own logs"
                ),
                code="engine_died",
            )
        elif self._socket_path is not None:
            # A daemon's stderr belongs to whoever started it, so there is no
            # local output to attach; say where to look instead.
            error = EngineDiedError(
                body=(
                    f"lost the connection to the engine on {self._socket_path}; "
                    "check the daemon's own logs"
                ),
                code="engine_died",
            )
        else:
            code = self._note_exit()
            error = EngineDiedError(
                body=f"local engine exited (code {code}): {self._stderr_text()}",
                code="engine_died",
            )
        log.error("%s", error.body)
        # Remembered so the *next* start can say why it is a restart, for the
        # callers that swallowed this exception.
        self._last_death = str(error.body)
        return error

    def _next_event(
        self,
        inbox: "queue.Queue",
        deadline: typing.Optional[float] = None,
        probe: bool = True,
    ) -> typing.Dict[str, typing.Any]:
        """The next event belonging to `request_id`, or raise trying.

        Silence is ambiguous (a non-streaming generation emits nothing until it
        finishes), so a quiet engine is probed with a ping rather than assumed
        dead. Only a probe that goes unanswered is a timeout. A private engine
        that misses one is frozen, and is stopped, so the next call starts a
        new one. `probe=False` waits for the deadline or the engine's exit.

        Events for other requests never arrive here at all: the reader thread
        routed them to their own waiters.
        """
        probed_at: typing.Optional[float] = None
        while True:
            wait = self._heartbeat if probed_at is None else self._unresponsive_after
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EngineTimeoutError(
                        body=f"local engine exceeded its {self._timeout}s timeout",
                        code="timeout",
                    )
                wait = min(wait, remaining)

            try:
                event = inbox.get(timeout=wait)
            except queue.Empty:
                if not self._connected():
                    raise self._died() from None
                if not probe:
                    continue
                if probed_at is None:
                    # Alive as a process, silent as a peer. Ask it directly.
                    probed_at = time.monotonic()
                    self._send({"type": "ping", "id": f"probe-{uuid.uuid4().hex[:8]}"})
                elif self._last_seen > probed_at:
                    # It answered: busy, not wedged. Resume normal waiting.
                    probed_at = None
                else:
                    self._stop_frozen()
                    raise EngineTimeoutError(
                        body=(
                            f"local engine did not answer a ping within "
                            f"{self._unresponsive_after}s: {self._stderr_text()}"
                        ),
                        code="timeout",
                    ) from None
                continue

            if event is None:
                raise self._died()

            probed_at = None
            return event

    def _stop_frozen(self) -> None:
        """Stop a private engine that no longer answers a ping, so the next
        call starts a new one. Pings are answered by the
        engine's reader, never by the work it is doing, so a missed one means
        it is frozen and its requests are lost anyway. A daemon is left alone: it
        is not this client's to stop."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        self._fault = "it stopped answering"
        log.error("the local engine stopped answering; stopping it, and the next call starts a new one")
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        _end_process_group(proc.pid)

    def _send(self, payload: typing.Dict[str, typing.Any]) -> None:
        writer = self._writer
        if writer is None:
            raise ApiError(body="local engine is not connected")
        # NaN and infinity are not JSON. Written as Python writes them, the
        # engine could not read the line at all, not even its id, so the
        # refusal it sent back could never find this caller.
        try:
            line = json.dumps(payload, allow_nan=False).encode("utf-8") + b"\n"
        except ValueError:
            raise MalformedRequestError(
                body="a setting is NaN or infinite, which cannot be sent; use a finite number",
                code=MalformedRequestError.code,
            ) from None
        # One writer, many callers: a probe from a health-check thread must not
        # interleave its bytes with a request from another.
        try:
            with self._write_lock:
                writer.write(line)
                writer.flush()
        except OSError as exc:
            # The engine went away between connecting and writing: it shut down,
            # or the network dropped. Callers catch LocalEngineError; letting a
            # raw BrokenPipeError through would slip past every handler they have.
            raise EngineDiedError(
                body=f"lost the connection to the engine while sending: {exc}",
                code="engine_died",
            ) from None

    # -- control -----------------------------------------------------------

    def control(self, payload: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
        """One control round-trip: send a typed request, return its answer.

        For the non-generation messages (index operations today, whatever
        the engine grows tomorrow) that answer with exactly one event
        carrying the request's id. Error events raise their typed exception,
        so callers never have to inspect for failure.
        """
        self.start()
        request_id = str(payload.get("id") or uuid.uuid4().hex)
        payload = {**payload, "id": request_id}
        with self._waiting_on(request_id) as inbox:
            self._send(payload)
            event = self._next_event(inbox, self._deadline())
        if event.get("type") == "error":
            raise _failure(event)
        return event

    def features(self) -> typing.FrozenSet[str]:
        """What the engine's greeting declared it can do. Starts the engine
        if needed; an engine that predates declarations has no features."""
        self.start()
        return frozenset(self.info.get("features") or ())

    # -- health ------------------------------------------------------------

    def ping(self, timeout: typing.Optional[float] = None) -> float:
        """Round-trip a liveness probe and return how long it took, in seconds.

        Answerable mid-generation, because the engine services its control
        channel between tokens. That is what separates "busy" from "wedged".
        """
        self.start()
        probe = f"probe-{uuid.uuid4().hex[:8]}"
        wait = timeout if timeout is not None else self._unresponsive_after
        started = time.monotonic()

        # Deliberately outside the lock: a probe that has to queue behind the
        # work it is checking on would report nothing useful.
        self._send({"type": "ping", "id": probe})
        deadline = started + wait
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineTimeoutError(
                    body=f"local engine did not answer a ping within {wait}s",
                    code="timeout",
                )
            try:
                event = self._pongs.get(timeout=remaining)
            except queue.Empty:
                continue
            if event == probe:
                return time.monotonic() - started

    def stats(self, timeout: typing.Optional[float] = None) -> typing.Dict[str, typing.Any]:
        """Load figures from the engine: slots, queue depth, queue limit.

        What an autoscaler, a load balancer, or a dashboard needs to decide
        whether this engine wants help. Answered while idle and while busy.
        Carries `prompt_tokens_total` / `cached_tokens_total` too (prompt
        tokens seen and prompt tokens served from cache since startup, whose
        ratio is the lifetime prefix-cache hit rate) and `queued_bytes` /
        `queue_bytes_limit`, the text the queue is holding against what it may
        hold. The same figures `/metrics` and `/v1/status` publish, because a
        caller on this socket must see what a scraper sees.
        """
        self.start()
        wait = timeout if timeout is not None else self._unresponsive_after
        deadline = time.monotonic() + wait
        with self._stats_lock:
            self._send({"type": "stats"})
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EngineTimeoutError(
                        body=f"local engine did not answer a stats request within {wait}s",
                        code="timeout",
                    )
                try:
                    event = self._unrouted.get(timeout=remaining)
                except queue.Empty:
                    continue
                if event is None:
                    # Put the death sentinel back for anyone else waiting on it.
                    self._unrouted.put(None)
                    raise self._died()
                if event.get("type") == "stats":
                    return event
                # Anything else here is a dead letter (an abandoned request's
                # tail, a stale greeting) and is dropped exactly as it would
                # be if nobody had asked for stats.

    # -- generation --------------------------------------------------------

    def _deadline(self) -> typing.Optional[float]:
        return None if self._timeout is None else time.monotonic() + self._timeout

    def _try_license_renewal(self) -> bool:
        """One forced check-in after the engine refused work on its license.

        True means a license valid past now is in place on disk and a retry is
        worth making. Debounced: many threads hitting expiry together produce
        one call to the license server, and everyone shares its outcome.
        """
        from .._licensing import check_in, license_expiry

        with self._license_renewal_lock:
            if time.monotonic() - self._license_renewal_at < 5.0:
                return self._license_renewal_ok
            self._license_renewal_at = time.monotonic()
            self._license_renewal_ok = False
            try:
                renewed = check_in(force=True, key=self._license_key)
            except Exception as exc:
                log.debug("license renewal failed: %s", exc)
                return False
            if renewed is not None:
                expiry = license_expiry(renewed)
                self._license_renewal_ok = (
                    expiry is not None and expiry > time.time()
                )
            if self._license_renewal_ok:
                log.info("license renewed; retrying the declined request")
            return self._license_renewal_ok

    def _try_free_checkin(self) -> bool:
        """One check-in after the engine refused chat until this device checks in.

        True means the engine now holds a fresh answer and a retry is worth
        making. Debounced like a licence renewal, and never for an engine on
        another machine, which checks in for itself.
        """
        if self._tcp is not None:
            return False
        from .._checkin import check_in

        with self._free_checkin_lock:
            if time.monotonic() - self._free_checkin_at < 5.0:
                return self._free_checkin_ok
            self._free_checkin_at = time.monotonic()
            self._free_checkin_ok = check_in(_resolve_binary(), now_please=True,
                                             key=self._license_key)
            return self._free_checkin_ok

    # An `overloaded` decline did no work (the docstring on EngineBusyError
    # promises retrying is safe), so the SDK honours its own advice instead of
    # making every caller write the same loop. Bounded and jittered: sustained
    # saturation still surfaces as EngineBusyError, just not on the first
    # transient spike, and a thousand declined callers don't retry in lockstep.
    #
    # This is why a decline is rarely seen by a caller at all: transient
    # pressure is absorbed here, `EngineBusyWarning` arrives while requests
    # are still succeeding, and the exception is what is left when neither
    # was enough.
    _BUSY_RETRIES = 3

    # The longest one pause may be, whatever the engine asks for.
    _BUSY_PAUSE_MAX_S = 10.0

    def _busy_delay(
        self, attempt: int, retry_after: typing.Optional[float] = None
    ) -> float:
        if retry_after is None:
            return min(2.0, 0.1 * (4**attempt)) * (0.5 + random.random())
        # When the engine said to come back, never sooner, and spread out so
        # everyone it turned away does not return at once.
        pause = retry_after * (1 + random.random() / 2)
        longest = self._BUSY_PAUSE_MAX_S
        return min(pause, longest if self._timeout is None else min(longest, self._timeout))

    def _with_patience(
        self, payload: typing.Dict[str, typing.Any]
    ) -> typing.Dict[str, typing.Any]:
        """The payload, saying how long this caller will wait for a lane: its
        own timeout. Only to an engine that declares it takes that."""
        if "max_wait_ms" in payload or "caller_wait" not in (
            self.info.get("features") or ()
        ):
            return payload
        patience = 0 if self._timeout is None else max(1, int(self._timeout * 1000))
        return {**payload, "max_wait_ms": patience}

    def generate(self, payload: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
        """Run one non-streaming request and return its `done` event.

        A license refusal is retried once after a forced check-in: the engine
        re-reads the license file the moment it changes, so a successful
        renewal makes the retry succeed without a restart. Only when the
        server, too, says no does the error reach the caller. An `overloaded`
        decline is retried with backoff: it did no work, so the retry costs
        the engine nothing it has already spent.
        """
        if self._trial_wanted():
            with self._trial_lock:
                self._trial_ticket()
                return self._generate_licensed(payload)
        for attempt in range(self._BUSY_RETRIES + 1):
            try:
                return self._generate_licensed(payload)
            except EngineBusyError as busy:
                if attempt == self._BUSY_RETRIES:
                    raise
                delay = self._busy_delay(attempt, busy.retry_after)
                log.debug(
                    "request %s: engine busy, retrying in %.2fs",
                    payload.get("id"),
                    delay,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _trial_wanted(self) -> bool:
        """Whether requests go through the trial: starts the engine (which
        is when a trial copy is recognised) if it is not running. An engine
        this SDK does not start is never a trial (the trial refuses --listen),
        so it is not connected to early just to ask."""
        if not self._autostart:
            return False
        self.start()
        return self._trial

    def _trial_ticket(self) -> None:
        """The ticket the next request uses; the engine's refusal otherwise.
        An engine that wound down just now (idle) is started again, once."""
        try:
            _trial.ticket(self.control, f"ticket-{uuid.uuid4().hex[:12]}")
        except EngineDiedError:
            self.start()
            _trial.ticket(self.control, f"ticket-{uuid.uuid4().hex[:12]}")

    def _generate_licensed(
        self, payload: typing.Dict[str, typing.Any]
    ) -> typing.Dict[str, typing.Any]:
        try:
            return self._generate_once(payload)
        except ModelLicenseError:
            if not self._try_license_renewal():
                raise
            return self._generate_once(payload)
        except CheckinRequiredError:
            if not self._try_free_checkin():
                raise
            return self._generate_once(payload)

    def _generate_once(
        self, payload: typing.Dict[str, typing.Any]
    ) -> typing.Dict[str, typing.Any]:
        self.start()
        payload = self._with_patience({**payload, "stream": False})
        request_id = payload.get("id")
        deadline = self._deadline()
        started = time.monotonic()
        log.debug("request %s: %d messages", request_id, len(payload.get("messages", ())))
        # Deliberately unserialised: the engine batches concurrent requests, so
        # a lock here would throw that away and make one client's agents queue
        # behind each other for no reason.
        with self._waiting_on(request_id) as inbox:
            self._send(payload)
            routed = None
            try:
                while True:
                    event = self._next_event(inbox, deadline)
                    kind = event.get("type")
                    if kind == "route":
                        # The engine decided this request answers without its
                        # tools; carried on the reply so no later round adds one.
                        routed = event.get("route")
                        continue
                    if kind == "done":
                        if routed:
                            event["routed"] = routed
                        _warn_if_under_pressure(event)
                        log.debug(
                            "request %s: done in %.2fs (%s prompt + %s completion tokens,"
                            " %s cached, %s drafted)",
                            request_id,
                            time.monotonic() - started,
                            event.get("prompt_tokens", "?"),
                            event.get("completion_tokens", "?"),
                            event.get("cached_tokens", 0),
                            event.get("accepted_draft_tokens", 0),
                        )
                        return event
                    if kind == "error":
                        log.debug(
                            "request %s: engine error %s", request_id, event.get("code")
                        )
                        raise _failure(event)
            except EngineTimeoutError:
                # The request is still running inside the engine. Leaving it
                # there would burn the machine on an answer nobody will read.
                self._abandon(request_id, inbox)
                raise

    def stream(
        self, payload: typing.Dict[str, typing.Any]
    ) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        """Run one streaming request, yielding `token` events then `done`.

        Other requests continue while this one is consumed; only this stream's
        own events arrive here. A license refusal arrives before any token
        (the gate is at admission), so it can be retried once after a forced
        check-in without ever replaying output. The same pre-token guarantee
        holds for an `overloaded` refusal, which is retried with backoff.
        """
        if self._trial_wanted():
            # One request at a time, on its own ticket, held for the whole stream.
            with self._trial_lock:
                self._trial_ticket()
                yield from self._stream_once(payload)
            return
        license_retried = False
        checked_in = False
        busy_retries = 0
        while True:
            yielded = False
            try:
                for event in self._stream_once(payload):
                    yielded = True
                    yield event
                return
            except ModelLicenseError:
                if yielded or license_retried or not self._try_license_renewal():
                    raise
                license_retried = True
            except CheckinRequiredError:
                if yielded or checked_in or not self._try_free_checkin():
                    raise
                checked_in = True
            except EngineBusyError as busy:
                if yielded or busy_retries >= self._BUSY_RETRIES:
                    raise
                busy_retries += 1
                time.sleep(self._busy_delay(busy_retries - 1, busy.retry_after))

    def _stream_once(
        self, payload: typing.Dict[str, typing.Any]
    ) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        self.start()
        payload = self._with_patience({**payload, "stream": True})
        request_id = payload.get("id")
        deadline = self._deadline()
        with self._waiting_on(request_id) as inbox:
            self._send(payload)
            finished = False
            routed = None
            try:
                while True:
                    event = self._next_event(inbox, deadline)
                    kind = event.get("type")
                    if kind == "token":
                        yield event
                    elif kind == "route":
                        routed = event.get("route")
                    elif kind == "done":
                        if routed:
                            event["routed"] = routed
                        finished = True
                        _warn_if_under_pressure(event)
                        yield event
                        return
                    elif kind == "error":
                        finished = True
                        raise _failure(event)
            finally:
                if not finished:
                    self._abandon(request_id, inbox)

    def _abandon(self, request_id: typing.Optional[str], inbox: "queue.Queue") -> None:
        """Cancel a request nobody is waiting for, then wait for it to stop.

        Draining without cancelling would let the engine run to completion
        generating tokens that are thrown away, with the caller blocked for all
        of it. Cancelling first bounds that to one token.
        """
        if request_id is None:
            return
        try:
            self._send({"type": "cancel", "id": request_id})
        except Exception:
            return  # engine already gone; nothing to drain

        # Still drain to the terminal event: those events are in the pipe, and
        # the next request must not read them as its own.
        deadline = time.monotonic() + self._unresponsive_after
        try:
            while True:
                if self._next_event(inbox, deadline).get("type") in ("done", "error"):
                    return
        except (EngineTimeoutError, EngineDiedError):
            return
