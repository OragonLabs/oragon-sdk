"""The engine this SDK release runs, fetched from Oragon the first time it is needed.

The package carries no engine: the first time one is needed and none is
installed, the SDK asks Oragon's server for this release's engine, checks it
against the SHA-256 the server gives, checks it reports this release's version,
and puts it in place whole or not at all.

It lands in `oragon/engines/<version>-<tier>` in the per-user data folder (the
engine renamed `oragon-serve`), behind a lock file, so every Oragon SDK on a
machine shares one copy.

Off with ORAGON_AUTO_DOWNLOAD=0, the air-gap switch the model downloads read:
then the engine comes from an offline bundle, an install under /opt/oragon or
/usr/local, or ORAGON_SERVE_BIN.
"""

import json
import os
import platform
import re
import shutil
import stat
import tarfile
import typing
import urllib.error
import urllib.request
from pathlib import Path

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .._messages import warn
from .._version import __version__

log = _root_logger.getChild("engine")

#: What the fetched engine is called: a name of its own, as on PATH.
ENGINE_FILE = "oragon-serve.exe" if os.name == "nt" else "oragon-serve"

#: Each SDK release runs the engine of the same version.
ENGINE_VERSION = __version__

_PLATFORMS = {
    ("darwin", "arm64"): "macos-arm64",
    ("linux", "x86_64"): "linux-x86_64",
    ("linux", "amd64"): "linux-x86_64",
    ("linux", "aarch64"): "linux-arm64",
    ("linux", "arm64"): "linux-arm64",
}

# Written into a package at build time: {"tier": "free" | "pro"}. A package
# without it (the public one) runs the engine this machine's licence buys.
_MARKER = Path(__file__).resolve().parent.parent / "_bin" / "engine.json"

# The free engine a platform package carries, so a first run needs no download.
_BUNDLED = Path(__file__).resolve().parent.parent / "_bin" / ("serve.exe" if os.name == "nt" else "serve")

# What the loader says when the system C library is older than the engine's.
_GLIBC_NEEDED = re.compile(r"GLIBC_(\d+\.\d+)' not found")

# Largest package accepted.
_MOST_BYTES = 1 << 30


def platform_name() -> typing.Optional[str]:
    """This machine as engine packages name it, or None where none is published."""
    return _PLATFORMS.get((platform.system().lower(), platform.machine().lower()))


def _marked_tier() -> typing.Optional[str]:
    """The tier a package was built for, when it says."""
    try:
        found = json.loads(_MARKER.read_text())
    except (OSError, ValueError):
        return None
    marked = found.get("tier") if isinstance(found, dict) else None
    return marked if marked in ("free", "pro") else None


def _buys_pro(engine: Path) -> bool:
    """Whether `engine` judges this machine's licence a paid plan's."""
    from .._licensing import license_path, license_status

    return bool(license_status(license_path(), binary=engine).get("paid"))


def tier() -> str:
    """Which engine this machine runs: the package's own tier when it was
    built for one; else the paid engine when it is installed and judges this
    machine's licence a paid plan's, and the free engine otherwise. This
    only chooses which engine to start: Oragon's server hands the paid
    engine only to a paid account, and the engine judges every licence."""
    marked = _marked_tier()
    if marked is not None:
        return marked
    pro = installed("pro")
    return "pro" if pro is not None and _buys_pro(pro) else "free"


def fetch_for_machine(
    *,
    force: bool = False,
    progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
) -> Path:
    """Fetch the engine this machine runs; return its path. A package built
    for a tier fetches that one. Otherwise the free engine comes first (it
    needs no account), and judges this machine's licence: when it is a paid
    plan's, the paid engine is fetched too and is the one returned."""
    marked = _marked_tier()
    if marked is not None:
        return fetch(force=force, progress=progress, which=marked)
    free = bundled() or fetch(force=force, progress=progress, which="free")
    return for_this_machine(free, force=force, progress=progress)


def bundled() -> typing.Optional[Path]:
    """The free engine inside this package, when it is a platform package."""
    return _BUNDLED if _BUNDLED.is_file() else None


def for_this_machine(
    free: Path,
    *,
    force: bool = False,
    progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
) -> Path:
    """`free`, unless this machine's licence is a paid plan's: then the paid
    engine, fetched when it is not installed yet (and downloads are allowed).
    The free engine runs when the paid one cannot be had."""
    _licence_first()
    if not _buys_pro(free):
        return free
    from .download import auto_download_enabled

    present = installed("pro")
    if present is not None and not force:
        return present
    if not auto_download_enabled():
        return present or free
    try:
        return fetch(force=force, progress=progress, which="pro")
    except ApiError as exc:
        # The free engine runs meanwhile, at the free tier's limits.
        warn(log, "paid_engine_unavailable", "the paid engine could not be fetched, so the free one runs: %s", exc.body)
        return free


def _licence_first() -> None:
    """On a machine with a key and no licence yet (a new server, container or
    notebook), fetch the licence before the engine is chosen, waiting no
    longer than an engine start waits for one. The licence decides which
    engine runs: without it, a paid key on a new machine started the free
    engine, which applies the free tier's rules to a paid account."""
    from .._licensing import in_check_in, license_path, load_credentials, renew_in_background

    try:
        if in_check_in() or load_credentials() is None or license_path().exists():
            return
        done = renew_in_background()
        if done is not None:
            from .engine import _LICENCE_WAIT_S

            done.wait(_LICENCE_WAIT_S)
    except Exception as problem:  # noqa: BLE001 - without a licence the free engine runs
        log.debug("no licence fetched before the engine was chosen: %s", problem)


def engine_dir(which: typing.Optional[str] = None, *, version: str = ENGINE_VERSION) -> Path:
    """Where this release's engine is kept once fetched: this package's tier,
    or `which` ("free" or "pro"). An update (`engine_updates`) has another
    `version`, and a folder of its own."""
    from .engine import _data_home

    return _data_home() / "oragon" / "engines" / f"{version}-{which or tier()}"


def _beside(path: Path, what: str) -> Path:
    # `.<whole name>.<what>`, the names every Oragon SDK uses, so they share one lock.
    return path.with_name(f".{path.name}.{what}")


def installed(which: typing.Optional[str] = None, *, version: str = ENGINE_VERSION) -> typing.Optional[Path]:
    """The fetched engine, if it is there."""
    engine = engine_dir(which, version=version) / ENGINE_FILE
    return engine if engine.is_file() else None


def fetch(
    *,
    force: bool = False,
    progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
    which: typing.Optional[str] = None,
    version: str = ENGINE_VERSION,
    sha256: typing.Optional[str] = None,
) -> Path:
    """Fetch this release's engine (this package's tier, or `which`); return
    its path. Locked, so engines started at once on a fresh machine fetch it
    once. For an update, its `version` and the `sha256` Oragon signed for it:
    whatever the server says, only those bytes are accepted."""
    from .cuda import _exclusive

    name = _package_name(which)
    directory = engine_dir(which, version=version)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(_beside(directory, "lock")):
        present = installed(which, version=version)
        if present is not None and not force:
            return present
        offered, url, size = _link(name) if version == ENGINE_VERSION else _link(name, version)
        if sha256 is not None and offered != sha256:
            raise ApiError(body=(
                f"Oragon's server offered other bytes for engine {version} than the ones Oragon signed; "
                "nothing was installed"
            ))
        staging = _beside(directory, "fetching")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            package = _download(name, url, offered, size, staging / "engine.crate", progress)
            carried = _unpack(package, staging / "unpacked") / f"{name}-{version}" / "engine"
            placed = _place(carried, staging / "engine")
            reported = _version_of(placed / ENGINE_FILE)
            if reported is None:
                raise ApiError(body=(
                    f"the engine {name} {version} does not start on this machine "
                    f"({_why_not(placed / ENGINE_FILE)}); nothing was installed"
                ))
            if reported != version:
                raise ApiError(body=(
                    f"Oragon's server sent engine {reported} for this SDK release "
                    f"({version}); nothing was installed"
                ))
            if directory.exists():
                shutil.rmtree(directory)
            placed.rename(directory)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    log.info("engine %s %s installed in %s", name, version, directory)
    return directory / ENGINE_FILE


def _package_name(which: typing.Optional[str] = None) -> str:
    where = platform_name()
    if where is None:
        raise ApiError(body=(
            f"Oragon publishes no engine for {platform.system()} on {platform.machine()}. "
            "Run it on macOS (Apple silicon) or Linux (x86-64 or Arm), or point "
            "ORAGON_SERVE_BIN at an engine you have."
        ))
    return f"oragon-engine-{which or tier()}-{where}"


def _link(name: str, version: str = ENGINE_VERSION) -> typing.Tuple[str, str, int]:
    """(SHA-256, URL, size or 0) for `name` at `version`, from Oragon's server."""
    from .._licensing import ORAGON_SERVER, SERVER_TIMEOUT_S, _require_transport_security, load_credentials

    body: typing.Dict[str, str] = {"name": name, "version": version}
    # Only the paid engine needs an account, so only its request carries one:
    # the key goes only where it was issued, and never over plain HTTP.
    creds = load_credentials() if name.startswith("oragon-engine-pro-") else None
    server = (creds or {}).get("server") or os.environ.get("ORAGON_LICENSE_SERVER") or ORAGON_SERVER
    # The answer names the file to run and its SHA-256, so it must come over a
    # channel nobody on the way can rewrite, key or no key.
    _require_transport_security(server)
    if creds:
        body["license_key"] = creds["license_key"]
        device = _device_for(creds["license_key"])
        if device is not None:
            body["device_fingerprint"] = device
    request = urllib.request.Request(
        server.rstrip("/") + "/v1/engines/download",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
            answer = json.loads(response.read())
    except (OSError, ValueError) as exc:
        refused = isinstance(exc, urllib.error.HTTPError) and exc.code == 404
        raise ApiError(body=(
            f"could not fetch the engine {name} {version} from Oragon "
            + ("(this account's plan does not include it)" if refused else f"({exc})")
            + ". On a machine with no internet, install it from an offline bundle "
            "or set ORAGON_SERVE_BIN; `python -m oragon download engine` retries."
        )) from exc
    sha = answer.get("sha256") if isinstance(answer, dict) else None
    url = answer.get("url") if isinstance(answer, dict) else None
    size = answer.get("size_bytes") if isinstance(answer, dict) else None
    if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdefABCDEF" for c in sha)):
        raise ApiError(body="Oragon's server offered no usable checksum for the engine")
    if not (isinstance(url, str) and url.startswith("https://")):
        raise ApiError(body="Oragon's server offered no usable link to the engine")
    return sha.lower(), url, size if isinstance(size, int) and 0 < size <= _MOST_BYTES else 0


def _device_for(credential: str) -> typing.Optional[str]:
    """The device a device token is used on, for the server to check it
    against the device the token was issued to; None for an account key,
    which is not bound to one. The engine works the identity out, so an
    engine is asked: one already here, else the free engine, fetched first.
    It needs no account, and the paid engine is the one being fetched."""
    from .._licensing import TOKEN_PREFIX, engine_device_id
    from .engine import _found_binary

    if not credential.startswith(TOKEN_PREFIX):
        return None
    engine = _found_binary() or installed("free") or fetch(which="free")
    return engine_device_id(engine)


def _download(name: str, url: str, sha256: str, size: int, destination: Path,
              progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None) -> Path:
    from .download import ModelSource, _fetch_to

    source = ModelSource(filename=destination.name, url=url, size_bytes=size, sha256=sha256,
                         license="the Oragon license")
    # A pre-signed link: no model-host token may ride along.
    return _fetch_to(f"the engine {name}", source, destination, progress, send_token=False)


def _unpack(package: Path, into: Path) -> Path:
    """Unpack a package, refusing anything that would land outside `into`."""
    into.mkdir(parents=True, exist_ok=True)
    root = into.resolve()
    with tarfile.open(package, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            target = (root / member.name).resolve()
            if root not in target.parents and target != root:
                raise ApiError(body=f"the engine package holds a path outside it: {member.name}")
            if member.issym() or member.islnk():
                # A symbolic link is relative to its own folder; a hard link
                # names a member of the archive, relative to its root.
                base = root if member.islnk() else target.parent
                link = (base / member.linkname).resolve()
                if root not in link.parents:
                    raise ApiError(body=f"the engine package links outside it: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise ApiError(body=f"the engine package holds something that is not a file: {member.name}")
        # Every member was checked above; the "data" filter (3.12+) checks again.
        if hasattr(tarfile, "data_filter"):
            archive.extractall(root, members=members, filter="data")
        else:
            archive.extractall(root, members=members)  # noqa: S202
    return root


def _place(carried: Path, into: Path) -> Path:
    """The package's engine folder, with `serve` renamed to `oragon-serve`."""
    if not (carried / "serve").is_file() and not (carried / "serve.exe").is_file():
        raise ApiError(body="the engine package holds no engine")
    shutil.copytree(carried, into, symlinks=True)
    for plain in ("serve", "serve.exe"):
        if (into / plain).is_file():
            (into / plain).rename(into / ENGINE_FILE)
    engine = into / ENGINE_FILE
    engine.chmod(engine.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return into


def _why_not(engine: Path) -> str:
    """The last line an engine that will not run prints, for the message."""
    import subprocess

    try:
        done = subprocess.run([str(engine), "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    said = done.stderr or done.stdout or ""
    needs = _GLIBC_NEEDED.search(said)
    if needs is not None:
        # The one way a published Linux engine fails on a supported machine:
        # an older system C library than it was built against.
        return (f"this Linux is older than the engine supports: it needs glibc {needs.group(1)} or newer, "
                "such as Ubuntu 24.04, Debian 13 or a current python:3 image")
    lines = [line for line in said.splitlines() if line.strip()]
    return lines[-1].strip() if lines else f"exit status {done.returncode}"


def _version_of(engine: Path) -> typing.Optional[str]:
    from .engine import _ENGINE_MARKER, _says_version

    words = _says_version(str(engine)).split()
    return words[1] if len(words) >= 2 and words[0] == _ENGINE_MARKER else None
