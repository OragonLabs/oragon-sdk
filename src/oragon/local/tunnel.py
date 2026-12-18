"""Publish a local engine at a public URL through an outbound tunnel.

A laptop behind a home router cannot accept inbound connections: NAT
refuses them before any flag could matter. What it can always do is
connect *outward*, so `serve --tunnel` runs a helper that dials out to a
relay and asks it to forward traffic back: the engine stays bound to
loopback, the relay hands out a public HTTPS URL, and the access token is
what stands between that URL and the model.

The helper is Cloudflare's `cloudflared`, fetched once from Cloudflare's
official releases into the per-user data directory, the same posture as
model downloads: on first use, cached thereafter, never touching system
paths. The release is pinned and its SHA-256 checked before anything is
unpacked or run. `ORAGON_CLOUDFLARED=path` uses a copy already on PATH
instead, and `ORAGON_CLOUDFLARED=/some/cloudflared` names one.
"""

import collections
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import typing
from pathlib import Path

from .._logging import logger as _root_logger
from .._messages import warn
from .engine import _data_home

log = _root_logger.getChild("tunnel")

# One pinned release, never "latest": what is downloaded and run is exactly
# what was checked. To move it, take the new release's asset digests and the
# checksums Cloudflare lists in its release notes (the notes give the binary
# inside each macOS archive), and update every entry here together.
_VERSION = "2026.11.2"
_RELEASES = f"https://github.com/cloudflare/cloudflared/releases/download/{_VERSION}"

# asset -> (sha256 of the downloaded file, sha256 of the binary inside it, or
# None when the download is the binary itself).
_PINNED: typing.Dict[str, typing.Tuple[str, typing.Optional[str]]] = {
    "cloudflared-darwin-amd64.tgz": (
        "6153d9ec629174882a3adbff2f7dc5a24b4f3bdd7ccc38eaa84fba26eb890311",
        "870dc2094f98befdd993c455234562be4eee51f8fca6e2e356df4579fa7e6766",
    ),
    "cloudflared-darwin-arm64.tgz": (
        "f6d58eeec91ad1ec5fd1f7e4a587303772929b2625be5d24068033851c36ff55",
        "8654fbdc9057f3e13e95f7892f417f8643113bee1b91ee2388fd0acb05210d55",
    ),
    "cloudflared-linux-amd64": (
        "56f13335143ec0e22772963290683a84a04114a35ec64cbc794a4d39ff9bb8cf",
        None,
    ),
    "cloudflared-linux-arm64": (
        "04a7b7f08bce85d56b26ffe1fdbfbb21a074495a363d16f0783c40e25b5c5281",
        None,
    ),
    "cloudflared-windows-amd64.exe": (
        "555b46c85582461d189cac30d14ad05480d612613801be9f110b8ce08c5b2113",
        None,
    ),
}

# The largest file the helper's release is expected to be; anything bigger
# is not the file that was pinned, and is not read to the end.
_MAX_DOWNLOAD = 256 * 1024 * 1024


class TunnelError(RuntimeError):
    """The tunnel could not be provided; the message says what to do."""


def _asset() -> str:
    """The release asset for this machine, or a clear refusal."""
    import platform as _platform

    machine = _platform.machine().lower()
    arch = {"x86_64": "amd64", "amd64": "amd64", "arm64": "arm64", "aarch64": "arm64"}.get(
        machine
    )
    if os.name == "nt":
        if arch != "amd64":
            raise TunnelError(
                f"no tunnel helper is published for Windows on {machine}; "
                "install cloudflared yourself and set ORAGON_CLOUDFLARED to it, "
                "or serve from a machine with a routable address instead."
            )
        return "cloudflared-windows-amd64.exe"
    if arch is None:
        raise TunnelError(
            f"no tunnel helper is published for {machine}; install "
            "cloudflared yourself and set ORAGON_CLOUDFLARED to it."
        )
    if sys.platform == "darwin":
        return f"cloudflared-darwin-{arch}.tgz"
    return f"cloudflared-linux-{arch}"


def tunnels_allowed() -> bool:
    """Whether this machine may open a public tunnel.

    `ORAGON_TUNNEL=0` (or "false"/"no"/"off") switches public tunnels off,
    for a fleet whose administrator sets it in the system environment. Read
    from the real environment only, never from a `.env` file, so a file in a
    project folder cannot turn it back on. It is a policy switch, not a lock:
    someone who controls the machine can still run a tunnel tool of their
    own, which only a network rule stops.
    """
    raw = os.environ.get("ORAGON_TUNNEL", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


#: What a caller hears where tunnels are switched off.
SWITCHED_OFF = (
    "public tunnels are switched off on this machine (ORAGON_TUNNEL=0). "
    "Use --expose to serve your own network instead, or ask whoever "
    "administers this machine."
)


def _refuse_if_switched_off() -> None:
    if not tunnels_allowed():
        raise TunnelError(SWITCHED_OFF)


def ensure_cloudflared() -> Path:
    """The tunnel helper binary, fetched, checked and cached on first use.
    Refused, before anything is fetched, where tunnels are switched off."""
    _refuse_if_switched_off()
    chosen = os.environ.get("ORAGON_CLOUDFLARED", "").strip()
    if chosen:
        return _chosen_helper(chosen)

    exe = "cloudflared.exe" if os.name == "nt" else "cloudflared"
    asset = _asset()
    # The cache is per pinned release, and re-checked before each use: a
    # file someone replaced since it was fetched is not run.
    cached = _data_home() / "oragon" / "bin" / _VERSION / exe
    if cached.exists():
        if _sha256(cached) == _binary_digest(asset):
            return cached
        warn(log, "tunnel_helper_refetched", "the cached tunnel helper does not match its pinned checksum; fetching it again")
    return _download(cached, asset)


def _chosen_helper(chosen: str) -> Path:
    # The operator's own copy, by their explicit choice: "path" for the one
    # on PATH, anything else is the file to use.
    if chosen.lower() == "path":
        found = shutil.which("cloudflared")
        if not found:
            raise TunnelError(
                "ORAGON_CLOUDFLARED=path, but no cloudflared is on PATH. Install "
                "it, or unset ORAGON_CLOUDFLARED to fetch the pinned release."
            )
        return Path(found)
    path = Path(chosen).expanduser()
    if not path.is_file():
        raise TunnelError(
            f"ORAGON_CLOUDFLARED names {path}, which is not a file. Point it at a "
            "cloudflared binary, or unset it to fetch the pinned release."
        )
    return path


def _binary_digest(asset: str) -> str:
    archive_digest, inner_digest = _PINNED[asset]
    return inner_digest or archive_digest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, expected: str, what: str) -> None:
    if _sha256(path) != expected:
        raise TunnelError(
            f"the downloaded tunnel helper ({what}) does not match its pinned "
            "checksum, so it was not run. Retry; if it persists, something "
            "between this machine and the release is altering downloads."
        )


def _download(destination: Path, asset: str) -> Path:
    import urllib.error
    import urllib.request

    archive_digest, inner_digest = _PINNED[asset]
    url = f"{_RELEASES}/{asset}"
    log.info("fetching the tunnel helper (one time, ~20 MB) from %s", url)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Download and unpack in a sibling temp directory, then rename into
    # place, so an interrupted fetch can never leave a truncated binary
    # where a working one is expected (the same discipline as download()).
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as workdir:
        fetched = Path(workdir) / asset
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(
                fetched, "wb"
            ) as sink:
                taken = 0
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    taken += len(block)
                    if taken > _MAX_DOWNLOAD:
                        raise TunnelError(
                            "the tunnel helper download is larger than the pinned "
                            "release; it was not run. Retry later."
                        )
                    sink.write(block)
        except (urllib.error.URLError, OSError) as problem:
            raise TunnelError(
                f"could not fetch the tunnel helper: {problem}. Check network "
                "access and retry, or set ORAGON_CLOUDFLARED to a cloudflared "
                "you installed yourself."
            ) from problem

        # Checked before anything is unpacked, made executable or run.
        _check(fetched, archive_digest, asset)
        if inner_digest is not None:
            binary = Path(workdir) / "cloudflared.bin"
            with tarfile.open(fetched) as archive:
                member = archive.getmember("cloudflared")
                source = archive.extractfile(member) if member.isfile() else None
                if source is None:
                    raise TunnelError(
                        "the tunnel helper archive does not hold the expected "
                        "program; it was not run. Retry later."
                    )
                with source, open(binary, "wb") as sink:
                    shutil.copyfileobj(source, sink)
            _check(binary, inner_digest, "cloudflared")
        else:
            binary = fetched
        binary.chmod(
            binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        os.replace(binary, destination)
    return destination


# The assigned URL is always several hyphenated words; the helper's logs
# also mention its own single-word hosts (api.trycloudflare.com), which a
# looser pattern would match first.
_PUBLIC_URL = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com")


def open_tunnel(
    binary: Path, port: int, timeout: float = 45.0
) -> typing.Tuple[subprocess.Popen, str]:
    """Start a tunnel to 127.0.0.1:`port`; return the process and public URL.

    The helper's own output is consumed on a thread for the life of the
    process: it logs freely, and an unread pipe would eventually block it.
    Only the URL is interesting; everything else is discarded.
    """
    _refuse_if_switched_off()
    proc = subprocess.Popen(
        [
            str(binary),
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://127.0.0.1:{port}",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    published = threading.Event()
    url: typing.List[str] = []
    # The helper's last words are the diagnosis when it dies; keep a few.
    tail: typing.Deque[str] = collections.deque(maxlen=6)

    def scan() -> None:
        assert proc.stderr is not None
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                tail.append(line)
            if not published.is_set():
                match = _PUBLIC_URL.search(line)
                if match:
                    url.append(match.group(0))
                    published.set()

    threading.Thread(target=scan, daemon=True).start()

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if published.wait(0.1):
            return proc, url[0]
        if proc.poll() is not None:
            time.sleep(0.2)  # let the scan thread drain the last lines
            said = "\n  ".join(tail) or "(it said nothing)"
            raise TunnelError(
                f"the tunnel helper exited (code {proc.returncode}) before "
                f"publishing a URL. Its last output:\n  {said}\n"
                "This is usually transient: retry; if it persists, run it "
                f"by hand: {binary} tunnel --url http://127.0.0.1:{port}"
            )
    proc.terminate()
    raise TunnelError(
        f"no public URL within {timeout:.0f}s. Check network access and retry."
    )
