"""NVIDIA support, fetched on first use rather than shipped in the wheel.

The x86-64 wheel carries the engine and, beside it, a small `cuda.json` that
names the NVIDIA module built for that same engine: where to fetch it, its
size and its SHA-256. On a machine with an NVIDIA card the module is fetched
once into the per-user data folder, checked against that hash, and the engine
is pointed at it. NVIDIA's own runtime libraries come from
`pip install "oragon[cuda]"`, or from a CUDA the machine already has.

Why not in the wheel: the module is hundreds of megabytes of GPU code, and
most installs never see an NVIDIA card.

Nothing here runs on a machine without an NVIDIA card: the first check is a
look for the driver, and everything else waits behind it.
"""

from __future__ import annotations

import contextlib
import json
import os
import typing
from pathlib import Path

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .._messages import warn

log = _root_logger.getChild("cuda")

#: Beside the engine: what NVIDIA module this engine was built with.
MANIFEST_NAME = "cuda.json"
#: The CUDA major version the module was built against, when the manifest
#: does not say. NVIDIA's runtime wheels are named by it.
DEFAULT_RUNTIME = "12"
#: NVIDIA's runtime packages under `nvidia/` in site-packages, as
#: `oragon[cuda]` installs them, and the folder each keeps its libraries in.
_RUNTIME_PACKAGES = ("cuda_runtime", "cublas")


def card_present() -> bool:
    """Whether this machine has an NVIDIA card, from the driver alone.

    The same evidence the engine uses: the driver's per-card folder or device
    node on Linux, the CUDA driver library on Windows. No subprocess, no
    import of anything NVIDIA's.
    """
    if os.name == "nt":
        root = os.environ.get("SystemRoot")
        return bool(root) and (Path(root) / "System32" / "nvcuda.dll").exists()
    gpus = Path("/proc/driver/nvidia/gpus")
    with contextlib.suppress(OSError):
        if gpus.is_dir() and any(gpus.iterdir()):
            return True
    return Path("/dev/nvidia0").exists()


def manifest(binary: Path) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """The NVIDIA module this engine was built with, or None.

    None for an engine with no NVIDIA build (macOS, ARM) and for a manifest
    that does not hold everything a verified fetch needs: an unverifiable
    download is not one to start.
    """
    path = Path(binary).parent / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    file, url, sha256 = data.get("file"), data.get("url"), data.get("sha256")
    size = data.get("size_bytes")
    if not (isinstance(file, str) and isinstance(url, str) and isinstance(sha256, str)):
        return None
    if not isinstance(size, int) or size <= 0 or "/" in file or "\\" in file:
        return None
    if len(sha256) != 64 or not url.startswith("https://"):
        return None
    return data


def bundled(binary: Path) -> bool:
    """Whether an NVIDIA module already sits beside the engine (a source
    build, an offline bundle, an older wheel). Then nothing is fetched and the
    engine is not pointed anywhere else: one module, loaded once."""
    backends = Path(binary).parent / "backends"
    with contextlib.suppress(OSError):
        return any("cuda" in entry.name.lower() for entry in backends.iterdir())
    return False


def kernels_dir(found: typing.Dict[str, typing.Any]) -> Path:
    """Where this module is kept: by its hash, so two engines built with
    different modules never share a folder, and a module is never replaced
    under an engine that has it loaded."""
    from .engine import _data_home

    return _data_home() / "oragon" / "cuda" / found["sha256"][:16]


def installed(found: typing.Dict[str, typing.Any]) -> typing.Optional[Path]:
    """The fetched module, if it is complete. The hash was checked when it
    arrived; its size is checked here, which catches a file cut short."""
    path = kernels_dir(found) / found["file"]
    with contextlib.suppress(OSError):
        if path.stat().st_size == found["size_bytes"]:
            return path
    return None


@contextlib.contextmanager
def _exclusive(path: Path) -> typing.Iterator[None]:
    """One fetch at a time across processes: several engines starting at once
    on a fresh machine must not write the same partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        try:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        except ImportError:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined]
        yield


def fetch(
    binary: Path,
    *,
    force: bool = False,
    progress: typing.Optional[typing.Callable[[int, typing.Optional[int], bool], None]] = None,
) -> Path:
    """Fetch this engine's NVIDIA module into the data folder; return its path.

    Resumable and checked against the manifest's SHA-256 (the model fetch's
    own transfer), locked against parallel fetches, installed by rename.
    """
    from .download import ModelSource, _fetch_to

    found = manifest(binary)
    if found is None:
        raise ApiError(
            body=(
                "this engine has no NVIDIA support to download: it was built "
                "for a machine without NVIDIA cards, or its install is incomplete."
            )
        )
    directory = kernels_dir(found)
    with _exclusive(directory / ".lock"):
        present = installed(found)
        if present is not None and not force:
            return present
        source = ModelSource(
            filename=found["file"],
            url=found["url"],
            size_bytes=found["size_bytes"],
            sha256=found["sha256"],
            license="NVIDIA support for this Oragon engine",
        )
        # No model-host token: this file is not on the model host.
        return _fetch_to("NVIDIA support", source, directory / found["file"], progress, send_token=False)


def runtime_library_dirs() -> typing.List[Path]:
    """NVIDIA's runtime folders from `oragon[cuda]`, where installed.

    The engine is its own process, so these reach it through its library
    path; nothing is loaded into this Python process.
    """
    import importlib.util

    sub = "bin" if os.name == "nt" else "lib"
    found: typing.List[Path] = []
    for package in _RUNTIME_PACKAGES:
        try:
            spec = importlib.util.find_spec(f"nvidia.{package}")
        except (ImportError, ValueError):
            continue
        for root in (spec.submodule_search_locations or []) if spec else []:
            candidate = Path(root) / sub
            if candidate.is_dir() and candidate not in found:
                found.append(candidate)
    return found


def _prepend(variable: str, dirs: typing.Sequence[Path], env: typing.Dict[str, str]) -> None:
    current = env.get(variable)
    parts = [str(d) for d in dirs] + ([current] if current else [])
    env[variable] = os.pathsep.join(parts)


def engine_env(binary: typing.Optional[Path], *, computes: bool = True) -> typing.Optional[typing.Dict[str, str]]:
    """The environment an engine starts with on an NVIDIA machine, or None to
    inherit this one unchanged.

    `computes` is False for an engine that generates nowhere here (the GPU
    server backend forwards to a model server; a speech-only engine runs no
    chat model): it needs no NVIDIA module.
    """
    if binary is None or not computes or not card_present():
        return None
    env = dict(os.environ)
    changed = False
    if not bundled(binary):
        found = manifest(binary)
        if found is None:
            return None
        module = installed(found)
        if module is None:
            module = _first_use(binary)
        if module is not None:
            _prepend("ORAGON_BACKENDS_DIR", [module.parent], env)
            changed = True
    runtime = runtime_library_dirs()
    if runtime:
        _prepend("PATH" if os.name == "nt" else "LD_LIBRARY_PATH", runtime, env)
        changed = True
    return env if changed else None


def env_for(command: typing.Sequence[str]) -> typing.Optional[typing.Dict[str, str]]:
    """`engine_env` for an engine command line, as every start site builds one:
    an engine forwarding to a GPU server, or serving speech alone, computes no
    chat here and needs no NVIDIA module."""
    computes = "--gpu-server" not in command and "--no-chat-model" not in command
    return engine_env(Path(command[0]), computes=computes) if command else None


def _first_use(binary: Path) -> typing.Optional[Path]:
    """Fetch the module the first time an NVIDIA card is used, unless
    downloads are switched off. A failure is said and the engine starts
    without it: on the CPU, which it then reports itself."""
    from .download import auto_download_enabled

    if not auto_download_enabled():
        warn(log, "nvidia_support_missing",
            "NVIDIA card found, but its support is not installed and downloads "
            "are off. Install it with `python -m oragon download cuda`."
        )
        return None
    log.info("NVIDIA card found: fetching this engine's NVIDIA support (once)")
    try:
        return fetch(binary)
    except (ApiError, OSError) as problem:
        body = getattr(problem, "body", None) or str(problem)
        warn(log, "nvidia_support_unavailable", "could not fetch NVIDIA support, so this start runs without it: %s", body)
        return None


def report(binary: typing.Optional[Path]) -> typing.Dict[str, typing.Any]:
    """What `oragon doctor` says about NVIDIA support on this machine."""
    card = card_present()
    found = manifest(binary) if binary else None
    module = installed(found) if found else None
    return {
        "card": card,
        "bundled": bool(binary) and bundled(binary),
        "available": found is not None,
        "kernels": str(module) if module else None,
        "runtime_dirs": [str(d) for d in runtime_library_dirs()] if card else [],
        "runtime": (found or {}).get("runtime", DEFAULT_RUNTIME),
    }
