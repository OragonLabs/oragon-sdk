"""`python -m oragon doctor`: everything support needs, in one paste.

A bug report that starts with this output skips the twenty-message thread
about platform, RAM, versions and where the models are. Every check degrades
gracefully: a probe that fails reports "unknown" rather than taking the
doctor down with it, because the machine most worth diagnosing is the one
where things are broken.

Secrets are reported as present/absent, never by value.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import typing
from pathlib import Path

from ._logging import emit
from ._logging import logger as _root_logger
from ._version import PROTOCOL_VERSION, __version__, _installed_version
from .config import config

log = _root_logger.getChild("doctor")


def _ram_bytes() -> typing.Tuple[typing.Optional[int], typing.Optional[int]]:
    """(total, available) physical memory, or None where unknowable."""
    total: typing.Optional[int] = None
    available: typing.Optional[int] = None
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5
            )
            total = int(out.stdout.strip())
            # vm_stat reports pages; free + inactive is what a new allocation
            # can realistically claim without swapping.
            vm = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=5
            ).stdout
            page = 4096
            for line in vm.splitlines():
                if "page size of" in line:
                    page = int("".join(c for c in line if c.isdigit()))
            counts = {}
            for line in vm.splitlines():
                if ":" in line:
                    key, _, value = line.partition(":")
                    value = value.strip().rstrip(".")
                    if value.isdigit():
                        counts[key.strip()] = int(value)
            free = counts.get("Pages free", 0) + counts.get("Pages inactive", 0)
            available = free * page if free else None
        elif sys.platform.startswith("linux"):
            meminfo = Path("/proc/meminfo").read_text()
            fields = {}
            for line in meminfo.splitlines():
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    fields[key] = int(parts[0]) * 1024
            total = fields.get("MemTotal")
            available = fields.get("MemAvailable")
    except Exception:
        pass
    return total, available


def _gpu_memory(measured: typing.Optional[typing.Dict[str, typing.Any]]) -> \
        typing.Dict[str, typing.Any]:
    """The ceiling on memory the GPU may hold, and whether it can be raised.

    The number comes from the device itself, by way of the engine's hardware
    probe. It is not derived from how much RAM the machine has, because on a
    unified-memory Mac the two are different questions: the GPU is allowed a
    fixed share of system memory, well under the whole, and that share is what
    decides whether a model runs on the GPU or falls back to the CPU.

    That fallback is a cliff, not a slope, which is why this is reported
    rather than left to be discovered. On macOS the ceiling is a setting,
    so a model just over it can be brought back under by raising the limit
    rather than by choosing a smaller model.
    """
    report: typing.Dict[str, typing.Any] = {"applies": False}
    limit = (measured or {}).get("gpu_memory_bytes")
    if not limit:
        return report
    report.update(applies=True, limit_bytes=int(limit), adjustable=False)

    if sys.platform != "darwin":
        # A discrete card's memory is a property of the card. Nothing to raise.
        return report

    def _sysctl(name: str) -> typing.Optional[int]:
        try:
            out = subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, timeout=5
            )
            return int(out.stdout.strip()) if out.returncode == 0 else None
        except Exception:
            return None

    # A non-zero value means somebody has already chosen; zero or absent means
    # the system default is in force and there is room to ask for more.
    configured = _sysctl("iogpu.wired_limit_mb") or 0
    report.update(
        adjustable=True,
        configured=configured > 0,
        ram_bytes=_sysctl("hw.memsize"),
    )
    return report


def _speed(row: typing.Dict[str, typing.Any], sampled: bool) -> str:
    """One model's rate: the expectation, and the bound when they differ.

    A machine quoted from its own sampled generation has no gap between
    them worth printing (the sample *is* the rate), so the second number
    only appears where the first is an estimate standing in for one.
    """
    expected, ceiling = row["expected_tok_s"], row["decode_ceiling_tok_s"]
    if not ceiling:
        return "unknown"
    if sampled or not expected:
        return f"~{ceiling:.0f} tok/s"
    return f"~{expected:.0f} of {ceiling:.0f} tok/s"


def _context(row: typing.Dict[str, typing.Any]) -> str:
    """How much conversation fits alongside the weights."""
    room = row["usable_context_tokens"]
    if room is None:
        return "-"
    return "no room" if room == 0 else f"{room:,} tokens"


def _flags(row: typing.Dict[str, typing.Any]) -> str:
    """What is worth saying about a row beyond its two numbers.

    Kept out of the aligned columns deliberately: a note that varies in
    length inside a column is a column that stops lining up.
    """
    notes = []
    if row.get("fits_on_gpu") is False:
        notes.append("** OVER THE GPU LIMIT: WILL RUN ON THE CPU **")
    if row["fits_comfortably"] is False:
        notes.append("** TIGHT FIT **")
    room, trained = row["usable_context_tokens"], row["train_context_tokens"]
    if room and trained and room >= trained:
        notes.append("the whole window it was trained for")
    return ("   " + ", ".join(notes)) if notes else ""


def _recommended(row: typing.Dict[str, typing.Any]) -> str:
    """A publisher's sampling advice, in the names a caller would pass."""
    advice = row.get("recommended_sampling") or {}
    order = ("temperature", "top_p", "top_k", "repeat_penalty")
    parts = []
    for key in order:
        if key not in advice:
            continue
        value = advice[key]
        shown = f"{int(value)}" if key == "top_k" else f"{value:g}"
        parts.append(f"{key} {shown}")
    return ", ".join(parts)


def _gb(n: typing.Optional[int]) -> str:
    return "unknown" if n is None else f"{n / 1024**3:.1f} GB"


def _bytes(n: typing.Optional[int]) -> str:
    """A byte count in whatever unit a reader can hold in their head.

    Not `_gb`, which always says GB because the figures it formats are
    machine memory. A waiting room holding 12 KB reported as "0.0 GB" tells
    an operator nothing, and that is the number this formats most often.
    """
    if n is None:
        return "unknown"
    for unit, size in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{n} B"


def _engine_binary() -> typing.Dict[str, typing.Any]:
    from .local.engine import _found_binary

    binary = _found_binary()
    report: typing.Dict[str, typing.Any] = {
        "found": binary is not None,
        "path": str(binary) if binary else None,
        "version": None,
    }
    if binary is not None:
        try:
            out = subprocess.run(
                [str(binary), "--version"], capture_output=True, text=True, timeout=10
            )
            text = (out.stdout or out.stderr).strip()
            if out.returncode == 0 and text:
                report["version"] = text.splitlines()[0]
        except Exception:
            pass  # an engine without --version is old, not broken
    return report


def _speech() -> typing.Dict[str, typing.Any]:
    """Whether this installation can transcribe: the runtime beside the engine,
    and the speech model on disk. Names neither by library."""
    from .local.download import default_model, speech_model_dir
    from .types.local_models import SpeechModel
    from .local.engine import _found_binary

    named = os.environ.get("ORAGON_SPEECH_RUNTIME")
    binary = _found_binary()
    if named:
        installed = Path(named).is_file()
    else:
        # A runtime shared library beside the engine, which is where the
        # engine looks; the engine knows its exact name, this only needs to
        # know it is there.
        folder = Path(binary).parent if binary else None
        installed = bool(folder and folder.is_dir() and any(
            f.is_file() and "runtime" in f.name and f.suffix in (".so", ".dylib", ".dll")
            for f in folder.iterdir()
        ))
    name = default_model("speech", SpeechModel.ENGLISH_V2)
    model = speech_model_dir(name)
    return {
        "runtime_installed": installed,
        "model": name,
        "model_path": str(model) if model else None,
        "model_sealed": bool(model and (model / "sealed-manifest.json").is_file()),
    }


def _models(hash_files: bool) -> typing.List[typing.Dict[str, typing.Any]]:
    from .local.engine import _model_dirs, _public_name

    rows: typing.List[typing.Dict[str, typing.Any]] = []
    for directory in _model_dirs():
        for pattern in ("*.gguf", "*.agm"):
            for path in sorted(directory.glob(pattern)):
                row: typing.Dict[str, typing.Any] = {
                    "name": _public_name(path),
                    "file": str(path),
                    "size_bytes": path.stat().st_size,
                }
                if hash_files:
                    digest = hashlib.sha256()
                    with open(path, "rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                    row["sha256"] = digest.hexdigest()
                    sidecar = path.parent / (path.name + ".sha256")
                    if sidecar.exists():
                        recorded = sidecar.read_text().strip()
                        row["matches_recorded_sha256"] = recorded == row["sha256"]
                rows.append(row)
    return rows


def _shared_engine() -> typing.Dict[str, typing.Any]:
    from .local.engine import default_socket_path, log_tail

    def _log_tail(sock: Path) -> typing.Optional[typing.List[str]]:
        """The daemon's last words, or None when it has left none."""
        log_path = sock.with_suffix(".log")
        if not log_path.exists():
            return None
        tail = log_tail(log_path, lines=5)
        return tail.splitlines() if tail else None

    # Sockets are per-model, so a machine can have several daemons, and the
    # one that matters to the operator is whichever is actually up. Scan the
    # runtime directory rather than assuming the default model's socket.
    default = default_socket_path()
    sockets: typing.List[Path] = []
    try:
        sockets = sorted(default.parent.glob("*.sock"))
    except Exception:
        pass
    if not sockets:
        sockets = [default]

    engines = []
    for sock in sockets:
        entry: typing.Dict[str, typing.Any] = {
            "socket": str(sock),
            "listening": sock.exists(),
            "log_tail": _log_tail(sock),
        }
        # A socket file is not a working engine. If something is listening,
        # talk to it: a ping proves it answers, stats says how loaded it is,
        # and the greeting names its version. Every probe degrades to a
        # report, never an exception: doctor's job is to describe the
        # machine, not to fail on it.
        if entry["listening"]:
            entry.update(_live_engine(sock))
        engines.append(entry)
    return {"dir": str(default.parent), "engines": engines}


def _live_engine(socket_path: Path) -> typing.Dict[str, typing.Any]:
    from .local.engine import LocalEngine

    live: typing.Dict[str, typing.Any] = {"reachable": False}
    try:
        engine = LocalEngine(socket_path=socket_path, autostart=False)
    except Exception as exc:
        live["error"] = str(exc)
        return live
    try:
        live["ping_ms"] = round(engine.ping(timeout=5.0) * 1000, 1)
        live["reachable"] = True
        live["engine_version"] = engine.info.get("version")
        live["model"] = engine.info.get("model")
        stats = engine.stats(timeout=5.0)
        live["slots"] = f"{stats.get('slots_busy', '?')}/{stats.get('slots_total', '?')} busy"
        live["queued"] = stats.get("queued")
        live["queue_limit"] = stats.get("queue_limit")
        # What the waiting is costing in memory, beside how many are waiting.
        # Depth cannot express it: a thousand one-line prompts and twenty
        # documents are nothing like the same amount of held text, and the byte
        # budget is the gate that will decline the next caller. Absent on an
        # engine too old to report it, which is why nothing below assumes it.
        live["queued_bytes"] = stats.get("queued_bytes")
        live["queue_bytes_limit"] = stats.get("queue_bytes_limit")
        # What the waiting has cost, not just how deep it got. Depth is a
        # snapshot and an operator deciding on lanes cannot act on it: a machine
        # sitting at depth 2 all day costs its callers more than one that
        # touched 40 for a second. Defaulted rather than required, because an
        # older engine on the far end of this socket does not report them.
        waits = stats.get("queue_waits") or 0
        total_ms = stats.get("queue_wait_ms_total") or 0
        if waits:
            live["waited_total_s"] = round(total_ms / 1000, 1)
            live["waited_mean_ms"] = round(total_ms / waits)
            live["waited_longest_ms"] = stats.get("queue_wait_ms_peak") or 0
            live["waits"] = waits
    except Exception as exc:
        live["error"] = str(exc)
    finally:
        try:
            engine.close()
        except Exception:
            pass
    return live


def _license_report() -> typing.Dict[str, typing.Any]:
    # When the cached license expires, and whether that is imminent. Doctor is
    # where an operator looks *before* "the engine declined my request"; the
    # answer should already be here.
    from ._licensing import license_expiry, license_path

    import time as _time

    path = license_path()
    report: typing.Dict[str, typing.Any] = {
        "file": str(path),
        "present": path.exists(),
    }
    if not report["present"]:
        return report
    from .local.engine import _found_binary

    # Only the engine reads a licence. With none installed, say so: asking
    # would try to fetch one, and "unreadable" would blame the licence.
    if _found_binary() is None:
        report["expires"] = "unchecked: no engine installed"
        return report
    expiry = license_expiry(path)
    if expiry is None:
        report["expires"] = "unreadable"
        return report
    remaining = expiry - _time.time()
    report["expires_in_days"] = round(remaining / 86400, 1)
    report["expired"] = remaining <= 0
    return report


def _config_report() -> typing.Dict[str, typing.Any]:
    # Values that locate things are safe and useful; credentials are not.
    return {
        "api_key": "set" if config.api_key else None,
        "auth_token": "set" if config.auth_token else None,
        "model": config.model,
        "model_dir": config.model_dir,
        "serve_bin": config.serve_bin,
        "socket": config.socket,
        "threads": config.threads,
        "threads_batch": config.threads_batch,
        "debug": config.debug,
    }


def _capacity(models: typing.List[typing.Dict[str, typing.Any]],
              available: typing.Optional[int]) -> typing.Dict[str, typing.Any]:
    """What this machine can drive, measured rather than guessed.

    The engine measures the memory system and compute once and caches it;
    from that, plus what each model's header says about its shape, both a
    decode ceiling and an expected rate follow. Absent an engine binary
    there is nothing to measure with, and the section is simply omitted.

    Two numbers are reported per model, deliberately. The ceiling is a law:
    a token reads every weight and the whole cache, so nothing beats
    bandwidth over bytes-per-token. The expectation is the ceiling scaled by
    the fraction of peak this machine actually sustains, which is measured
    from a real generation where one has been sampled and assumed from the
    published range where it has not. Reporting only the first invites
    reading a bound as a promise; reporting only the second hides where the
    number came from.
    """
    from .local import download, gguf, hardware
    from .local.engine import _found_binary

    binary = _found_binary()
    if binary is None:
        return {"available": False}

    measured = hardware.probe(binary)
    if measured is None:
        return {"available": False}

    basis = hardware.resolve_decode_basis(measured)
    gpu = _gpu_memory(measured)
    gpu_limit = gpu.get("limit_bytes")

    context = hardware.DEFAULT_CONTEXT
    report: typing.Dict[str, typing.Any] = {
        "available": True,
        "device": measured.get("device"),
        "bandwidth_gbs": measured.get("bandwidth_gbs"),
        "decode_bandwidth_gbs": basis.bandwidth_gbs,
        "bandwidth_basis": basis.bandwidth_note,
        "utilisation": basis.utilisation,
        "utilisation_basis": basis.utilisation_note,
        "compute_gflops": measured.get("compute_gflops"),
        "ridge_flops_per_byte": measured.get("ridge_flops_per_byte"),
        "prefill_chunk": measured.get("prefill_chunk"),
        "ubatch": measured.get("ubatch"),
        "throughput_saturating_slots": measured.get("recommended_slots"),
        "quoted_at_context": context,
        "gpu_memory": gpu,
        # An NVIDIA card the engine found and is not computing on, with the
        # reason it can see. Absent when there is none or it is in use.
        "unused_gpu": measured.get("unused_gpu"),
        "models": [],
    }
    for row in models:
        size = row.get("size_bytes") or 0
        geometry = gguf.read_geometry(row["file"])
        cache = hardware.cache_bytes(geometry, context)
        ceiling = hardware.decode_ceiling_tok_s(basis.bandwidth_gbs, size, cache)
        expected = hardware.expected_tok_s(
            basis.bandwidth_gbs, size, cache, basis.utilisation
        )
        room = hardware.usable_context(available, size, geometry)
        report["models"].append({
            "name": row["name"],
            "size_bytes": size,
            "cache_bytes_per_token": (
                geometry.cache_bytes_per_token() if geometry else None
            ),
            "cache_bytes_at_quoted_context": cache or None,
            "decode_ceiling_tok_s": ceiling,
            "expected_tok_s": expected,
            # Room to work in, not just room to load. The weights are the
            # smaller half of this question at any real context length: a
            # model that loads with a gigabyte to spare has somewhere to put
            # a short conversation and nowhere to put a long one.
            "usable_context_tokens": room,
            "train_context_tokens": geometry.train_context if geometry else None,
            # What this model's publisher recommends sampling it at, read from
            # their own metadata. Reported, never applied; see
            # `download.recommended_sampling`. Empty where a publisher
            # publishes none, which is a different fact from agreeing with us.
            "recommended_sampling": download.recommended_sampling(row["name"]),
            # Weights plus cache, and nothing else: the runtime reservation
            # that `memory_needed` adds is host headroom, which is not what
            # this ceiling governs.
            "fits_on_gpu": (
                None if gpu_limit is None else (size + cache) <= gpu_limit
            ),
            "fits_comfortably": (
                None if available is None
                else hardware.memory_needed(size, geometry, context) <= available
            ),
        })
    return report


def _saved_state() -> typing.Dict[str, typing.Any]:
    # Mirrors the engine's placement rule for saved prompt state ($XDG_DATA_HOME
    # or ~/.local/share, then oragon/state). Reported because the files are
    # otherwise invisible: they are how warm prompts and idle conversations
    # come back without re-prefilling, and how disk fills when the budget
    # (`state_cache_gb`) is set high.
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    directory = base / "oragon" / "state"
    files = 0
    total = 0
    try:
        for entry in directory.iterdir():
            if entry.is_file():
                files += 1
                total += entry.stat().st_size
    except OSError:
        pass
    return {"dir": str(directory), "files": files, "total_bytes": total}


def _gpu_backend() -> typing.Dict[str, typing.Any]:
    """Whether this machine can serve with the GPU backend, as the engine
    sees it (`serve --probe-gpu-server`), for this interpreter: is its model
    server installed (`installed`), is there a card (`accelerator_visible`),
    and so `usable`. Neither is required: the GPU backend is one way to run,
    not the way. None of it when no engine can be asked."""
    from ._licensing import run_engine
    from .local.engine import _found_binary

    # Only an engine already here is asked: a report never downloads one.
    binary = _found_binary()
    if binary is None:
        return {"installed": None, "accelerator_visible": None, "usable": None}
    try:
        found = json.loads(run_engine(["--probe-gpu-server", "--gpu-server-python", sys.executable],
                                      binary=binary))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        found = None
    if not isinstance(found, dict):
        return {"installed": None, "accelerator_visible": None, "usable": None}
    return {key: found.get(key) for key in ("installed", "accelerator_visible", "usable")}


def _nvidia() -> typing.Dict[str, typing.Any]:
    """NVIDIA support for this engine: the card, the module, NVIDIA's runtime."""
    from .local import cuda
    from .local.engine import _found_binary

    return cuda.report(_found_binary())


#: The one command that fixes each reason the engine gives for an unused card.
_NVIDIA_FIX = {
    "runtime_missing": 'pip install "oragon[cuda]"',
    "no_support": "python -m oragon download cuda",
}


def _hardware(
    capacity: typing.Mapping[str, typing.Any],
    nvidia: typing.Mapping[str, typing.Any],
    available: typing.Optional[int],
    servers: typing.Mapping[str, typing.Any],
) -> typing.Dict[str, typing.Any]:
    """A short hardware readout: is there a GPU, how much memory is free, and
    has any model fallen back to the CPU.

    The GPU comes from the engine's own measurement (`local/hardware.py`)
    where an engine is installed, and otherwise from what the system shows
    without one: an NVIDIA driver, or Apple silicon.
    """
    device = capacity.get("device") if capacity.get("available") else None
    if device and "cpu" not in str(device).lower():
        gpu: typing.Optional[str] = str(device)
    elif nvidia.get("card"):
        gpu = "NVIDIA card"
    elif sys.platform == "darwin" and platform.machine() == "arm64":
        gpu = "Apple GPU"
    else:
        gpu = None
    fallback = []
    unused = capacity.get("unused_gpu")
    if unused:
        fallback.append({"where": "Oragon engine", "model": None, "cpu_share": 1.0, "reason": unused.get("reason")})
    fallback.extend(
        {"where": entry["name"], "model": row["model"], "cpu_share": row["cpu_share"]}
        for entry in servers.get("found") or []
        for row in entry.get("placement") or []
        if row.get("cpu_share")
    )
    return {
        "gpu_found": gpu is not None,
        "gpu": gpu,
        "device": device,
        "free_memory_bytes": available,
        "cpu_fallback": fallback,
    }


def collect(
    hash_files: bool = False,
    base_url: typing.Optional[str] = None,
    model: typing.Optional[str] = None,
    api_key: typing.Optional[str] = None,
    deep: bool = False,
) -> typing.Dict[str, typing.Any]:
    """Every diagnostic as one JSON-serialisable dict.

    `base_url` checks the model server at that address instead of looking
    for servers on this machine; `model` also checks the servers have it;
    `api_key` is sent to that server only; `deep` adds one-token test
    requests to what each server is asked.
    """
    from . import _doctor_servers

    total, available = _ram_bytes()
    models = _models(hash_files)
    capacity = _capacity(models, available)
    nvidia = _nvidia()
    servers = _doctor_servers.check(base_url, model=model, api_key=api_key, **({"deep": True} if deep else {}))
    installed = _installed_version()
    return {
        "sdk_version": installed or __version__,
        # Set only when the install's record and the code that runs disagree:
        # an editable install made at an older version, say. Its record is
        # what a dependency resolver acted on; this is what is running.
        **({"running_version": __version__} if installed and installed != __version__ else {}),
        "protocol_version": PROTOCOL_VERSION,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "ram_total_bytes": total,
        "ram_available_bytes": available,
        "engine_binary": _engine_binary(),
        "models": models,
        "speech": _speech(),
        "gpu_memory": capacity.get("gpu_memory", {"applies": False}),
        "capacity": capacity,
        "gpu_backend": _gpu_backend(),
        "nvidia": nvidia,
        "shared_engine": _shared_engine(),
        "saved_state": _saved_state(),
        "license": _license_report(),
        "config": _config_report(),
        "servers": servers,
        "hardware": _hardware(capacity, nvidia, available, servers),
    }


def add_arguments(parser: typing.Any) -> None:
    """The `doctor` options beyond --json and --hash, on an argparse parser."""
    parser.add_argument(
        "--base-url", metavar="URL", default=None,
        help="check the model server at this address instead of looking for servers on this machine",
    )
    parser.add_argument(
        "--model", metavar="NAME", default=None,
        help="also check that the servers have this model",
    )
    parser.add_argument(
        "--report", metavar="FILE", default=None,
        help="also write a JSON report about each server to FILE, to attach to an issue "
        "(runtime, version, profile, what probing found; nothing is sent anywhere)",
    )
    parser.add_argument(
        "--deep", action="store_true",
        help="send each server a few one-token test requests, and with --report run the contract checks",
    )


def run_from_args(args: typing.Any) -> int:
    """`python -m oragon doctor` with the parsed command line."""
    return run(
        as_json=getattr(args, "json", False),
        hash_files=getattr(args, "hash", False),
        base_url=getattr(args, "base_url", None),
        model=getattr(args, "model", None),
        report_path=getattr(args, "report", None),
        deep=bool(getattr(args, "deep", False)),
    )


def _write_report(
    path: str, report: typing.Mapping[str, typing.Any], *, deep: bool,
    model: typing.Optional[str], api_key: typing.Optional[str],
) -> None:
    """`--report FILE`: the servers part, for an issue. Logged, not emitted,
    so `--json` output on stdout stays one document."""
    from . import _doctor_report

    data = _doctor_report.build(report["servers"], sdk_version=report["sdk_version"], deep=deep,
                                model=model, api_key=api_key)
    try:
        where = _doctor_report.write(path, data)
    except OSError as exc:
        log.warning("could not write the report to %s: %s", path, exc)
        return
    log.info("wrote the server report to %s; nothing was sent anywhere", where)


def _emit_hardware(hardware: typing.Mapping[str, typing.Any]) -> None:
    free = hardware.get("free_memory_bytes")
    gpu = hardware.get("gpu") or "none found, models run on the CPU"
    emit(f"hardware   GPU: {gpu}; {_gb(free)} memory free")
    for row in hardware.get("cpu_fallback") or []:
        if row.get("model") is None:
            continue  # the engine's unused card is said on its own gpu line
        if row["cpu_share"] >= 1.0:
            emit(f"           CPU fallback: {row['model']} on {row['where']} runs entirely on the CPU")
        else:
            emit(f"           CPU fallback: {row['model']} on {row['where']} runs {row['cpu_share']:.0%} "
                 "on the CPU (it did not fit in GPU memory)")


def run(
    as_json: bool = False,
    hash_files: bool = False,
    base_url: typing.Optional[str] = None,
    model: typing.Optional[str] = None,
    api_key: typing.Optional[str] = None,
    report_path: typing.Optional[str] = None,
    deep: bool = False,
) -> int:
    from . import _doctor_servers

    # The server options only when given, so a caller (or a test) built
    # around the older `collect(hash_files=...)` keeps working.
    extra = {k: v for k, v in (("base_url", base_url), ("model", model), ("api_key", api_key), ("deep", deep)) if v}
    report = collect(hash_files=hash_files, **extra)
    if report_path:
        _write_report(report_path, report, deep=deep, model=model, api_key=api_key)
    # With an address given, the answer is about that server.
    server_failed = bool(base_url) and not report["servers"]["found"]
    if as_json:
        emit(json.dumps(report, indent=2))
        return 1 if server_failed else 0

    binary = report["engine_binary"]
    emit(f"oragon {report['sdk_version']}  (wire protocol {report['protocol_version']})")
    if "running_version" in report:
        emit(
            f"           installed as {report['sdk_version']}, but the code running is "
            f"{report['running_version']}: reinstall the package to bring them together"
        )
    emit(f"python     {report['python']}  on {report['platform']}")
    emit(
        f"memory     {_gb(report['ram_total_bytes'])} total, "
        f"{_gb(report['ram_available_bytes'])} available"
    )
    gpu = report.get("gpu_memory") or {}
    if gpu.get("applies"):
        line = f"gpu        {_gb(gpu['limit_bytes'])} reachable by the GPU"
        ram = gpu.get("ram_bytes")
        if ram:
            line += f", out of {_gb(ram)} of memory"
        emit(line)
        # Only worth suggesting where it is both possible and useful: a limit
        # already within a couple of gigabytes of total RAM has nothing left
        # to give, and raising it further would starve the rest of the system.
        headroom = (ram or 0) - gpu["limit_bytes"]
        if gpu.get("adjustable") and not gpu.get("configured") and headroom > 2 * 1024**3:
            emit("           a model over that runs on the CPU instead. To raise the ceiling:")
            emit("           sudo sysctl iogpu.wired_limit_mb=<megabytes>   (resets on reboot)")
    _emit_hardware(report["hardware"])

    # The GPU backend, reported only when there is something to say. Silence
    # on an ordinary machine is correct: it is one way to serve, not a
    # missing requirement, and a permanent "not installed" line reads as a
    # defect on every laptop that will never want it.
    capacity = report.get("capacity") or {}
    nvidia = report.get("nvidia") or {}
    unused = capacity.get("unused_gpu")
    backend = report.get("gpu_backend") or {}
    if unused and backend.get("usable"):
        # The card does serve, through the GPU server: only model files run
        # on the CPU. Saying "not used" here sent people chasing a fault.
        emit(f"gpu        {unused['card']}: models from Hugging Face run on it "
             "(oragon serve MODEL --gpu auto)")
        emit(f"           .gguf files run on {capacity.get('device') or 'the CPU'}: {unused['reason']}")
    elif unused:
        emit(f"gpu        {unused['card']} found but not used: {unused['reason']}")
        emit(f"           chat runs on {capacity.get('device') or 'the CPU'} instead")
        fix = _NVIDIA_FIX.get(unused.get("kind", ""))
        # Fetching only helps an engine that has NVIDIA support to fetch.
        if fix and (unused.get("kind") != "no_support" or nvidia.get("available")):
            emit(f"           fix: {fix}")
    elif nvidia.get("card") and nvidia.get("kernels"):
        emit(f"gpu        NVIDIA support installed at {nvidia['kernels']}")
    if backend.get("usable"):
        emit('gpu        server available: pass gpu_server="host:port" to serve from it')
    elif backend.get("accelerator_visible") and not backend.get("installed"):
        emit('gpu        to serve from a separate GPU server instead: pip install "oragon[gpu]"')

    from .local.download import auto_download_enabled

    fetchable = not binary["found"] and auto_download_enabled()
    if binary["found"]:
        version = f"  ({binary['version']})" if binary["version"] else ""
        emit(f"engine     {binary['path']}{version}")
    elif fetchable:
        # A fresh install: the engine of this version downloads by itself.
        emit("engine     not downloaded yet: it downloads on first use, or now with")
        emit("           `python -m oragon download engine`")
    else:
        emit("engine     NOT FOUND, and downloads are off (ORAGON_AUTO_DOWNLOAD=0):")
        emit("           `python -m oragon download engine` fetches it, or set")
        emit("           $ORAGON_SERVE_BIN; `doctor --json` lists the paths searched")

    if report["models"]:
        emit("models")
        for row in report["models"]:
            size = f"{row['size_bytes'] / 1024**3:.2f} GB"
            line = f"  {row['name']:<16} {size:>9}  {row['file']}"
            if "sha256" in row:
                line += f"\n                   sha256 {row['sha256']}"
                if row.get("matches_recorded_sha256") is False:
                    line += "  ** DOES NOT MATCH RECORDED HASH **"
            emit(line)
    else:
        emit("models     none found: fetch one with `python -m oragon download <name>`")

    # Said only where there is an engine to say it about: without one, the
    # engine line above is the whole story.
    speech = report["speech"]
    if binary["found"] and not speech["runtime_installed"]:
        emit("speech     unavailable: its runtime is not installed; reinstall or upgrade the SDK")
    elif binary["found"] and speech["model_path"]:
        emit(f"speech     ready: {speech['model']} at {speech['model_path']}")
    elif binary["found"]:
        emit(f"speech     ready to fetch {speech['model']} on first use, or now with")
        emit(f"           `python -m oragon download {speech['model']}`")

    state = report.get("saved_state") or {}
    if state.get("files"):
        emit(
            f"state      {_gb(state['total_bytes'])} of saved prompt state "
            f"in {state['files']} file(s)  ({state['dir']})"
        )

    capacity = report.get("capacity") or {}
    if capacity.get("available"):
        emit("capacity")
        emit(
            f"  {capacity['device']}, {capacity['decode_bandwidth_gbs']:.0f} GB/s memory "
            f"bandwidth (ridge {capacity['ridge_flops_per_byte']:.1f} FLOPs/byte)"
        )
        emit(f"  that figure {capacity['bandwidth_basis']}")
        emit(
            f"  tuned for it: prefill chunk {capacity['prefill_chunk']}, "
            f"ubatch {capacity['ubatch']}; throughput saturates around "
            f"{capacity['throughput_saturating_slots']} lane(s)"
        )
        if capacity["models"]:
            # Two questions per model, answered in one row: how fast will
            # it generate, and how much conversation is there room for. The
            # second matters as much: without it, the caller would discover
            # the context limit by running out of it.
            sampled = capacity["utilisation"] >= 1.0
            emit(
                f"  generation at {capacity['quoted_at_context']:,}-token "
                "contexts, and the context each model has room for:"
            )
            names = [row["name"] for row in capacity["models"]]
            width = max(len(name) for name in names) + 2
            for row in capacity["models"]:
                emit(
                    f"    {row['name']:<{width}}"
                    f"{_speed(row, sampled):>22}"
                    f"{_context(row):>16}"
                    + _flags(row)
                )
            # What each model's publisher recommends sampling it at: read out,
            # never applied. This engine answers at temperature 0 unless asked,
            # and that default is what makes an answer repeat, `reproducible`
            # mean something, and the answer cache able to store anything. So
            # the advice is shown and the choice is left where it belongs.
            # One line per model, not per file: the same model found in two
            # directories has one publisher and one recommendation, and saying
            # it twice reads as two different facts.
            advised, seen = [], set()
            for row in capacity["models"]:
                if not row.get("recommended_sampling"):
                    continue
                if row["name"] in seen:
                    continue
                seen.add(row["name"])
                advised.append(row)
            if advised:
                emit(
                    "  what each model's publisher recommends sampling it at "
                    "(not applied; this engine answers at temperature 0 unless you ask):"
                )
                for row in advised:
                    emit(f"    {row['name']:<{width}}{_recommended(row)}")
                silent = len({row["name"] for row in capacity["models"]}) - len(advised)
                if silent:
                    emit(
                        f"    {silent} other model(s) publish no sampling settings, "
                        "which is not the same as recommending ours"
                    )

    for shared in report["shared_engine"]["engines"]:
        state = "listening" if shared["listening"] else "not running"
        emit(f"shared     {shared['socket']}  ({state})")
        if shared["listening"]:
            if shared.get("reachable"):
                version = shared.get("engine_version") or "unknown version"
                emit(
                    f"           answering (ping {shared['ping_ms']} ms, {version}, "
                    f"model {shared.get('model') or '?'})"
                )
                if shared.get("waits"):
                    # Said in seconds and in the callers' terms: this is the
                    # figure someone weighing more lanes against their cost is
                    # actually deciding on, and it belongs where they are
                    # already looking rather than only in a metrics scrape.
                    emit(
                        f"           waiting: {shared['waited_total_s']} s total across "
                        f"{shared['waits']} request(s), {shared['waited_mean_ms']} ms mean, "
                        f"{shared['waited_longest_ms']} ms longest"
                    )
                emit(
                    f"           load: {shared.get('slots', '?')}, "
                    f"{shared.get('queued', '?')} queued"
                    + (
                        f" (limit {shared['queue_limit']})"
                        if shared.get("queue_limit") is not None
                        else ""
                    )
                    + (
                        f", {_bytes(shared['queued_bytes'])} of text waiting"
                        + (
                            f" (budget {_bytes(shared['queue_bytes_limit'])})"
                            if shared.get("queue_bytes_limit") is not None
                            else ""
                        )
                        if shared.get("queued_bytes") is not None
                        else ""
                    )
                )
            else:
                # A socket that exists but does not answer is the classic
                # wedged-or-stale state; say so instead of "listening".
                emit(f"           NOT ANSWERING: {shared.get('error', 'no response')}")
        if shared["log_tail"]:
            emit("           last log lines:")
            for line in shared["log_tail"]:
                emit(f"             {line}")

    for line in _doctor_servers.lines(report["servers"]):
        emit(line)

    lic = report["license"]
    if lic["present"]:
        if lic.get("expired"):
            # The engine cannot say whether an expired licence was a paid
            # plan's, so the line holds for both: free use needs none.
            emit("license    expired: free use needs none (chat and speech run on")
            emit("           check-ins); on a paid plan, `python -m oragon checkin` renews it")
        elif "expires_in_days" in lic:
            emit(f"license    valid, expires in {lic['expires_in_days']} days")
        elif lic.get("expires", "").startswith("unchecked"):
            emit("license    present; checked once the engine is installed")
        else:
            emit("license    present but unreadable")

    set_vars = {k: v for k, v in report["config"].items() if v is not None}
    if set_vars:
        emit("config     " + ", ".join(f"{k}={v}" for k, v in set_vars.items()))

    # The one hard failure worth an exit code: nothing to run models with,
    # and no way to fetch it on first use. With an address given, the
    # server at it is what was asked about.
    if base_url:
        return 1 if server_failed else 0
    return 0 if binary["found"] or fetchable else 1


__all__ = ["add_arguments", "collect", "run", "run_from_args"]
