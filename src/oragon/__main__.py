"""Command-line entry points: `oragon <command>` or `python -m oragon <command>`.

    try [chat|extract|rag] [--model NAME] [--tunnel]
        The guided first run: no signup, no API key. `try` (or `try
        chat`) downloads the smallest shipped model, starts the engine as
        a local server and opens an interactive chat against its
        OpenAI-compatible API; `--tunnel` runs the same chat at a public
        HTTPS URL you can open on a phone. `try extract` demonstrates
        structured output (validated JSON or a typed error, and exact
        choice decisions); `try rag` demonstrates grounded document QA
        with checkable citations and honest refusals.

    serve [model] [--expose] [--tunnel] [--host HOST] [--port PORT]
        Run the engine as a local server with an OpenAI-compatible API:
        /v1/chat/completions, /v1/embeddings and /v1/models, so any OpenAI
        client in any language can use it by pointing its base URL at
        http://HOST:PORT/v1. The model is downloaded on first use if it is
        a shipped name; Ctrl-C stops the server. `--expose` accepts
        connections from other machines on your network: it binds every
        interface. `--tunnel` goes further: a public HTTPS URL reachable
        from anywhere, via an outbound tunnel that works behind any router.
        Either way, unless --auth-token supplies a stable secret, an access
        token is generated for the run, so the API is never reachable
        without a token by accident (only --insecure does that, on purpose).

    doctor [--json] [--hash] [--base-url URL] [--model NAME]
        Print platform, memory, engine, model and config diagnostics: the
        paste that starts a useful bug report. `--hash` also computes each
        model file's SHA-256 (slow on multi-GB files, so opt-in).

    proxy [--upstream URL|auto] [--host HOST] [--port PORT] [--model NAME] [--auth-token T]
        Serve an OpenAI-compatible API on this machine (port 11500) that
        forwards to any model server, Ollama to the Anthropic API, and
        returns its replies in one shape: reasoning in one field, tool
        calls recovered from text, input that cannot fit refused with
        context_length_exceeded, busy answered with Retry-After. For tools
        that are not Python (VS Code, opencode, Continue). Binding another
        address than this machine's needs --auth-token.

    download <model> [--force]
        Pre-fetch a shipped model into the local cache, with a disk
        pre-check, a progress line and hash verification. The same fetch
        runs automatically when a shipped model is first used; with
        ORAGON_AUTO_DOWNLOAD=0 set (air-gap), this command is the only
        way models arrive. `download cuda` fetches this engine's NVIDIA
        support the same way.

    import <file.gguf | checkpoint-dir> [--name NAME] [--force]
        Bring your own model: a GGUF, or the checkpoint folder your
        training run produced (config + tokenizer + weights), converted,
        optimized and placed in the model cache; prints the name to pass
        as `model=`. Everything the shipped models get (resident
        engine, batching, streaming) works the same for imported ones.

    stats [--days N] [--json]
        What your app did lately, from the local observability store:
        requests and tokens by model and engine, latency percentiles,
        error rates, tool-call counts. Local-only data: nothing here is
        ever uploaded. ORAGON_OBSERVABILITY=0 turns recording off.

    obs clear
        Delete the local observability store. Always safe.

    signup [--server https://license.example.com]
        Open the page where you create an account and get a license key,
        and print its URL. Chat runs without a key up to a free limit; a
        paid key is for sealed models and for more than 16 lanes. Keys
        are issued only there (register, verify your email, receive the
        key); bring yours back to `activate` below.

    activate [--server https://license.example.com]   (key from $ORAGON_LICENSE_KEY, else asked)
        Store credentials and fetch this machine's first license. On a
        server or container, set $ORAGON_LICENSE_KEY instead: every
        machine that runs with it is connected, with no command per machine.

    checkin
        Renew the license now and upload the usage ledger.

    status [--json]
        This machine's free tier: chat and speech counted, free speech
        ready to use, whether a check-in is due. Reads only, offline.

    fingerprint
        Print this machine's device fingerprint, e.g. to request a license
        for it from an operator.

A module rather than a console script so it works identically however the
package was installed.
"""

import argparse
import getpass
import json
import os
import re
import subprocess
import urllib.parse
from pathlib import Path

from .local.engine import engine_shares_its_model as _engine_shares_its_model
from .local.engine import shared_engine_running
from ._logging import emit, logger as _root_logger
from ._messages import warn

# Two output channels, deliberately: `log` for what the command is *doing*
# (progress, warnings, failures: stderr, filterable), `emit` for what it
# *produced* (a path, a report, JSON: stdout, pipeable). Nothing here uses
# print, so neither channel can be corrupted by stray output.
log = _root_logger.getChild("cli")


def _show_template(args) -> int:
    """Print the chat template a model carries, and what it renders.

    Shows that this engine applies the model's *own* template rather than a
    second implementation of it. Take the template printed here, apply it to
    the same two messages in any reference implementation, and compare: the
    bytes should match.

    It is also how a mismatch gets found. A model whose template differs from
    its author's reference otherwise surfaces only as "the model got worse".
    """
    import subprocess

    from .local.download import maybe_download
    from .local.engine import _find_model, _found_binary

    binary = _found_binary()
    if binary is None:
        log.error("the engine binary is not available in this installation")
        return 1

    path = _find_model(args.model)
    if path is None:
        fetched = maybe_download(args.model)
        path = str(fetched) if fetched else None
    if path is None:
        log.error(
            "no model named %r on this machine. `python -m oragon download %s` "
            "fetches a shipped one.",
            args.model,
            args.model,
        )
        return 1

    # Results go to stdout exactly as the engine renders them, so the output
    # can be redirected into a file and diffed against a reference.
    done = subprocess.run(
        [str(binary), "--show-template", "--model", str(path)],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        log.error("%s", (done.stderr or "could not read the template").strip())
        return 1
    emit(done.stdout.rstrip("\n"))
    return 0


#: What the engine says when it will not store a model at a level it does not
#: serve that model correctly at. Released engines use these words.
_LEVEL_TURNED_AWAY = "cannot be served correctly at"


def _import_model(args) -> int:
    """Bring a caller's model into the cache; print the name to use.

    A full-precision file (F16/F32/BF16, what fine-tune exports produce)
    is optimized for local serving on the way in: the engine converts it,
    the "auto" level mirrors the shipped catalog's own choices, and the
    caller never has to learn what the levels mean. Already-optimized
    files are copied as-is. The source file is never touched.

    The conversion runs in a dedicated engine process that exits the moment
    the output is written (subprocess.run waits for it), so its memory is
    returned to the OS immediately; nothing stays resident after import.
    """
    import shutil
    import subprocess
    import tempfile

    from ._core.api_error import ApiError
    from ._doctor import _ram_bytes as _doctor_ram
    from .local import gguf, hardware
    from .local.download import _check_disk
    from .local.engine import _callable_name, _found_binary, model_cache_dir

    from .local.download import download_checkpoint, is_repo_ref

    source = Path(args.file).expanduser()
    # What this import fetches or converts goes in a folder of its own,
    # created private (0700) under an unguessable name: never a fixed name in
    # the shared temp folder, where another user could plant files first.
    work = None
    if is_repo_ref(args.file):
        # An upstream repository named directly. Fetch the *checkpoint* and
        # convert it, rather than a prebuilt model file somebody else made:
        # the conversion then carries that checkpoint's own tokenizer and chat
        # template. Everything after this point is the folder path below, so
        # there is one conversion routine, not two.
        work = Path(tempfile.mkdtemp(prefix="oragon-import-"))
        try:
            source = download_checkpoint(args.file, work / "checkpoint")
        except ApiError as exc:
            shutil.rmtree(work, ignore_errors=True)
            log.error("%s", exc.body)
            return 1
        if args.name is None:
            args.name = args.file.split("/")[-1].split(":")[0]

    converted_tmp = None
    if source.is_dir():  # a checkpoint folder, fetched above or handed in
        # A training checkpoint, straight from the fine-tune run: convert it
        # to the engine's own format first, then continue below exactly as
        # if a full-precision file had been handed in. The engine refuses,
        # naming the reason, anything it cannot convert faithfully.
        binary = _found_binary()
        if binary is None:
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)
            log.error(
                "importing a training checkpoint needs the engine, which is "
                "not available here. Export the model to GGUF elsewhere and "
                "import that file instead."
            )
            return 1
        if args.name is None:
            args.name = source.name
        if work is None:
            work = Path(tempfile.mkdtemp(prefix="oragon-import-"))
        converted_tmp = work / "converted.gguf"
        log.info(
            "%s is a training checkpoint; converting it for local serving. "
            "The checkpoint itself is not modified.",
            source.name,
        )
        result = subprocess.run(
            [str(binary), "--convert", str(source),
             "--convert-out", str(converted_tmp)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            shutil.rmtree(work, ignore_errors=True)
            lines = (result.stderr or "").strip().splitlines()
            detail = lines[-1] if lines else ""
            log.error(
                "conversion failed: %s",
                detail or "the engine could not convert this checkpoint",
            )
            return 1
        source = converted_tmp
    # What the log calls the model: the temp file's name is nobody's model.
    shown = args.name if converted_tmp is not None else None
    if not source.is_file():
        log.error("no such file or checkpoint directory: %s", source)
        return 1
    if source.suffix.lower() != ".gguf":
        log.error(
            "%s is not a .gguf file or a checkpoint directory. Export the "
            "model, or pass the folder your training run produced.",
            source.name,
        )
        return 1

    # From here on the flow is the same whether the source was a file
    # or a checkpoint we just converted; the intermediate, if any, is
    # removed on every path out.
    try:
        try:
            file_type = gguf.file_type(source)
        except gguf.NotGGUF as problem:
            log.error("%s: %s", source.name, problem)
            return 1

        precision = (
            None if file_type is None else gguf.FULL_PRECISION_FILE_TYPES.get(file_type)
        )
        base = (args.name or source.name)
        base = re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)
        directory = model_cache_dir()
        directory.mkdir(parents=True, exist_ok=True)

        optimize = precision is not None and args.quant != "none"
        engine_binary = _found_binary() if optimize else None
        if optimize and engine_binary is None:
            warn(log, "import_not_optimized",
                "%s is a full-precision (%s) model, but no engine binary is "
                "available to optimize it. Importing as-is; it will run, using "
                "several times the memory it needs to. Install the engine and "
                "re-run to optimize.",
                source.name,
                precision,
            )
            optimize = False

        if not optimize:
            destination = directory / f"{base}.gguf"
            if destination.exists() and not args.force:
                log.error("%s already exists; pass --force to replace it", destination)
                return 1
            _check_disk(directory, source.stat().st_size)
            # Copy to a .part first so an interrupted copy can never leave a
            # truncated file where a model should be (as download() does).
            partial = destination.with_suffix(destination.suffix + ".part")
            shutil.copy2(source, partial)
            partial.replace(destination)
        else:
            # Optimized output: strip the precision tag from the name (the level
            # suffix replaces it), keep the level in the filename so what the
            # file is stays readable, and resolution still finds the short name.
            stripped = re.sub(r"-(f16|f32|bf16|fp16|fp32)$", "", base, flags=re.IGNORECASE)
            from .local.download import QUANT_PRESETS

            level = QUANT_PRESETS.get(args.quant, args.quant)
            rationale = ""
            if level == "auto":
                # ~2 bytes/parameter at full precision, 4 for F32: reliable
                # enough to size the model before it exists.
                bytes_per_param = 4 if precision == "F32" else 2
                params = source.stat().st_size / bytes_per_param
                # Ask the machine rather than assume: how much memory is free
                # and how fast it is both bear on which level is worth storing.
                # Falls back to the size rule alone when nothing can be measured.
                measured = hardware.probe(engine_binary) or {}
                _, available_ram = _doctor_ram()
                basis = hardware.resolve_decode_basis(measured)
                level, rationale = hardware.recommend_level(
                    params,
                    available_ram,
                    bandwidth_gbs=basis.bandwidth_gbs,
                    utilisation=basis.utilisation,
                    # The optimized file keeps the source's shape, so the cache
                    # it will need is readable now, and the cache is what
                    # decides whether a level leaves room for a conversation.
                    geometry=gguf.read_geometry(source),
                )
            _check_disk(directory, source.stat().st_size)
            because = f": {rationale}" if rationale else ""
            log.info(
                "%s is full-precision (%s); optimizing it for local serving (%s)%s. "
                "This can take a few minutes for large models; the original file "
                "is not modified.",
                shown or source.name,
                precision,
                level,
                because,
            )
            # Some models are not served correctly at the smallest level, and
            # only the engine knows which: it turns the level away before it
            # writes anything. When the level was ours to choose, choose the
            # next one up rather than hand the caller a refusal of our pick.
            levels = [level]
            if args.quant == "auto":
                levels += hardware.levels_above(level)
            for position, level in enumerate(levels):
                destination = directory / f"{stripped}-{level}.gguf"
                if destination.exists() and not args.force:
                    log.error("%s already exists; pass --force to replace it", destination)
                    return 1
                partial = destination.with_suffix(destination.suffix + ".part")
                result = subprocess.run(
                    [str(engine_binary), "--quantize", str(source),
                     "--quant-out", str(partial), "--quant-level", level],
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0:
                    break
                lines = (result.stderr or "").strip().splitlines()
                detail = lines[-1] if lines else ""
                turned_away = _LEVEL_TURNED_AWAY in detail
                partial.unlink(missing_ok=True)
                if turned_away and position + 1 < len(levels):
                    log.info(
                        "this model does not answer correctly at %s; using %s instead",
                        level,
                        levels[position + 1],
                    )
                    continue
                if turned_away:
                    detail = (
                        f"this model does not answer correctly at {level}. Re-run "
                        "with --quant balanced or --quant accurate"
                    )
                log.error(
                    "optimization failed: %s. To import the file untouched "
                    "instead, re-run with --quant none.",
                    detail.rstrip(".") or "the engine could not convert this file",
                )
                return 1
            partial.replace(destination)
            before = source.stat().st_size / 1024**3
            after = destination.stat().st_size / 1024**3
            log.info(
                "optimized %s -> %s: %.1f GB -> %.1f GB", precision, level, before, after
            )

        name = _callable_name(destination)
        # The path is the command's result and the only thing on stdout, so
        # `MODEL=$(python -m oragon import model.gguf)` captures it cleanly; the
        # how-to-use guidance is an event and goes to the log.
        emit(str(destination))
        log.info('imported. Use it as model="%s": '
                 'client.chat.generate(model="%s", messages=[...])', name, name)
        return 0
    finally:
        if work is not None:
            # Full-precision weights are several times the file they became;
            # keeping them would quietly cost more disk than the model does.
            shutil.rmtree(work, ignore_errors=True)



def _playground_fragment(auth_token: str) -> str:
    """The `#token=...` a playground link carries, or nothing.

    Only for a token this process chose or was handed on the command line: a
    URL fragment never leaves the browser, so it is a safe place to carry the
    secret, and a link that works on arrival is the difference between a
    person poking the API and a person hunting for where to paste a token.
    """
    if not auth_token:
        return ""
    return "#token=" + urllib.parse.quote(auth_token, safe="")


def _loopback(host: str) -> bool:
    """Whether `host` is reachable only from this machine.

    Mirrors the engine's own judgement: the engine is the enforcement point,
    this is only used to decide when generating a token is a favour.
    """
    return host in ("localhost", "::1") or host.startswith("127.")


def _lan_address() -> str:
    """This machine's address on the local network, best effort.

    A UDP connect sends no packets; it only asks the OS which interface
    would route outward. Falls back to the bind address being unknown.
    """
    import socket as _socket

    try:
        probe = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            return probe.getsockname()[0]
        finally:
            probe.close()
    except OSError:
        return "<this machine's address>"


def _usable_port(host: str, port: int) -> int:
    """`port`, unless it is one below 1024 this user may not open.

    Such a port is almost always a typo (`808` for `8080`) and can never
    work without administrator rights, so `serve` moves to 8080 (or a free
    port) and says so, as the engine itself does. Decided here as well so the
    URLs this command prints are the ones actually served. Any other failure,
    a taken port above all, is left for the engine to refuse with its remedy:
    a client may be configured for exactly that port.
    """
    import socket

    from ._quickstart import _free_port

    if port >= 1024:
        return port
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, port))
        return port
    except PermissionError:
        chosen = _free_port(8080, host)
    except OSError:
        return port
    warn(log, "port_moved", "port %d needs administrator rights; serving on port %d instead", port, chosen)
    return chosen


def _serve_command(binary, model, args) -> list:
    """The engine argv `serve` runs, separated so a test can read it.

    `--listen` (the native socket) rides along with `--listen-http` on
    purpose: both surfaces share the one loaded model, so `oragon` clients
    on this machine attach to the same server the HTTP clients use instead
    of loading a second copy. Only where the engine has it, though: not every
    build does (see `_engine_shares_its_model`).

    No `--license`: the engine resolves this machine's licence itself, so
    what it enforces does not depend on what this function chose to append.
    The flag still exists for an operator naming a licence by hand.
    """
    listen = _engine_shares_its_model(str(binary))
    if listen and shared_engine_running(str(model)):
        # Found testing as a user: an app already runs the shared engine for
        # this model, and a second engine on its socket refused to start.
        log.info("a shared engine for %s already serves the apps on this machine; "
                 "this server answers over HTTP with its own copy of the model", model)
        listen = False
    command = [
        str(binary),
        *(["--listen"] if listen else []),
        "--listen-http",
        f"{args.host}:{args.port}",
        "--ctx",
        str(args.ctx),
        "--model",
        str(model),
    ]
    if args.slots is not None:
        command += ["--slots", str(args.slots)]
    if getattr(args, "kv_pool", None) is not None and not getattr(args, "gpu", None):
        command += ["--kv-pool", str(args.kv_pool)]
    if getattr(args, "ubatch", None) is not None and not getattr(args, "gpu", None):
        command += ["--ubatch", str(args.ubatch)]
    if getattr(args, "remember_prompt", False):
        command.append("--remember-prompt")
    if getattr(args, "cache", "off") != "off":
        # Above the model, so it works the same whether the answer would have
        # come from this process or from a GPU model server behind it.
        command += ["--cache", str(args.cache)]
        if getattr(args, "cache_entries", None) is not None:
            command += ["--cache-entries", str(args.cache_entries)]
        if getattr(args, "cache_memory", None) is not None:
            command += ["--cache-memory", str(args.cache_memory)]
        if getattr(args, "cache_ttl", None) is not None:
            command += ["--cache-ttl", str(args.cache_ttl)]
    if getattr(args, "profile", "default") == "memory" and not getattr(args, "gpu", None):
        # The lever for more lanes per gigabyte on a CPU:
        # a q8_0 cache is half the memory per token at near-identical
        # quality, and it needs flash attention. A precision change, so it
        # is never the default and is said out loud.
        command += ["--kv-type", "q8_0", "--flash-attn", "on"]
        log.info("profile memory: a half-precision cache: half the cache memory per "
                 "token; a precision setting, record it beside any score")
    gpu = getattr(args, "gpu", None)
    if gpu:
        import sys as _sys

        # The GPU backend, ready for a server in one flag: the engine starts
        # and owns the model server from this interpreter's environment,
        # replaces it if it dies, tunes it to the card, and lowers admission
        # while it preempts. Every product guarantee stays in the engine.
        command += ["--gpu-server", gpu]
        if gpu == "auto":
            command += ["--gpu-server-python", _sys.executable, "--gpu-server-restart", "3"]
            profile = getattr(args, "gpu_profile", None) or "auto"
            command += ["--gpu-profile", profile]
    # No `--auth-token` here: the token reaches the engine through its
    # environment (`_engine_env`), because argv is readable by every user on
    # the machine (`ps`) and ends up in debug logs.
    if getattr(args, "auth_keys", None):
        # A path, not a secret: the keys stay in the file.
        command += ["--auth-keys", os.path.expanduser(str(args.auth_keys))]
    if args.insecure:
        command.append("--insecure")
    return command


def _engine_env(auth_token, base=None) -> dict:
    """The engine's environment: `base` (else ours), plus the access token when
    there is one.

    The engine reads `ORAGON_AUTH_TOKEN` when no `--auth-token` flag is
    given, and the environment of a process is readable only by its owner,
    unlike its command line.
    """
    env = dict(base if base is not None else os.environ)
    if auth_token:
        env["ORAGON_AUTH_TOKEN"] = auth_token
    return env


def _update(args) -> int:
    """Install the newest engine now, for the next start; with `--check`, only
    say whether there is one."""
    from . import _consent
    from ._core.api_error import ApiError
    from .local import engine_updates
    from .local.download import asked_by_user
    from .local.engine import _resolve_binary

    try:
        _consent.require()
        with asked_by_user():
            engine = _resolve_binary()
            running = engine_updates.version_of(engine)
            newest = engine_updates.newest(engine)
            if newest is None:
                emit(f"engine {running} is the newest for this SDK")
                return 0
            if args.check:
                emit(f"engine {newest} is available; this machine runs {running}. "
                     f"To install it: {engine_updates.COMMAND}")
                return 0
            engine_updates.install(engine, newest)
    except (ApiError, FileNotFoundError, engine_updates.UpdatesOffError, OSError) as exc:
        log.error("%s", getattr(exc, "body", None) or exc)
        return 1
    emit(f"engine {newest} is installed. It runs from the next time your program starts.")
    return 0


class _UpdateDidNotStart(Exception):
    """The updated engine at `engine` stopped before it served anything."""

    def __init__(self, engine) -> None:
        super().__init__(str(engine))
        self.engine = engine


def _serve(args) -> int:
    """`_serve_once`, and when an updated engine does not come up, again with
    the engine before it."""
    from .local import engine_updates

    failed = []
    while True:
        try:
            code = _serve_once(args)
        except _UpdateDidNotStart as problem:
            failed.append(problem.engine)
            continue
        if code:
            for engine in failed:
                engine_updates.forgive(engine)
        return code


def _serve_once(args) -> int:
    """Run the engine as a foreground server with an OpenAI-compatible API.

    This is the one command a user should have to learn to get endpoints:
    it locates the engine binary, resolves the model (downloading a shipped
    name that is not on disk yet), prices the load against available memory,
    sorts out a license for sealed models, and then runs the engine in the
    foreground until Ctrl-C: everything the raw binary would make the user
    do by hand.
    """
    import os
    import secrets
    import subprocess

    from ._core.api_error import ApiError
    from .config import config
    from .local.download import maybe_download
    from .local.engine import (
        BANNER_MARK,
        DEFAULT_MODEL,
        _find_model,
        _preflight_memory,
        _crashed,
        _engine_to_start,
        prove_update,
    )
    from .local import engine_updates

    # A tunnel this machine may not open is said first, before the engine
    # or a model is looked for, let alone fetched.
    if args.tunnel:
        from .local.tunnel import SWITCHED_OFF, tunnels_allowed

        if not tunnels_allowed():
            log.error("%s", SWITCHED_OFF)
            return 1

    from . import _consent

    try:
        _consent.require()
    except ApiError as exc:
        log.error("%s", exc.body)
        return 1

    try:
        binary = _engine_to_start()
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    if args.expose and _loopback(args.host):
        args.host = "0.0.0.0"
    args.port = _usable_port(args.host, args.port)

    # Leaving this machine without a token would be refused by the engine
    # (and rightly so). Rather than bounce the user between flags, generate a
    # token for this run, so reachable and secured are one gesture. A tunnel
    # counts as leaving even though the bind stays loopback: the public URL
    # is the reachability. An explicit --auth-token, $ORAGON_AUTH_TOKEN, or
    # --insecure each remain their own deliberate choice and are left alone.
    if args.tunnel and args.insecure:
        log.error("--tunnel makes this API public on the internet; it always needs a token, "
                  "so it cannot be combined with --insecure")
        return 2
    reachable_beyond_this_machine = not _loopback(args.host) or args.tunnel
    if (
        reachable_beyond_this_machine
        and not args.auth_token
        and not getattr(args, "auth_keys", None)
        and not os.environ.get("ORAGON_AUTH_TOKEN")
        and not args.insecure
    ):
        args.auth_token = secrets.token_hex(24)
        # The token is a result, shown once on stdout; the log (which may be
        # collected and kept) says only that one was made.
        warn(log, "access_token_generated",
            "this API will be reachable by other machines; generated an "
            "access token for this run (shown below). Clients send it as "
            '"Authorization: Bearer <token>"; in OpenAI clients it is the '
            "API key. Pass --auth-token to use a stable token instead."
        )
        emit(f"access token: {args.auth_token}")
    if not _loopback(args.host):
        log.info(
            "other machines on your network reach this API at http://%s:%s/v1",
            _lan_address(),
            args.port,
        )
    # The engine also serves a browser playground at its root: the page a
    # person opens to poke the API before writing a client for it. Announced
    # as an intention: the engine confirms the URL itself once the port is
    # actually bound, and a bind failure arrives as its own ERROR, so this
    # line must not read as that confirmation.
    playground_host = _lan_address() if not _loopback(args.host) else "127.0.0.1"
    # A loopback address names whichever machine the browser is running on, so
    # this link reaches nothing from anywhere else. That is the normal case for
    # --tunnel, which is asked for precisely because the server is somewhere
    # the person is not. Saying so costs one clause and saves them trying it;
    # the public link arrives seconds later and is the one to open.
    log.info(
        "browser playground (once the model loads): http://%s:%s/%s",
        playground_host,
        args.port,
        ": reachable only from the machine the server runs on; a public link "
        "follows once the tunnel is up"
        if args.tunnel and _loopback(args.host)
        else "",
    )
    # A link that carries the token is a result, not a log line.
    if args.auth_token:
        emit(
            f"playground: http://{playground_host}:{args.port}/"
            f"{_playground_fragment(args.auth_token)}"
        )

    # The tunnel helper is resolved before the model loads: a machine that
    # cannot get one should hear that in a second, not after gigabytes.
    tunnel_binary = None
    if args.tunnel:
        from .local.tunnel import TunnelError, ensure_cloudflared

        try:
            tunnel_binary = ensure_cloudflared()
        except TunnelError as problem:
            log.error("%s", problem)
            return 1

    name = args.model or config.model or DEFAULT_MODEL
    try:
        if getattr(args, "gpu", None):
            # The weights live on the card, named the way a model server
            # names them; nothing here is downloaded or measured against
            # this machine's memory. A sealed checkpoint directory is gated
            # by the engine like a sealed file; this only keeps the licence
            # fresh so an activated deployment keeps metering.
            from .local.download import gpu_server_repo
            from .local.engine import _is_sealed_artifact, _refresh_licence

            resolved = name if _is_sealed_artifact(str(name)) else gpu_server_repo(name)
            if _is_sealed_artifact(str(name)):
                from ._licensing import ensure_licensed

                ensure_licensed(str(name))
            else:
                _refresh_licence()
        else:
            found = _find_model(name) or maybe_download(name)
            resolved = str(found) if found else None
            _preflight_memory(
                resolved,
                args.ctx,
                slots=args.slots if args.slots is not None else 4,
            )
            # Sealed models are refused by the engine either way. Asking here
            # too, before the process exists, buys the message: a licence
            # problem raised in Python can say how to fix it, where the same
            # problem at engine startup is just a dead process with a log.
            if resolved and resolved.endswith(".agm"):
                from ._licensing import ensure_licensed

                ensure_licensed(resolved)
            else:
                from .local.engine import _refresh_licence

                _refresh_licence()
        # Again: a new key's licence, fetched just now, may be a paid plan's.
        _consent.require()
    except ApiError as exc:
        log.error("%s", exc.body)
        return 1

    # SIGTERM (a service manager, pkill) must run the cleanup at the bottom
    # of this function; without a handler the process dies mid-`finally`-less
    # and the engine and tunnel children outlive the command that owns them.
    import signal

    def _terminate(*_) -> None:
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _terminate)

    if not getattr(args, "gpu", None):
        prove_update(Path(binary), resolved, n_ctx=args.ctx)
        if engine_updates.unusable(Path(binary)):
            binary = _engine_to_start()
    command = _serve_command(binary, resolved or name, args)
    log.debug("starting engine: %s", " ".join(command))
    from .local.cuda import env_for

    proc = subprocess.Popen(
        command,
        # NVIDIA support's library paths where a card needs them, and the
        # access token.
        env=_engine_env(args.auth_token, env_for(command)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    # The free tier's check-in, as every SDK engine start does: once now if
    # needed, then weekly while the server runs.

    from . import _checkin

    _checkin.on_engine_start(Path(binary), chat="--no-chat-model" not in command)

    # The tunnel comes up while the model loads: both take seconds, and
    # neither needs the other to start. If the tunnel cannot be established,
    # the server stops: it was asked for a public URL, and quietly serving
    # loopback instead would leave the user believing they are published.
    tunnel_proc = None
    if tunnel_binary is not None:
        from .local.tunnel import TunnelError, open_tunnel

        try:
            tunnel_proc, public_url = open_tunnel(tunnel_binary, args.port)
        except TunnelError as problem:
            log.error("%s", problem)
            proc.terminate()
            proc.wait()
            return 1
        log.info(
            "public URL (anyone on the internet, token required): %s/v1; "
            "use it as the base URL; the token above is the API key. The "
            "URL changes each run; it lives as long as this server does.",
            public_url,
        )
        # Said separately because it is a different URL for a different
        # audience: the line above is what a client is configured with, and
        # opening *that* in a browser only reaches a token-gated route. The
        # page lives at the root, and this is the link to send someone.
        log.info("browser playground at that URL: %s/", public_url)
        if args.auth_token:
            emit(f"public playground: {public_url}/{_playground_fragment(args.auth_token)}")

    # The engine's status lines (the ready line naming the URL, license
    # renewals, shutdown notes) are the useful output of a foreground
    # server. They are relayed through the log; the engine has already
    # cleaned them.
    engine_log = _root_logger.getChild("engine")
    spoke = False  # the engine served its API, or said itself why it does not

    def relay() -> None:
        nonlocal spoke
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if not line:
                continue
            if line.startswith(BANNER_MARK):
                emit(line)  # the start-up banner, shown as a block
                continue
            # The engine's own severity survives the relay: its fatal lines
            # ("Error: could not bind …") must not dress as progress. The
            # engine marks them itself; everything else is status.
            spoke = spoke or line.startswith("Error") or "API on http" in line
            if line.startswith("Error"):
                engine_log.error("%s", line)
            else:
                engine_log.info("%s", line)

    try:
        relay()
        code = proc.wait()
        if not spoke and (code > 0 or _crashed(code)) and engine_updates.set_aside(Path(binary)):
            raise _UpdateDidNotStart(Path(binary))
        return code
    except KeyboardInterrupt:
        # Ctrl-C reached the engine too (same process group): it stops taking
        # new work, finishes what is running, and exits; keep relaying its
        # shutdown notes until it does. A second Ctrl-C stops it immediately.
        try:
            relay()
            proc.wait()
        except KeyboardInterrupt:
            proc.kill()
            proc.wait()
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        if tunnel_proc is not None:
            tunnel_proc.terminate()
            tunnel_proc.wait()


def _key_to_activate(given: "str | None") -> str:
    """The key `activate` stores: the one given, else $ORAGON_LICENSE_KEY,
    else asked for without showing it. One typed on the command line is kept
    by the shell's history and shown to other users by the process list."""
    if given:
        warn(log, "key_on_command_line", "a key on the command line stays in your shell history; "
                    "leave it out next time and it is asked for")
        return given.strip()
    return os.environ.get("ORAGON_LICENSE_KEY", "").strip() or getpass.getpass("Oragon licence key: ").strip()


def _signup_page() -> str:
    """Where to make an account: the sign-up page the engine reports,
    checking in once if it knows none yet; else the license server's own
    sign-up page. Never a fixed address in the SDK, so the server can move it."""
    from . import _checkin, _licensing
    from .local.engine import _resolve_binary

    try:
        binary = _resolve_binary()
        url = _checkin.status(binary).get("signup_url")
        if not url and _checkin.check_in(binary, now_please=True):
            url = _checkin.status(binary).get("signup_url")
    except Exception as exc:  # no engine here, or no status: the server's page stands
        log.debug("could not read the sign-up page from the engine: %s", exc)
        url = None
    return url if isinstance(url, str) and url else f"{_licensing.ORAGON_SERVER}/signup"


def main() -> int:
    # CLI users see SDK activity (download progress, license renewal) through
    # the logger, not print. INFO here; ORAGON_DEBUG=1 already went deeper at
    # import and is left alone. Command *results* still go to stdout so they
    # remain shell-captureable.
    import logging

    from ._logging import enable_debug

    if logging.getLogger("oragon").level == logging.NOTSET:
        enable_debug(logging.INFO)
    from . import _messages

    _messages.start()

    from ._version import __version__, _installed_version

    parser = argparse.ArgumentParser(prog="python -m oragon")
    # The version `doctor` reports first, so the two never disagree.
    parser.add_argument(
        "--version", action="version", version=f"oragon {_installed_version() or __version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    guided = commands.add_parser(
        "try", help="guided first run: chat with a local model, no signup"
    )
    guided.add_argument(
        "scenario",
        nargs="?",
        default="chat",
        choices=["chat", "extract", "rag"],
        help="what to demonstrate (default: chat)",
    )
    guided.add_argument(
        "--model", help="model name or GGUF path (default: per scenario)"
    )
    guided.add_argument(
        "--tunnel",
        action="store_true",
        help="chat only: publish the API at a public HTTPS URL for this run",
    )
    guided.add_argument(
        "--port", type=int, default=8080,
        help="chat only: port to bind (default: 8080, or a free one)",
    )
    guided.add_argument("--context", "--ctx", dest="ctx", type=int, default=4096, help=argparse.SUPPRESS)

    serve = commands.add_parser(
        "serve", help="run the engine as a server with an OpenAI-compatible API"
    )
    serve.add_argument(
        "model", nargs="?", help="model name or GGUF path (default: the SDK's default model)"
    )
    serve.add_argument(
        "--expose",
        action="store_true",
        help="accept connections from other machines (binds 0.0.0.0 and "
        "generates an access token for this run unless --auth-token is given)",
    )
    serve.add_argument(
        "--tunnel",
        action="store_true",
        help="publish the API at a public URL through an outbound tunnel; "
        "works behind any router, no setup; an access token is generated "
        "unless --auth-token is given",
    )
    serve.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8080, help="port to bind (default: 8080)")
    serve.add_argument(
        "--gpu",
        metavar="AUTO|HOST:PORT",
        help="serve from a GPU model server: 'auto' starts one on this machine "
        "(pip install \"oragon[gpu]\" first), or the address of one already running",
    )
    serve.add_argument(
        "--gpu-profile",
        choices=["auto", "small", "balanced", "throughput", "off"],
        default="auto",
        help="tuning profile for a model server started with --gpu auto (default: auto, by the card)",
    )
    serve.add_argument(
        "--profile",
        choices=["default", "memory"],
        default="default",
        help="CPU/standard engine profile: 'memory' halves the cache's memory per token "
        "(a half-precision cache) so more lanes fit the same RAM; a precision "
        "setting, so it is opt-in and printed at start",
    )
    serve.add_argument("--context", dest="ctx", type=int, default=4096, metavar="TOKENS", help="context size in tokens")
    serve.add_argument("--ctx", dest="ctx", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    serve.add_argument(
        "--ubatch",
        type=int,
        default=None,
        metavar="TOKENS",
        help="prompt micro-batch size (default: tuned to this machine for speed). Smaller "
        "uses less memory for work buffers at some prefill speed; changes no answers",
    )
    serve.add_argument(
        "--remember-prompt",
        action="store_true",
        help="save the long instructions and tools a program such as a coding agent sends "
        "every time, and load them at the next start, so the first answer after a restart "
        "does not wait for them to be read again. Writes to disk (up to 4 GB with other saved "
        "state); what users write is never saved this way",
    )
    serve.add_argument(
        "--shared-cache",
        dest="kv_pool",
        default=None,
        metavar="TOKENS|auto",
        help="size of the cache all lanes share, in tokens, or 'auto' to size it from this machine's "
        "free memory (default: context × lanes). Lanes sharing a prompt prefix share its cells, so a "
        "smaller cache fits the same lanes in less memory; requests that do not fit wait instead "
        "of failing",
    )
    serve.add_argument("--kv-pool", dest="kv_pool", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    serve.add_argument(
        "--lanes",
        dest="slots",
        type=int,
        metavar="N",
        help="requests generated at once (default: sized from this machine and your plan); "
        "up to 16 lanes free, more than 16 needs a paid plan",
    )
    serve.add_argument("--slots", dest="slots", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    serve.add_argument(
        "--cache",
        choices=["off", "auto", "measure"],
        default="off",
        help="'auto' answers a question this server has already answered, without "
        "generating it again. It serves only a certain match; anything less is generated "
        "as usual, so an uncertain question costs nothing but the lookup. Only requests "
        "that answer the same way twice are stored (temperature 0, or a seed with "
        "reproducible on) and never with tools. 'measure' answers everything with the "
        "model, exactly as 'off' does, and reports how many requests a cache would have "
        "answered instead: your own saving on your own traffic, with no prompt or "
        "answer stored anywhere. Off by default",
    )
    serve.add_argument(
        "--cache-entries",
        type=int,
        default=None,
        metavar="N",
        help="answers to keep with --cache auto (default 2048); the oldest goes when full",
    )
    serve.add_argument(
        "--cache-memory",
        type=int,
        default=None,
        metavar="MB",
        help="memory the stored answers may take (default 128). Applies with --cache-entries, "
        "and whichever is reached first drops the oldest; a count of answers is not a "
        "bound on memory",
    )
    serve.add_argument(
        "--cache-ttl",
        type=int,
        default=None,
        metavar="SECONDS",
        help="how long a stored answer may be served (default 900). A cached answer can "
        "only go wrong by going out of date, so this is the dial that governs it",
    )
    serve.add_argument(
        "--auth-token",
        help="shared secret clients must present; required to bind beyond "
        "loopback (falls back to $ORAGON_AUTH_TOKEN)",
    )
    serve.add_argument(
        "--auth-keys",
        metavar="FILE",
        help="a JSON file of keys, one per application: "
        '{"keys": [{"key": ..., "tenant": ..., "max_inflight": 2, "requests_per_minute": 120}]}. '
        "Each key lets one tenant in, with its own limits, and names it in usage",
    )
    serve.add_argument(
        "--insecure",
        action="store_true",
        help="allow binding a network address with no auth token",
    )

    doctor = commands.add_parser("doctor", help="print environment diagnostics")
    doctor.add_argument("--json", action="store_true", help="machine-readable output")
    doctor.add_argument(
        "--hash", action="store_true", help="also SHA-256 every model file (slow)"
    )
    from . import _doctor as _doc

    _doc.add_arguments(doctor)

    fetch = commands.add_parser("download", help="fetch a shipped model, the engine or NVIDIA support")
    fetch.add_argument("model", help="a model name, `engine` or `cuda`")
    fetch.add_argument("--force", action="store_true", help="re-download even if present")

    update = commands.add_parser("update", help="install the newest engine that works with this SDK")
    update.add_argument("--check", action="store_true", help="only say whether there is one")

    imp = commands.add_parser("import", help="bring your own model into the cache")
    imp.add_argument("file", help="a .gguf file, or a training-checkpoint folder")
    imp.add_argument("--name", help="cache filename to store it under (default: as-is)")
    imp.add_argument("--force", action="store_true", help="overwrite an existing file")
    imp.add_argument(
        "--quant",
        default="auto",
        choices=["auto", "compact", "balanced", "accurate", "none", "q4_k_m", "q5_k_m", "q8_0"],
        metavar="{auto,compact,balanced,accurate,none}",
        help="size of a full-precision model once imported: compact (smallest), balanced, or "
        "accurate (largest, closest to the original); default auto, the engine picks; none "
        "imports the file untouched",
    )

    template = commands.add_parser(
        "template",
        help="show the chat template a model carries, and what it renders",
    )
    template.add_argument("model", help="a shipped name, or a path to a .gguf")

    stats = commands.add_parser("stats", help="summarize recent requests (local data)")
    stats.add_argument("--days", type=float, default=7.0, help="window in days (default 7)")
    stats.add_argument("--json", action="store_true", help="machine-readable output")

    obs = commands.add_parser("obs", help="manage the local observability store")
    obs.add_argument("action", choices=["clear"])

    signup = commands.add_parser("signup", help="open the page that issues a license key")
    signup.add_argument(
        "--server",
        help="the license server you were given; its signup page is opened",
    )

    activate = commands.add_parser("activate", help="store credentials and fetch a license")
    activate.add_argument("license_key", nargs="?", default=None,
                          help="leave it out: it is read from $ORAGON_LICENSE_KEY, else asked for, "
                               "so it stays out of your shell history and the process list")
    activate.add_argument("--server", default=None,
                          help="the licence server (default: $ORAGON_LICENSE_SERVER, else Oragon Labs)")

    commands.add_parser("checkin", help="renew the license and upload usage now")

    audit = commands.add_parser(
        "audit", help="export this machine's usage records for an audit system"
    )
    audit_actions = audit.add_subparsers(dest="audit_action", required=True)
    export = audit_actions.add_parser(
        "export", help="write the usage ledger as JSON lines or CEF events"
    )
    export.add_argument(
        "--format", choices=["jsonl", "cef"], default="jsonl", help="output format (default jsonl)"
    )
    export.add_argument("--out", help="file to write; default is stdout")
    export.add_argument(
        "--since", type=float, default=None, help="only records from the last N days"
    )
    models = commands.add_parser("models", help="list Oragon's models and the open models")
    models.add_argument("--json", action="store_true", help="print the catalogue as JSON")
    commands.add_parser("fingerprint", help="print this machine's device fingerprint")
    status = commands.add_parser("status", help="this machine's free tier: chat counted, speech left")
    status.add_argument("--json", action="store_true", help="print the engine's status as JSON")
    from . import _bench, _eval, _proxy

    _bench.add_parser(commands)
    _eval.add_parser(commands)
    _proxy.add_parser(commands)

    args = parser.parse_args()

    if args.command in ("bench", "eval", "proxy"):
        return args.handler(args)

    if args.command == "try":
        from . import _quickstart

        return _quickstart.run(args)

    if args.command == "serve":
        return _serve(args)

    if args.command == "doctor":
        from . import _doctor

        return _doctor.run_from_args(args)

    if args.command == "update":
        return _update(args)

    if args.command == "download":
        from ._core.api_error import ApiError
        from .local.download import asked_by_user, catalogue, download, download_speech, is_repo_ref

        # The user's own ask: ORAGON_AUTO_DOWNLOAD=0 stops only what the SDK does by itself.
        with asked_by_user():
            try:
                if args.model == "engine":
                    # This release's engine: what first use fetches by itself,
                    # fetched ahead of time (an image build, a machine going
                    # offline). Ignores ORAGON_AUTO_DOWNLOAD: this is the ask.
                    from .local import engine_fetch

                    emit(str(engine_fetch.fetch_for_machine(force=args.force)))
                    return 0
                if args.model == "cuda":
                    # This engine's NVIDIA support: what first use fetches by
                    # itself, fetched ahead of time (an image build, a machine
                    # going offline).
                    from .local import cuda
                    from .local.engine import _found_binary

                    binary = _found_binary()
                    if binary is None:
                        log.error("no engine found to fetch NVIDIA support for")
                        return 1
                    emit(str(cuda.fetch(binary, force=args.force)))
                    return 0
                # An open model (in the catalogue, or named by repository) comes
                # from its publisher; any other name is one of Oragon's sealed
                # models, which the download service hands out. One command.
                fetch_model = download if args.model in catalogue() or is_repo_ref(args.model) else download_speech
                path = fetch_model(args.model, force=args.force)
            except ApiError as exc:
                log.error("%s", exc.body)
                return 1
            # The path alone on stdout, so a shell can capture it.
            emit(str(path))
            return 0

    if args.command == "import":
        from .local.download import asked_by_user

        with asked_by_user():  # the user's own ask, not stopped by ORAGON_AUTO_DOWNLOAD=0
            return _import_model(args)

    if args.command == "template":
        return _show_template(args)

    if args.command == "stats":
        import json as _json

        from . import _observability

        data = _observability.summary(days=args.days)
        if args.json:
            emit(_json.dumps(data, indent=2))
            return 0
        _observability.emit_summary(data)
        return 0

    if args.command == "obs":
        from . import _observability

        if _observability.clear():
            log.info("observability store deleted")
        else:
            log.info("no observability store to delete")
        return 0

    from . import _licensing

    if args.command == "fingerprint":
        emit(_licensing.device_fingerprint())
        return 0

    if args.command == "models":
        from .local.download import asked_by_user, describe_catalogue, full_catalogue

        with asked_by_user():  # the user asked for the list: not stopped by ORAGON_AUTO_DOWNLOAD=0
            listed = full_catalogue()
            if args.json:
                emit(json.dumps({"oragon": {name: m._asdict() for name, m in listed.oragon.items()},
                                 "open": {name: {**e.source._asdict(), "gpu_repo": e.gpu_repo, "sampling": e.sampling}
                                          for name, e in listed.open.items()}}))
            else:
                for line in describe_catalogue(listed):
                    emit(line)
            return 0 if listed.oragon or listed.open else 1

    if args.command == "status":
        from . import _checkin
        from .local.engine import _resolve_binary

        try:
            state = _checkin.status(_resolve_binary())
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            log.error("could not read this machine's status: %s", exc)
            return 1
        if args.json:
            emit(json.dumps(state))
        else:
            for line in _checkin.describe_status(state):
                emit(line)
        return 0

    if args.command == "signup":
        # This command issues nothing: keys come only from the account page,
        # where an email is verified before a key is mailed. The SDK's job
        # here is to know the URL and to say what is actually needed, which
        # for most people is nothing.
        import webbrowser

        server = args.server or os.environ.get("ORAGON_LICENSE_SERVER")
        page = f"{server.rstrip('/')}/signup" if server else _signup_page()
        # The URL is what the command produced, alone on stdout, so it can
        # be piped or opened by hand when no browser exists.
        emit(page)
        log.info(
            "chat is free on a computer without an account up to a limit "
            "(`python -m oragon status` shows what is left), then unlimited "
            "once it is connected to a free one. A paid key "
            "is for sealed models and for more than 16 lanes."
        )
        log.info("create an account and verify your email there; the key is "
                 "shown once and emailed to you.")
        log.info(
            "then store it on this machine:  python -m oragon activate "
            "--server %s  (it asks for the key)",
            server or "<your server URL>",
        )
        try:
            webbrowser.open(page)
        except Exception:  # headless, no browser, no DISPLAY: the URL stands
            pass
        return 0

    if args.command == "activate":
        import time

        from .local.errors import ModelLicenseError

        # An account that agreed to the usage counts agrees for this computer
        # too, so say what they are before its key is given.
        from . import _consent

        log.info("%s", _consent.said())
        key = _key_to_activate(args.license_key)
        if not key:
            log.error("not activated: no licence key given")
            return 2
        try:
            # Same order as everywhere a key is used: --server, then
            # $ORAGON_LICENSE_SERVER, then the Oragon server.
            server = args.server or os.environ.get("ORAGON_LICENSE_SERVER") or _licensing.ORAGON_SERVER
            path = _licensing.activate(key, server)
        except ModelLicenseError as exc:
            log.error("not activated: %s", exc.body)
            log.error("nothing on this computer changed; check the key, or "
                      "rotate it on the Devices page of your dashboard and "
                      "activate with the new one")
            return 1
        if path is None:
            log.error("not activated: the license server issued no license")
            return 1
        expiry = _licensing.license_expiry(path)
        until = time.strftime("%d %b %Y", time.gmtime(expiry)) if expiry else "unknown"
        log.info("activated: this computer is connected to your account. "
                 "Its license is valid until %s and renews itself; it is "
                 "kept at %s", until, path)
        if not _consent.account_agrees():
            from .local.errors import CheckinConsentError

            # Asked here, once for the account, rather than at the first start.
            try:
                _consent.require()
            except CheckinConsentError as exc:
                log.warning("one step left: %s", exc.body)
        # Tell the free tier too, now: a computer that had used its chat
        # without an account learns it is connected, and chats at once.
        from . import _checkin
        from .local.engine import _resolve_binary

        try:
            _checkin.check_in(_resolve_binary(), now_please=True)
        except (OSError, RuntimeError, ValueError):
            pass  # the weekly check-in carries it; never fail an activation on it
        return 0

    if args.command == "audit":
        from . import _audit

        return _audit.export(fmt=args.format, out=args.out, since_days=args.since)

    if args.command == "checkin":
        path = _licensing.check_in(force=True)
        if path is None:
            log.error("no credentials; run activate first")
            return 1
        log.info("renewed: %s", path)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
