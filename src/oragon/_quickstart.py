"""The guided first run: `python -m oragon try [chat|extract|rag]`.

One command from a fresh install to a first streamed answer, with no
account and no API key. Three scenarios, each demonstrating a claim the
README makes, live on the user's own machine:

- `chat` (the default): starts the engine as a local server and opens an
  interactive chat against its OpenAI-compatible API. That is the reveal
  at the end: the whole conversation was an API any OpenAI client can
  already call. `--tunnel` runs the same thing at a public HTTPS URL.
- `extract`: structured output: validated JSON matching a schema, or a
  typed error; and a choice decision that is parsed, never fuzzy-coerced.
- `rag`: grounded document QA: cited answers with openable spans, and a
  refusal when the document does not answer.

Everything here rides the same code paths real applications use; the
scenarios contain no special-casing, so what the user sees is what they
would ship.
"""

import json
import sys
import typing
from pathlib import Path

from ._logging import emit, logger as _root_logger

log = _root_logger.getChild("try")

# The chat default is the smallest generation model shipped: the fastest
# path from `pip install` to a first token. A trial that starts with a 5 GB
# download loses the person before the download ends. The exit notes name
# the bigger models.
CHAT_MODEL = "qwen2.5-0.5b"
# The same model as chat, deliberately: the person who just ran `try` has
# it on disk, and the second scenario should cost zero new bytes. It also
# handles this scenario's nested schema reliably at temperature 0.
EXTRACT_MODEL = "qwen2.5-0.5b"
# Grounded QA needs a model strong enough to say "the sources don't answer
# this"; the 0.5B model tends to answer anyway.
RAG_MODEL = "qwen2.5-1.5b"


def _stream_write(text: str) -> None:
    # Streamed tokens are command *output* mid-line; emit() with its
    # newline would break words apart, so this writes the same stdout
    # channel emit() uses, without the line framing.
    sys.stdout.write(text)
    sys.stdout.flush()


def _free_port(preferred: int, host: str = "127.0.0.1") -> int:
    """`preferred` if it is free, else one the OS hands out.

    A first-run command must not die with "address already in use" because
    something else sat on 8080; a person running `try` has expressed no
    opinion about ports.
    """
    import socket

    for candidate in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((host, candidate))
                return probe.getsockname()[1]
        except OSError:
            continue
    return preferred


def _wait_ready(
    base_url: str,
    headers: typing.Dict[str, str],
    proc,
    recent: typing.Deque[str],
    timeout_s: float = 300.0,
) -> bool:
    """Poll the server until it answers, the process dies, or time runs out."""
    import time

    import httpx

    log.info("loading the model (first time on a machine takes the longest)...")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            for line in recent:
                log.error("engine: %s", line)
            log.error(
                "the engine stopped during startup. Run `python -m oragon doctor` "
                "for diagnostics, or re-run with ORAGON_DEBUG=1 for the full log."
            )
            return False
        try:
            reply = httpx.get(f"{base_url}/v1/models", headers=headers, timeout=2.0)
            if reply.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    log.error("the engine did not become ready in %.0f seconds", timeout_s)
    return False


def _chat_round(
    client, base_url: str, headers: typing.Dict[str, str], payload: dict
) -> typing.Optional[str]:
    """One streamed completion; returns the reply text, or None on failure."""
    import httpx

    reply_parts: typing.List[str] = []
    try:
        with client.stream(
            "POST", f"{base_url}/v1/chat/completions", json=payload,
            headers=headers, timeout=httpx.Timeout(300.0, connect=10.0),
        ) as response:
            if response.status_code != 200:
                response.read()
                log.error("the engine declined this request: %s", response.text)
                return None
            _stream_write("oragon> ")
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                choices = event.get("choices") or []
                if not choices:
                    continue
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    # Some models open with blank lines; the transcript
                    # starts at the first visible character.
                    if not reply_parts:
                        piece = piece.lstrip("\n")
                        if not piece:
                            continue
                    reply_parts.append(piece)
                    _stream_write(piece)
            _stream_write("\n")
    except httpx.HTTPError as problem:
        _stream_write("\n")
        log.error("lost the connection to the engine: %s", problem)
        return None
    return "".join(reply_parts)


def _try_chat(args) -> int:
    """Start the engine as a local server and chat with it over its API."""
    import collections
    import os
    import secrets
    import subprocess
    import threading

    import httpx

    from ._core.api_error import ApiError
    from ._doctor import _ram_bytes
    from .local.download import maybe_download
    from .local.engine import (
        _crashed,
        _engine_to_start,
        _find_model,
        _preflight_memory,
        prove_update,
    )
    from .local import engine_updates

    # Said before the engine or a model is looked for, let alone fetched.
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

    # Doctor-lite: one line that says this machine can do this, before any
    # bytes move. The full report stays behind `doctor`.
    total, available = _ram_bytes()
    if available:
        log.info(
            "engine found; %.1f GB of %.1f GB memory available",
            available / 1024**3,
            (total or available) / 1024**3,
        )

    name = args.model or CHAT_MODEL
    try:
        found = _find_model(name) or maybe_download(name)
        resolved = str(found) if found else None
        _preflight_memory(resolved, args.ctx, slots=4)
        if resolved and resolved.endswith(".agm"):
            from ._licensing import ensure_licensed

            ensure_licensed(resolved)
    except ApiError as exc:
        log.error("%s", exc.body)
        return 1

    # The tunnel helper resolves before the engine starts, same reasoning
    # as `serve`: a machine that cannot get one should hear it in a second.
    tunnel_binary = None
    auth_token = args.auth_token if hasattr(args, "auth_token") else None
    if args.tunnel:
        from .local.tunnel import TunnelError, ensure_cloudflared

        try:
            tunnel_binary = ensure_cloudflared()
        except TunnelError as problem:
            log.error("%s", problem)
            return 1
        # A public URL never goes up open: same one-gesture rule as serve.
        if not auth_token and not os.environ.get("ORAGON_AUTH_TOKEN"):
            auth_token = secrets.token_hex(24)

    port = _free_port(args.port)
    if port != args.port:
        log.info("port %d is in use; using %d for this run", args.port, port)

    from .__main__ import _engine_env, _serve_command  # late: __main__ imports this module

    serve_args = _ServeArgs(
        host="127.0.0.1", port=port, ctx=args.ctx, slots=None,
        auth_token=auth_token, insecure=False,
    )
    prove_update(Path(binary), resolved, n_ctx=args.ctx)
    if engine_updates.unusable(Path(binary)):
        binary = _engine_to_start()
    command = _serve_command(binary, resolved or name, serve_args)
    proc = subprocess.Popen(
        command,
        env=_engine_env(auth_token),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    # The engine's stderr is relayed at DEBUG (a guided first run keeps the
    # transcript clean), but the last few lines are kept (scrubbed on
    # ingest, like every engine-originated line) so a startup failure can
    # say why.
    engine_log = _root_logger.getChild("engine")
    recent: typing.Deque[str] = collections.deque(maxlen=8)

    def relay() -> None:
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                recent.append(line)
                engine_log.debug("%s", line)

    threading.Thread(target=relay, daemon=True).start()

    # The free tier's check-in, as every engine start does (`serve`,
    # `LocalEngine`): a first start's chat needs its allowance from it, and
    # it runs while the model loads.
    from . import _checkin

    _checkin.on_engine_start(Path(binary), chat=True)

    tunnel_proc = None
    base_url = f"http://127.0.0.1:{port}"
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    try:
        if tunnel_binary is not None:
            from .local.tunnel import TunnelError, open_tunnel

            try:
                tunnel_proc, public_url = open_tunnel(tunnel_binary, port)
            except TunnelError as problem:
                log.error("%s", problem)
                return 1

        if not _wait_ready(base_url, headers, proc, recent):
            code = proc.poll()
            if code is not None and (code > 0 or _crashed(code)) and not any(
                line.startswith("Error") for line in recent
            ) and engine_updates.set_aside(Path(binary)):
                log.error("run the same command again to use that engine")
            return 1

        emit()
        emit(f"  model   {name}: running locally; nothing leaves this machine")
        emit(f"  api     {base_url}/v1 (OpenAI-compatible, live right now)")
        if not args.model:
            emit("  note    a quick test that Oragon works: a small model, so answers can be basic")
        if tunnel_proc is not None:
            emit(f"  public  {public_url}/v1: open it anywhere; the API key is:")
            emit(f"          {auth_token}")
        emit()
        emit("  chat below; /quit (or Ctrl-C) to leave")
        emit()

        history: typing.List[typing.Dict[str, str]] = [
            {"role": "system", "content": "You are a helpful, concise assistant."}
        ]
        with httpx.Client() as client:
            while True:
                try:
                    line = input("you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    _stream_write("\n")
                    break
                if not line:
                    continue
                if line in ("/quit", "/exit", "quit", "exit"):
                    break
                history.append({"role": "user", "content": line})
                payload = {"model": name, "messages": history, "stream": True}
                reply = _chat_round(client, base_url, headers, payload)
                if reply is None:
                    if proc.poll() is not None:
                        log.error("the engine is no longer running")
                        return 1
                    history.pop()
                    continue
                history.append({"role": "assistant", "content": reply})

        _exit_notes(base_url, tunnel_proc is not None)
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        if tunnel_proc is not None:
            tunnel_proc.terminate()
            tunnel_proc.wait()


class _ServeArgs:
    """The argument shape `_serve_command` reads, built without argparse."""

    def __init__(self, host, port, ctx, slots, auth_token, insecure):
        self.host = host
        self.port = port
        self.ctx = ctx
        self.slots = slots
        self.auth_token = auth_token
        self.insecure = insecure


def _exit_notes(base_url: str, had_tunnel: bool) -> None:
    """What to do next, shown once the person has already seen it work."""
    emit()
    emit(f"That conversation used the OpenAI-compatible API at {base_url}/v1:")
    emit("any OpenAI client, in any language, could have joined it. Next:")
    emit()
    emit("  python -m oragon serve          the same API, kept running for your apps")
    if not had_tunnel:
        emit("  python -m oragon try --tunnel   this chat at a public HTTPS URL; open it on your phone")
    emit("  python -m oragon try extract    structured output: validated JSON or a typed error")
    emit("  python -m oragon try rag        document QA that cites sources, and refuses without one")
    emit()
    emit("In Python:")
    emit()
    emit("  from oragon import Oragon, user")
    emit(f'  client = Oragon(engine="embedded", model="{CHAT_MODEL}")')
    emit(f'  reply = client.chat.generate(model="{CHAT_MODEL}", messages=[user("hello")])')
    emit()
    emit("No signup, no API key: the engine serves up to 16 concurrent lanes free.")
    emit(f"Bigger models when you want them: `python -m oragon download {RAG_MODEL}`,")
    emit("qwen3-4b, phi-4-mini. Any model works via `python -m oragon import`.")


def _try_extract(args) -> int:
    """Structured output, live: validated JSON or a typed error, then a
    choice that is parsed exactly, never fuzzy-coerced."""
    from ._decide import ExtractionError
    from .client import Oragon
    from .utils.message_utils import user

    name = args.model or EXTRACT_MODEL
    text = (
        "Hi, please send 40 boxes of A4 paper and 12 toner cartridges to "
        "the Lagos office by the 21st. The PO number is NW-4411."
    )
    schema = {
        "type": "object",
        "properties": {
            "po_number": {"type": "string"},
            "delivery_city": {"type": "string"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "quantity": {"type": "integer"},
                    },
                    "required": ["name", "quantity"],
                },
            },
        },
        "required": ["po_number", "items"],
    }

    emit("The claim: extraction returns data matching your schema, or raises.")
    emit("There is no third outcome: invalid JSON can never reach your code")
    emit("wearing the shape of a success.")
    emit()
    emit("  rows = client.chat.generate(model=MODEL,")
    emit("                              messages=[user(email_text)],")
    emit("                              response_schema=SCHEMA)")
    emit()
    emit(f"Extracting from: {text!r}")
    emit()

    with Oragon(engine="embedded", model=name) as client:
        try:
            rows = client.chat.generate(
                model=name, messages=[user(text)], response_schema=schema
            )
        except ExtractionError as problem:
            # Also a demonstration, just not the happy one: the caller gets
            # a type to catch, not prose to pattern-match.
            emit(f"ExtractionError (the honest failure path): {problem}")
            return 1
        emit(json.dumps(rows, indent=2))
        emit()
        emit("The JSON was dug out of any prose, checked against the schema,")
        emit("retried once with the validation errors quoted back if needed,")
        emit("and only then raised as ExtractionError.")
        emit()

        emit("Decisions are typed the same way: the label exactly as you")
        emit("spelled it, or matched=False. Never a fuzzy match:")
        emit()
        emit('  d = client.chat.generate(..., response_format={"type": "choice",')
        emit('                           "choices": ["SAME", "DIFFERENT"]})')
        emit()
        question = (
            "Are 'J. Smith & Co Ltd' and 'J Smith and Company Limited' "
            "the same organisation?"
        )
        emit(f"Deciding: {question!r}")
        decision = client.chat.generate(
            model=name,
            messages=[user(question)],
            response_format={"type": "choice", "choices": ["SAME", "DIFFERENT"]},
        )
        emit()
        emit(f"  d.choice  = {decision.choice!r}")
        emit(f"  d.matched = {decision.matched}")
        if decision.reason:
            emit(f"  d.reason  = {decision.reason!r}")
    emit()
    emit(f"That ran on {name}, locally. Same call, any model. Try")
    emit("`python -m oragon try extract --model qwen2.5-1.5b` for a bigger one.")
    return 0


_HANDBOOK = """\
# Employee Handbook (excerpt)

## Time off

New hires receive 25 vacation days per year, accruing monthly from the
start date. Unused days carry over into the next year up to a cap of 10.
Sick leave is separate and does not count against vacation days.

## Remote work

Remote stretches longer than two consecutive weeks require written manager
approval. Equipment for a home office is reimbursed up to 500 euros once
every three years.

## Facilities

The espresso machine is cleaned every Friday afternoon. Report faults to
facilities@example.com, not to engineering.
"""


def _try_rag(args) -> int:
    """Grounded QA on a real file: cited answers, and a refusal when the
    document does not answer: no source, no guess."""
    import tempfile
    from pathlib import Path

    from .client import Oragon
    from .rag import DocumentQA, EngineRetriever, ingest

    name = args.model or RAG_MODEL

    emit("The claim: grounded QA answers from your documents with citations")
    emit("that are real spans in real files, and refuses, rather than")
    emit("guesses, when the documents do not answer.")
    emit()

    with tempfile.TemporaryDirectory(prefix="oragon-try-") as scratch:
        doc = Path(scratch) / "handbook.md"
        doc.write_text(_HANDBOOK)
        emit(f"Wrote a sample document: {doc}")

        with Oragon(engine="embedded", model=name, embed_model="embed-small") as client:
            retriever = EngineRetriever(client, index="oragon-try")
            added = ingest([doc], retriever)
            emit(f"Ingested it: {added} chunks, indexed inside the engine.")
            emit()

            qa = DocumentQA(
                client, model=name, retriever=retriever,
                system="You are the company's HR assistant. Answer briefly.",
            )
            for question in (
                "How many vacation days do new hires get per year?",
                "How much home-office equipment cost is reimbursed?",
                # Not in the document: the refusal is the demonstration.
                # This question because the default model refuses it cleanly
                # at temperature 0, where softer absences ("parental leave
                # policy?") tend to get an in-prose "not stated" answer.
                "What is the salary of the CEO?",
            ):
                result = qa.ask(question)
                emit(f"Q: {question}")
                if result.refused:
                    emit("A: (refused: the document does not answer this)")
                    emit()
                    continue
                emit(f"A: {result.text}")
                for number, hit in enumerate(result.sources, start=1):
                    chunk = hit.chunk
                    status = (
                        "cited" if number in result.citations
                        else "retrieved, not cited"
                    )
                    emit(f"   [{number}] ({status}) {chunk.source}:{chunk.start}-{chunk.end}")
                emit()
            retriever.drop()

    emit("Every citation satisfies chunk.text == document[start:end] by")
    emit("construction: an openable span a human can check. Fabricated [n]")
    emit("citations are detected and excluded, not silently repaired.")
    emit()
    emit("Point it at your own files: see examples/document_chat.py.")
    return 0


def run(args) -> int:
    """Dispatch `python -m oragon try <scenario>`."""
    from ._core.api_error import ApiError

    try:
        if args.scenario == "chat":
            return _try_chat(args)
        if args.scenario == "extract":
            return _try_extract(args)
        if args.scenario == "rag":
            return _try_rag(args)
    except ApiError as exc:
        log.error("%s", exc.body)
        return 1
    except KeyboardInterrupt:
        return 130
    return 2
