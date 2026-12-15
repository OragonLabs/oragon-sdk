"""Local-only request observability: recording and the `stats` summary.

A SQLite store and the terminal summary. Boundaries that must hold:

- This is the *customer's* record, never ours: no upload path exists, and
  deleting the database (`python -m oragon obs clear`) is always safe.
  It is not the usage ledger and shares nothing with it.
- Never content: timing, token counts, public model names, error codes and
  tool-call *names* only. Prompts and generated text are never written.
  Recording content is deliberately impossible, not merely off.
- Never load-bearing: recording failures are swallowed after one WARNING,
  and `ORAGON_OBSERVABILITY=0` switches the whole module off. Inference
  must be bit-for-bit identical either way.

Rows land in one short transaction after a response is finalized. WAL mode
because several SDK processes (and one shared daemon's many clients) may
write concurrently on one machine.

Requests to other servers (a client built with `base_url=`) are recorded the
same way, with the engine column set to `remote:<runtime>`, so `stats` shows
Ollama, LM Studio and the engine side by side.

OpenTelemetry, opt-in: with `ORAGON_OTEL=1` and `opentelemetry-api`
installed (`pip install "oragon[otel]"`), every request also becomes one
span following the GenAI semantic conventions, sent wherever the
application's own OpenTelemetry setup sends spans. Same boundaries: names,
counts and timings, never content. Without the variable the package is never
imported.
"""

import contextlib
import json
import os
import sqlite3
import threading
import time
import typing
from pathlib import Path

from ._logging import logger as _root_logger
from ._messages import warn

log = _root_logger.getChild("observability")

_RETENTION_DAYS_DEFAULT = 30
_MAX_DB_BYTES = 256 * 1024 * 1024

# One WARNING per process when recording breaks; after that, silence: a
# read-only disk must not turn every request into a log line.
_warned = False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id            TEXT PRIMARY KEY,
  ts            REAL NOT NULL,
  engine        TEXT NOT NULL,
  model         TEXT NOT NULL,
  prompt_tokens INTEGER, completion_tokens INTEGER,
  ttft_ms       REAL,
  total_ms      REAL NOT NULL,
  finish        TEXT NOT NULL,
  error_code    TEXT,
  tool_rounds   INTEGER NOT NULL DEFAULT 0,
  session       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);
CREATE TABLE IF NOT EXISTS tool_calls (
  request_id  TEXT NOT NULL,
  seq         INTEGER NOT NULL,
  name        TEXT NOT NULL,
  duration_ms REAL,
  ok          INTEGER,
  PRIMARY KEY (request_id, seq)
);
"""


def enabled() -> bool:
    raw = (os.environ.get("ORAGON_OBSERVABILITY") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def db_path() -> Path:
    # Beside the model cache (…/oragon/models), never beside the license.
    from .local.engine import model_cache_dir

    return model_cache_dir().parent / "observability.db"


# One connection per process, and one writer at a time inside it.
#
# A connection per thread is not enough: a pool of sixty-four threads opens
# sixty-four connections, all meeting at SQLite's write lock. SQLite resolves
# that by having each loser sleep and poll, and on Windows that polling, its
# coarse timer and its strict file locking can let the slowest writers run
# past the timeout ("database is locked"). A threading lock does the same job
# without the polling (a waiting thread wakes the moment the previous write
# commits), so inside a process SQLite never sees contention at all. Separate
# processes still meet at SQLite's lock, which is what its timeout is for.
#
# Keyed by path so a test that points somewhere else gets its own, and so a
# process that never moves its database pays for one connection ever.
class _Shared:
    def __init__(self) -> None:
        self.conn: typing.Optional[sqlite3.Connection] = None
        self.path: typing.Optional[str] = None


_shared = _Shared()
_write_lock = threading.Lock()
# Paths whose schema has been created in this process, and the lock that
# makes "create it once" true when several threads arrive together.
_prepared: typing.Set[str] = set()
_prepare_lock = threading.Lock()


def _prepare(path: Path) -> None:
    """Create the file and its schema, once per process per path.

    This is the part that contends. `executescript` commits, so a thread
    running it is holding the write lock before it has a row to write, and
    doing that on every connection can time out. Reusing a connection per
    thread is not enough on its own: a pool that hands work to sixty fresh
    threads opens sixty connections, and each one would run this.
    """
    key = str(path)
    if key in _prepared:
        return
    with _prepare_lock:
        if key in _prepared:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            # WAL lets readers run while one writer works, which is the whole
            # reason this can be written from every lane at once.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        finally:
            conn.close()
        _prepared.add(key)


def _connect() -> sqlite3.Connection:
    """The process's one connection. Call only while holding `_write_lock`."""
    path = db_path()
    if _shared.conn is not None and _shared.path == str(path):
        return _shared.conn
    if _shared.conn is not None:
        _shared.conn.close()
    _prepare(path)
    # Five seconds, not one: the wait is now only ever another *process*.
    # `check_same_thread=False` because every thread uses this connection;
    # safe here, because `_write_lock` means only one of them at a time.
    conn = sqlite3.connect(path, timeout=5.0, check_same_thread=False)
    # NORMAL, not the default FULL. In WAL mode that skips the flush on every
    # commit and keeps one at each checkpoint: an application crash loses
    # nothing, and a power cut can lose the last few rows of a local stats
    # store, against a flush per request on the request path, which on
    # Windows is the slow part of a commit.
    conn.execute("PRAGMA synchronous=NORMAL")
    _shared.conn, _shared.path = conn, str(path)
    return conn


@contextlib.contextmanager
def _transaction() -> typing.Iterator[sqlite3.Connection]:
    """One write: the process's connection, alone, committed on exit."""
    with _write_lock:
        conn = _connect()
        with conn:
            yield conn


def _swallow(exc: Exception) -> None:
    global _warned
    if not _warned:
        _warned = True
        warn(log, "observability_not_recorded",
            "observability: a request was not recorded (%s); further failures "
            "in this process are not logged",
            exc,
        )


# When pruning last ran in this process. Pruning is housekeeping, not part
# of recording a request, and it does not need to happen on the hot path.
# None, not 0.0: this is compared against `time.monotonic()`, which on Linux is
# seconds since boot. With 0.0 as "never pruned", a machine younger than the
# interval (a container, a VM, a CI runner that has been up for forty seconds)
# would read as "pruned just now" and skip the first prune.
_last_prune: typing.Optional[float] = None
_PRUNE_EVERY_SECONDS = 60.0


def _due_for_prune() -> bool:
    global _last_prune
    now = time.monotonic()
    if _last_prune is not None and now - _last_prune < _PRUNE_EVERY_SECONDS:
        return False
    _last_prune = now
    return True


def _prune(conn: sqlite3.Connection) -> None:
    # Retention window first, then the hard size backstop so "does it grow
    # forever?" has a number for an answer.
    #
    # Not run on every write: a delete across the whole table, per request,
    # is work proportional to the table rather than to the row being added,
    # and at high request rates it holds the writer lock long enough to time
    # out.
    days = float(os.environ.get("ORAGON_OBS_RETENTION_DAYS") or _RETENTION_DAYS_DEFAULT)
    conn.execute("DELETE FROM requests WHERE ts < ?", (time.time() - days * 86400,))
    conn.execute(
        "DELETE FROM tool_calls WHERE request_id NOT IN (SELECT id FROM requests)"
    )
    try:
        if db_path().stat().st_size > _MAX_DB_BYTES:
            conn.execute(
                "DELETE FROM requests WHERE id IN "
                "(SELECT id FROM requests ORDER BY ts ASC LIMIT 1000)"
            )
    except OSError:
        pass


#: Where `ORAGON_REQUEST_LOG=1` writes, and how large the file may grow
#: before it is moved to `<name>.1` (one old file is kept).
_LOG_MAX_BYTES = 64 * 1024 * 1024
_log_lock = threading.Lock()


def request_log_path() -> typing.Optional[Path]:
    """The JSONL request log, or None when it is off (the default).

    `ORAGON_REQUEST_LOG=1` writes `requests.jsonl` in Oragon's data folder;
    any other value is the path to write. One line per request: the same
    timings and counts `oragon stats` reads, never a prompt or an answer.
    """
    raw = (os.environ.get("ORAGON_REQUEST_LOG") or "").strip()
    if not raw or raw.lower() in ("0", "false", "no", "off"):
        return None
    if raw.lower() in ("1", "true", "yes", "on"):
        return db_path().parent / "requests.jsonl"
    return Path(raw).expanduser()


def _append_log(line: typing.Dict[str, typing.Any]) -> None:
    path = request_log_path()
    if path is None:
        return
    data = (json.dumps(line, separators=(",", ":")) + "\n").encode()
    try:
        with _log_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size + len(data) > _LOG_MAX_BYTES:
                os.replace(path, path.with_name(path.name + ".1"))
            with open(path, "ab") as fh:
                fh.write(data)
    except OSError as exc:
        _swallow(exc)


def record_request(
    *,
    request_id: str,
    engine: str,
    model: str,
    prompt_tokens: typing.Optional[int],
    completion_tokens: typing.Optional[int],
    ttft_ms: typing.Optional[float],
    total_ms: float,
    finish: str,
    error_code: typing.Optional[str] = None,
    session: typing.Optional[str] = "",
) -> None:
    """One finalized request. Fire-and-forget: never raises."""
    if _otel_on():
        _otel_span(engine=engine, model=model, prompt_tokens=prompt_tokens,
                   completion_tokens=completion_tokens, ttft_ms=ttft_ms,
                   total_ms=total_ms, finish=finish, error_code=error_code)
    _append_log({
        "ts": round(time.time(), 3), "id": request_id, "engine": engine, "model": model,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms, "total_ms": round(total_ms, 2), "finish": finish, "error_code": error_code,
    })
    if not enabled():
        return
    # The column is NOT NULL; a caller with no session passes None.
    session = session or ""
    try:
        with _transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO requests "
                "(id, ts, engine, model, prompt_tokens, completion_tokens, "
                " ttft_ms, total_ms, finish, error_code, tool_rounds, session) "
                "VALUES (?,?,?,?,?,?,?,?,?,?, "
                " COALESCE((SELECT tool_rounds FROM requests WHERE id=?), 0), ?)",
                (
                    request_id, time.time(), engine, model, prompt_tokens,
                    completion_tokens, ttft_ms, total_ms, finish, error_code,
                    request_id, session,
                ),
            )
            if _due_for_prune():
                _prune(conn)
    except Exception as exc:
        _swallow(exc)


# -- OpenTelemetry (opt-in) -------------------------------------------------
#
# Read per request, so a test or a long-lived process can switch it. The
# import happens only once the variable is set: a machine without the
# package, or without the variable, never loads it.
_otel_lock = threading.Lock()
_otel_tracer: typing.Any = None
_otel_failed = False


def _otel_on() -> bool:
    return (os.environ.get("ORAGON_OTEL") or "").strip().lower() in ("1", "true", "yes", "on")


def _tracer() -> typing.Any:
    global _otel_tracer, _otel_failed
    if _otel_tracer is not None or _otel_failed:
        return _otel_tracer
    with _otel_lock:
        if _otel_tracer is None and not _otel_failed:
            try:
                from opentelemetry import trace

                from ._version import __version__

                _otel_tracer = trace.get_tracer("oragon", __version__)
            except ImportError:
                _otel_failed = True
                warn(log, "otel_not_installed",
                     "ORAGON_OTEL is set but OpenTelemetry is not installed; "
                     'install it with: pip install "oragon[otel]"')
    return _otel_tracer


def runtime_of(engine: str) -> str:
    """The runtime a recorded request ran on: "ollama" for "remote:ollama",
    "oragon" for Oragon's engine in any mode, "hosted" for the hosted API."""
    if engine.startswith("remote:"):
        return engine[len("remote:"):] or "remote"
    return "hosted" if engine == "hosted" else "oragon"


def _otel_span(
    *,
    engine: str,
    model: str,
    prompt_tokens: typing.Optional[int],
    completion_tokens: typing.Optional[int],
    ttft_ms: typing.Optional[float],
    total_ms: float,
    finish: str,
    error_code: typing.Optional[str],
) -> None:
    """One span for one finished request. Never raises."""
    try:
        tracer = _tracer()
        if tracer is None:
            return
        from opentelemetry.trace import SpanKind, Status, StatusCode

        end = time.time_ns()
        start = end - int(max(0.0, total_ms) * 1_000_000)
        attributes: typing.Dict[str, typing.Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": runtime_of(engine),
            "gen_ai.request.model": model,
            "gen_ai.response.finish_reasons": [finish],
            "oragon.engine": engine,
        }
        if prompt_tokens is not None:
            attributes["gen_ai.usage.input_tokens"] = int(prompt_tokens)
        if completion_tokens is not None:
            attributes["gen_ai.usage.output_tokens"] = int(completion_tokens)
        if ttft_ms is not None:
            attributes["oragon.time_to_first_token_ms"] = float(ttft_ms)
        if error_code:
            attributes["error.type"] = error_code
        span = tracer.start_span(f"chat {model}", kind=SpanKind.CLIENT, attributes=attributes, start_time=start)
        if error_code or finish == "error":
            span.set_status(Status(StatusCode.ERROR, error_code or "error"))
        span.end(end_time=end)
    except Exception as exc:  # telemetry never fails a request
        log.debug("could not export a span: %s", exc)


def record_tool_call(
    request_id: str,
    seq: int,
    name: str,
    duration_ms: typing.Optional[float],
    ok: typing.Optional[bool],
) -> None:
    """One executed tool call, childed to the request that asked for it."""
    if not enabled():
        return
    try:
        with _transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO tool_calls VALUES (?,?,?,?,?)",
                (request_id, seq, name, duration_ms,
                 None if ok is None else int(ok)),
            )
    except Exception as exc:
        _swallow(exc)


def set_tool_rounds(request_id: str, rounds: int) -> None:
    if not enabled():
        return
    try:
        with _transaction() as conn:
            conn.execute(
                "UPDATE requests SET tool_rounds=? WHERE id=?", (rounds, request_id)
            )
    except Exception as exc:
        _swallow(exc)


def clear() -> bool:
    """Delete the store. Always safe: this is the customer's record."""
    removed = False
    for suffix in ("", "-wal", "-shm"):
        target = Path(str(db_path()) + suffix)
        if target.exists():
            target.unlink()
            removed = True
    return removed


def _percentile(values: typing.List[float], q: float) -> typing.Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def summary(days: float = 7.0) -> typing.Dict[str, typing.Any]:
    """The `stats` aggregate over the last `days`, as plain data.

    Everything in it is safe to show a customer: public model names, engine
    kinds, counts, latencies, error codes, tool names.
    """
    since = time.time() - days * 86400
    out: typing.Dict[str, typing.Any] = {
        "days": days,
        "requests": 0,
        "db": str(db_path()),
        "enabled": enabled(),
    }
    if not db_path().exists():
        return out
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM requests WHERE ts >= ? ORDER BY ts", (since,)
        ).fetchall()
        tool_rows = conn.execute(
            "SELECT name, COUNT(*) AS calls, "
            " SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END) AS failures "
            "FROM tool_calls WHERE request_id IN "
            " (SELECT id FROM requests WHERE ts >= ?) "
            "GROUP BY name ORDER BY calls DESC",
            (since,),
        ).fetchall()

    out["requests"] = len(rows)
    if not rows:
        return out

    by_model: typing.Dict[str, typing.Dict[str, int]] = {}
    by_runtime: typing.Dict[str, typing.Dict[str, typing.Any]] = {}
    runtime_latency: typing.Dict[str, typing.List[float]] = {}
    errors: typing.Dict[str, int] = {}
    finishes: typing.Dict[str, int] = {}
    latencies = [r["total_ms"] for r in rows]
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    for r in rows:
        slot = by_model.setdefault(
            f"{r['model']} ({r['engine']})",
            {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
        )
        slot["requests"] += 1
        slot["prompt_tokens"] += r["prompt_tokens"] or 0
        slot["completion_tokens"] += r["completion_tokens"] or 0
        runtime = runtime_of(r["engine"])
        group = by_runtime.setdefault(
            runtime, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
        )
        group["requests"] += 1
        group["prompt_tokens"] += r["prompt_tokens"] or 0
        group["completion_tokens"] += r["completion_tokens"] or 0
        group["errors"] += 1 if r["finish"] == "error" else 0
        runtime_latency.setdefault(runtime, []).append(r["total_ms"])
        finishes[r["finish"]] = finishes.get(r["finish"], 0) + 1
        if r["error_code"]:
            errors[r["error_code"]] = errors.get(r["error_code"], 0) + 1
    for runtime, group in by_runtime.items():
        group["latency_ms"] = {
            "p50": _percentile(runtime_latency[runtime], 0.5),
            "p95": _percentile(runtime_latency[runtime], 0.95),
        }

    out.update(
        by_model=by_model,
        by_runtime=by_runtime,
        finish_reasons=finishes,
        error_rate=round(finishes.get("error", 0) / len(rows), 4),
        latency_ms={"p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95)},
        ttft_ms={"p50": _percentile(ttfts, 0.5), "p95": _percentile(ttfts, 0.95)},
        top_errors=errors,
        tools={r["name"]: {"calls": r["calls"], "failures": r["failures"] or 0} for r in tool_rows},
    )
    return out


def emit_summary(data: typing.Mapping[str, typing.Any]) -> None:
    """`python -m oragon stats` as text: command output, so it goes to stdout."""
    from ._logging import emit

    window = f"last {data['days']:g} day(s)"
    if not data.get("requests"):
        emit(f"no recorded requests in the {window}.")
        if not data.get("enabled"):
            emit("recording is disabled (ORAGON_OBSERVABILITY=0).")
        return
    emit(f"{data['requests']} requests in the {window}   [{data['db']}]")
    runtimes = data.get("by_runtime") or {}
    if runtimes:
        emit("")
        emit("by runtime:")
        for name, row in runtimes.items():
            latency = row.get("latency_ms") or {}
            line = (
                f"  {name}: {row['requests']} requests, "
                f"{row['prompt_tokens']} prompt / {row['completion_tokens']} completion tokens"
            )
            if latency.get("p50") is not None:
                line += f", p50 {latency['p50']:.0f} ms, p95 {latency['p95']:.0f} ms"
            if row.get("errors"):
                line += f", {row['errors']} failed"
            emit(line)
    emit("")
    emit("by model:")
    for name, row in data["by_model"].items():
        emit(
            f"  {name}: {row['requests']} requests, "
            f"{row['prompt_tokens']} prompt / {row['completion_tokens']} completion tokens"
        )
    latency = data["latency_ms"]
    line = f"latency p50 {latency['p50']:.0f} ms, p95 {latency['p95']:.0f} ms"
    ttft = data["ttft_ms"]
    if ttft["p50"] is not None:
        line += f"   first token p50 {ttft['p50']:.0f} ms, p95 {ttft['p95']:.0f} ms"
    emit("")
    emit(line)
    emit(f"finish reasons: {data['finish_reasons']}   error rate: {data['error_rate']:.1%}")
    if data.get("top_errors"):
        emit(f"errors: {data['top_errors']}")
    if data.get("tools"):
        emit("tools:")
        for name, row in data["tools"].items():
            emit(f"  {name}: {row['calls']} calls, {row['failures']} failures")


__all__ = [
    "clear",
    "db_path",
    "emit_summary",
    "enabled",
    "record_request",
    "record_tool_call",
    "runtime_of",
    "set_tool_rounds",
    "summary",
]
