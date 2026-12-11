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
"""

import contextlib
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
    session: str = "",
) -> None:
    """One finalized request. Fire-and-forget: never raises."""
    if not enabled():
        return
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
        finishes[r["finish"]] = finishes.get(r["finish"], 0) + 1
        if r["error_code"]:
            errors[r["error_code"]] = errors.get(r["error_code"], 0) + 1

    out.update(
        by_model=by_model,
        finish_reasons=finishes,
        error_rate=round(finishes.get("error", 0) / len(rows), 4),
        latency_ms={"p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95)},
        ttft_ms={"p50": _percentile(ttfts, 0.5), "p95": _percentile(ttfts, 0.95)},
        top_errors=errors,
        tools={r["name"]: {"calls": r["calls"], "failures": r["failures"] or 0} for r in tool_rows},
    )
    return out


__all__ = [
    "clear",
    "db_path",
    "enabled",
    "record_request",
    "record_tool_call",
    "set_tool_rounds",
    "summary",
]
