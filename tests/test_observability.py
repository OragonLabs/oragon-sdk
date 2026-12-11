"""The request record, under the load that actually breaks it.

There were no tests here at all, which is why the failure below reached a
GPU before anyone saw it. On a 128-lane run every writer queued behind the
same lock, the one-second timeout expired, and the whole feature switched
itself off for the process: printing `database is locked` once and then
recording nothing. The load you most want a record of is exactly the load
that silenced it.

Two causes, both fixed and both pinned here: a timeout sized for a laptop,
and a prune across the whole table on every single write, which is work
proportional to the table rather than to the row being added.
"""

import concurrent.futures
import sqlite3

import pytest

from oragon import _observability as obs


@pytest.fixture(autouse=True)
def _own_database(tmp_path, monkeypatch):
    """A database per test, and never the developer's real one."""
    monkeypatch.setattr(obs, "db_path", lambda: tmp_path / "observability.db")
    monkeypatch.setattr(obs, "_warned", False)
    monkeypatch.setattr(obs, "_last_prune", None)
    # Each test gets a fresh path, so nothing has been prepared for it yet.
    monkeypatch.setattr(obs, "_prepared", set())
    monkeypatch.setattr(obs, "_shared", obs._Shared())
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "1")
    yield


def _write(index: int) -> None:
    obs.record_request(
        request_id=f"req-{index}",
        engine="embedded",
        model="qwen2.5-1.5b",
        prompt_tokens=20,
        completion_tokens=40,
        ttft_ms=12.0,
        total_ms=340.0,
        finish="stop",
    )


def _rows(tmp_path) -> int:
    conn = sqlite3.connect(tmp_path / "observability.db")
    try:
        return conn.execute("SELECT count(*) FROM requests").fetchone()[0]
    finally:
        conn.close()


def test_many_writers_at_once_all_land(tmp_path):
    """The 128-lane case, which is where this broke.

    Every row must arrive and the feature must still be on afterwards. A
    silent disable is the failure mode that matters: it does not raise, it
    just stops recording.
    """
    writers = 64
    with concurrent.futures.ThreadPoolExecutor(max_workers=writers) as pool:
        list(pool.map(_write, range(writers)))

    assert _rows(tmp_path) == writers, "rows were lost under concurrent writers"
    assert not obs._warned, (
        "recording disabled itself under load: the exact failure seen on a GPU"
    )


def test_pruning_does_not_run_on_every_write():
    """Housekeeping belongs off the hot path.

    A delete across the whole table per request is what held the writer lock
    long enough to time out. It still has to happen, just not a hundred
    times a second.
    """
    assert obs._due_for_prune() is True, "the first write should prune"
    assert obs._due_for_prune() is False, "the next one, moments later, must not"
    assert obs._due_for_prune() is False


def test_old_rows_still_go_away(tmp_path, monkeypatch):
    """Throttling must not turn retention off.

    The point of the window is that the file does not grow forever, so a
    change made for speed has to leave that promise standing.
    """
    monkeypatch.setenv("ORAGON_OBS_RETENTION_DAYS", "1")
    _write(1)
    conn = sqlite3.connect(tmp_path / "observability.db")
    try:
        # Age the row past the window, then force the next prune to run.
        conn.execute("UPDATE requests SET ts = ts - 86400 * 30")
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(obs, "_last_prune", None)
    _write(2)

    assert _rows(tmp_path) == 1, "the aged row should have been pruned, the new one kept"


def test_one_process_opens_one_connection_however_many_threads_write(monkeypatch):
    """The shape that failed on Windows, pinned on every OS.

    Sixty-four threads used to open sixty-four connections and resolve the
    contention inside SQLite, by sleeping and polling -- which on Windows let
    the slowest writers outlast the timeout and lose rows. That is not visible
    on a fast disk, so the test pins the structure instead of the timing: one
    connection for the schema, one for every write, whatever the thread count.
    """
    opened = []
    real = obs.sqlite3.connect

    def counting(*args, **kwargs):
        opened.append(args[0] if args else kwargs.get("database"))
        return real(*args, **kwargs)

    monkeypatch.setattr(obs.sqlite3, "connect", counting)
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(_write, range(64)))
    assert len(opened) <= 2, f"{len(opened)} connections opened for 64 writes"
