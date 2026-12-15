"""What importing the SDK may do: nothing beyond importing.

Security reviews at banks and hospitals ask three things of a library before
anything else: does importing it touch the network, does it start anything,
and what does it pull in. Each is held here, in a fresh interpreter, so a
change that adds a call at import time fails the suite instead of a review.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

_PROBE = textwrap.dedent(
    """
    import socket, subprocess, threading, time, sys
    attempts = []
    def refuse(*a, **k):
        attempts.append(a)
        raise OSError("network blocked by test")
    socket.socket.connect = refuse
    socket.create_connection = refuse
    spawned = []
    real_popen = subprocess.Popen.__init__
    def no_popen(self, *a, **k):
        spawned.append(a)
        raise OSError("process start blocked by test")
    subprocess.Popen.__init__ = no_popen
    before = threading.active_count()
    started = time.perf_counter()
    import oragon
    from oragon import Oragon
    from oragon.runtimes import profiles
    profiles()
    elapsed = time.perf_counter() - started
    print(len(attempts), len(spawned), threading.active_count() - before, round(elapsed, 3))
    """
)


def _run() -> list:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORAGON_")}
    env["PYTHONPATH"] = str(SRC)
    done = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(SRC)!r})\n{_PROBE}"],
                          capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_importing_the_sdk_touches_no_network_and_starts_nothing():
    network, processes, threads, _ = _run()
    assert network == "0", "importing oragon tried to open a network connection"
    assert processes == "0", "importing oragon tried to start a process"
    assert threads == "0", "importing oragon started a thread"


def test_importing_the_sdk_is_quick():
    *_, elapsed = _run()
    assert float(elapsed) < 1.5, f"import took {elapsed}s"


def test_the_package_ships_no_startup_hooks():
    # A .pth file runs on every Python start; the LiteLLM compromise of
    # March 2026 hid its payload in one. The SDK has no reason to ship any.
    found = list((SRC / "oragon").rglob("*.pth")) + list(SRC.glob("*.pth"))
    assert not found, f"startup hook files in the package: {found}"
