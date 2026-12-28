"""Every test runs on its own: no real activation, no network, no engine.

These tests drive the Python package alone. Each gets an empty config home
and no licence settings, nothing it does leaves the machine (check-ins go to
an address that refuses at once), the model catalogue reads as unreachable,
and no engine is downloaded.
"""

import importlib

import pytest


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config-home")))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("data-home")))
    for name in ("ORAGON_LICENSE", "ORAGON_LICENSE_KEY", "ORAGON_LICENSE_SERVER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ORAGON_CHECKIN_SERVER", "http://127.0.0.1:9")
    # As a machine that agreed to the usage counts, so no test asks for it.
    monkeypatch.setenv("ORAGON_CHECKIN", "1")
    for name in ("src.oragon.local.download", "oragon.local.download"):
        try:
            download = importlib.import_module(name)
        except ImportError:
            continue
        monkeypatch.setattr(download, "_catalogue", download.Catalogue({}, {}))
    for name in ("src.oragon._messages", "oragon._messages"):
        try:
            messages = importlib.import_module(name)
        except ImportError:
            continue
        monkeypatch.setattr(messages, "_fetch", lambda: None)
        monkeypatch.setattr(messages, "_payload", None)
        # Nor read: start() does nothing; tests of it start it themselves.
        monkeypatch.setattr(messages, "_started", True)
    for name in ("src.oragon.local.engine", "oragon.local.engine"):
        try:
            engine = importlib.import_module(name)
        except ImportError:
            continue
        monkeypatch.setattr(engine, "_fetch_engine", lambda: None)
