"""Finding a server: ORAGON_SERVER_URL, OLLAMA_HOST and Foundry Local.

Every server here is a stand-in on 127.0.0.1; the `foundry` command is a
small script put first on PATH. Nothing starts a model or an engine.
"""

from __future__ import annotations

import os
import stat
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402
from replay_server import ReplayServer  # noqa: E402

import oragon.client as client_module  # noqa: E402
from oragon import AsyncOragon, Oragon  # noqa: E402
from oragon.runtimes import _profiles, _reported, discover, identify, profile  # noqa: E402

posix_only = pytest.mark.skipif(os.name == "nt", reason="the stand-in foundry command is a shell script")


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    for name in ("ORAGON_SERVER_URL", "OLLAMA_HOST", "ORAGON_RUNTIME_PROFILES"):
        monkeypatch.delenv(name, raising=False)
    _profiles._reset_for_tests()
    _reported._reset_for_tests()
    yield
    _profiles._reset_for_tests()
    _reported._reset_for_tests()


@pytest.fixture
def no_foundry(monkeypatch):
    monkeypatch.setattr(_reported.shutil, "which", lambda name: None)


# -- ORAGON_SERVER_URL -----------------------------------------------------


def test_server_url_points_a_plain_client_at_that_server(monkeypatch):
    fake = FakeServer()
    try:
        monkeypatch.setenv("ORAGON_SERVER_URL", fake.root)
        client = Oragon()
        assert client.engine == "remote"
        fake.reply("hi")
        assert client.chat.generate(messages=[{"role": "user", "content": "x"}]).choices[0].message.content == "hi"
        assert client.server.root == fake.root
        client.close()
    finally:
        fake.close()


def test_async_client_reads_it_too(monkeypatch):
    fake = FakeServer()
    try:
        monkeypatch.setenv("ORAGON_SERVER_URL", fake.root)
        client = AsyncOragon()
        assert client.engine == "remote"
    finally:
        fake.close()


def test_base_url_in_code_wins_over_the_variable(monkeypatch):
    fake = FakeServer()
    try:
        monkeypatch.setenv("ORAGON_SERVER_URL", "http://127.0.0.1:9")
        client = Oragon(base_url=fake.root)
        assert client.server.root == fake.root
        client.close()
    finally:
        fake.close()


def test_a_named_engine_is_never_redirected(monkeypatch):
    monkeypatch.setenv("ORAGON_SERVER_URL", "http://127.0.0.1:9")
    for engine in ("embedded", "shared", "hosted"):
        assert client_module._server_from_env(None, engine) == (None, engine)
    base_url, engine = client_module._server_from_env(None, client_module._ENGINE_NOT_GIVEN)
    assert base_url == "http://127.0.0.1:9" and engine == "embedded" and type(engine) is str


def test_without_the_variable_the_default_engine_is_unchanged(monkeypatch):
    assert client_module._server_from_env(None, client_module._ENGINE_NOT_GIVEN) == (None, "embedded")
    monkeypatch.setenv("ORAGON_SERVER_URL", "   ")
    assert client_module._server_from_env(None, client_module._ENGINE_NOT_GIVEN) == (None, "embedded")


def test_the_default_still_reads_as_embedded_in_the_signature():
    import inspect

    default = inspect.signature(Oragon.__init__).parameters["engine"].default
    assert default == "embedded" and repr(default) == "'embedded'"


def test_the_old_hosted_variable_is_not_read(monkeypatch):
    monkeypatch.setenv("ORAGON_BASE_URL", "http://127.0.0.1:9")
    assert client_module._server_from_env(None, client_module._ENGINE_NOT_GIVEN) == (None, "embedded")


# -- OLLAMA_HOST -----------------------------------------------------------


@pytest.mark.parametrize("value,root", [
    ("127.0.0.1:11500", "http://127.0.0.1:11500"),
    ("0.0.0.0", "http://127.0.0.1:11434"),
    ("0.0.0.0:8000", "http://127.0.0.1:8000"),
    (":11435", "http://127.0.0.1:11435"),
    ("http://gpu-box:11434", "http://gpu-box:11434"),
    ("https://ollama.example.com", "https://ollama.example.com"),
    ("[::1]:11434", "http://[::1]:11434"),
    ("localhost", "http://localhost:11434"),
])
def test_ollama_host_is_read_as_ollama_reads_it(value, root):
    assert _reported.address_from_env(value, 11434) == root


@pytest.mark.parametrize("value", [None, "", "   ", "ftp://x", "http://host:notaport", 42])
def test_an_unusable_address_is_ignored(value):
    assert _reported.address_from_env(value, 11434) is None


def test_discovery_finds_ollama_where_ollama_host_says(monkeypatch, no_foundry):
    fake = FakeServer(flavor="ollama")
    try:
        monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{fake.port}")
        found = [s for s in discover() if s.root == fake.root]
        assert found and found[0].runtime == "ollama" and found[0].version == "0.40.19"
    finally:
        fake.close()


def test_identify_tries_ollama_first_on_its_reported_port(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11999")
    assert 11999 in _reported.claimed_ports(profile("ollama"))
    assert 11999 not in _reported.claimed_ports(profile("vllm"))


# -- Foundry Local ---------------------------------------------------------


@pytest.mark.parametrize("output,root", [
    ("🟢 Model management service is running on http://127.0.0.1:5273/openai/status\n", "http://127.0.0.1:5273"),
    ("Service is Started on http://localhost:61234, PID 4021!", "http://localhost:61234"),
    ("listening at https://0.0.0.0:5000.", "https://127.0.0.1:5000"),
    ("🔴 Model management service is not running!", None),
    ("Service stopped. Last address http://127.0.0.1:5273", None),
    ("", None),
    (None, None),
    ("http://127.0.0.1 has no port", None),
    ("garbage \x00\xff http://[bad", None),
])
def test_foundry_status_is_read_defensively(output, root):
    assert _reported.parse_foundry_status(output) == root


def _fake_foundry(tmp_path: Path, monkeypatch, script: str) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    command = folder / "foundry"
    command.write_text("#!/bin/sh\n" + script + "\n")
    command.chmod(command.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ.get('PATH', '')}")


@posix_only
def test_foundry_service_is_found_from_its_status(tmp_path, monkeypatch):
    stub = ReplayServer({"server": {"routes": {"GET /openai/status": {"Endpoints": []}}}})
    try:
        _fake_foundry(tmp_path, monkeypatch,
                      f'[ "$1 $2" = "service status" ] && echo "Model management service is running on {stub.root}/openai/status"')
        assert _reported.foundry_root() == stub.root
        found = [s for s in discover() if s.root == stub.root]
        assert found and found[0].runtime == "foundry-local" and found[0].base_url == stub.root + "/v1"
        # Once read, the port is Foundry's for identify too.
        assert identify(stub.root).runtime == "foundry-local"
    finally:
        stub.close()


@posix_only
def test_a_slow_foundry_command_does_not_hold_discovery(tmp_path, monkeypatch):
    _fake_foundry(tmp_path, monkeypatch, "sleep 5")
    started = time.monotonic()
    assert _reported.foundry_root(timeout=0.3) is None
    assert time.monotonic() - started < 3


@posix_only
@pytest.mark.parametrize("script", ["exit 3", "printf '\\377\\376 nonsense'", "echo not running; exit 1"])
def test_a_broken_foundry_command_means_no_foundry(tmp_path, monkeypatch, script):
    _fake_foundry(tmp_path, monkeypatch, script)
    assert _reported.foundry_root() is None
    assert all(runtime != "foundry-local" for _, runtime in _reported.reported_roots())


def test_without_the_command_nothing_is_run(monkeypatch):
    monkeypatch.setattr(_reported.shutil, "which", lambda name: None)
    monkeypatch.setattr(_reported.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    assert _reported.foundry_root() is None


def test_foundry_profile_has_no_fixed_port():
    prof = profile("foundry-local")
    assert prof.id == "foundry-local" and prof.ports == () and prof.port_only
