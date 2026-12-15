"""`python -m oragon doctor` on other model servers: finding them, saying
what each can do, and one fix-it line for each usual failure.

Every server is `fake_openai_server.FakeServer` on 127.0.0.1; discovery is
pointed at its port. No engine and no model is started.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import _doctor, _doctor_servers  # noqa: E402
from oragon.runtimes import _discover, _profiles  # noqa: E402


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    # Never this machine's real network address: only the fake answers.
    monkeypatch.setattr(_doctor_servers, "_lan_addresses", list)
    monkeypatch.setattr(_doctor_servers, "_in_container", lambda: False)
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def only(monkeypatch):
    """Point discovery at these fakes' ports and nowhere else."""
    def point(*fakes):
        monkeypatch.setattr(_discover, "_candidates", lambda: [("127.0.0.1", f.port) for f in fakes])
    return point


@pytest.fixture
def ollama():
    fake = FakeServer(flavor="ollama", models=["qwen2.5:1.5b"], capabilities=["completion", "tools"])
    yield fake
    fake.close()


def test_a_running_server_is_found_with_what_it_can_do(only, ollama):
    only(ollama)
    report = _doctor_servers.check()
    assert report["problem"] is None
    (entry,) = report["found"]
    assert entry["runtime"] == "ollama" and entry["version"] == "0.40.19"
    assert entry["models"] == ["qwen2.5:1.5b"]
    assert "tools" in entry["can"] and "JSON schemas" in entry["can"]
    assert any("forced tool choice" in item for item in entry["lacks"])
    assert entry["warnings"] == [] and entry["fixes"] == []
    text = "\n".join(_doctor_servers.lines(report))
    assert "Ollama 0.40.19" in text and "can: tools" in text and "context 4,096 tokens (assumed)" in text


def test_nothing_found_says_start_one_or_pass_base_url(only):
    only()
    report = _doctor_servers.check()
    assert report["found"] == [] and "no model server" in report["problem"]
    assert any("--base-url" in fix and "base_url=" in fix for fix in report["fixes"])
    assert not any("host.docker.internal" in fix for fix in report["fixes"])


def test_inside_a_container_the_fix_names_the_host(only, monkeypatch):
    only()
    monkeypatch.setattr(_doctor_servers, "_in_container", lambda: True)
    assert any("host.docker.internal" in fix for fix in _doctor_servers.check()["fixes"])


def test_a_localhost_address_inside_a_container_points_at_the_host(monkeypatch):
    monkeypatch.setattr(_doctor_servers, "_in_container", lambda: True)
    monkeypatch.setattr(_discover, "_in_container", lambda: True)
    report = _doctor_servers.check("http://localhost:9/v1")
    assert "nothing is listening" in report["problem"]
    assert any("http://host.docker.internal:9/v1" in fix for fix in report["fixes"])


def test_nothing_listening_at_a_given_address():
    report = _doctor_servers.check("http://127.0.0.1:9")
    assert report["found"] == [] and report["problem"] == "nothing is listening at 127.0.0.1:9"
    assert any("start the server" in fix for fix in report["fixes"])


def test_a_model_that_was_never_pulled(only, ollama):
    only(ollama)
    (entry,) = _doctor_servers.check(model="llama3.2")["found"]
    assert "does not have llama3.2" in entry["warnings"]
    assert "ollama pull llama3.2" in entry["fixes"]


def test_a_model_named_without_its_tag_is_found(only):
    fake = FakeServer(flavor="ollama", models=["llama3:latest"])
    try:
        only(fake)
        (entry,) = _doctor_servers.check(model="llama3")["found"]
        assert entry["warnings"] == []
    finally:
        fake.close()


def test_a_server_with_no_model_says_how_to_get_one(only):
    fake = FakeServer(flavor="ollama", models=[])
    try:
        only(fake)
        (entry,) = _doctor_servers.check()["found"]
        assert "lists no model" in entry["warnings"] and "ollama pull NAME" in entry["fixes"]
    finally:
        fake.close()


def test_the_native_path_instead_of_v1_is_named(ollama):
    report = _doctor_servers.check(ollama.root + "/api")
    (entry,) = report["found"]
    assert any(f"{ollama.root}/v1, not {ollama.root}/api" in fix for fix in entry["fixes"])
    assert "lists no model" not in entry["warnings"]


def test_a_given_address_with_the_right_path_is_clean(ollama):
    (entry,) = _doctor_servers.check(ollama.root + "/v1")["found"]
    assert entry["fixes"] == [] and entry["base_url"] == ollama.root + "/v1"


def test_a_server_open_to_the_network_with_no_key_is_a_warning(only, ollama, monkeypatch):
    only(ollama)
    # Stand the fake's own address in for this machine's network address.
    monkeypatch.setattr(_doctor_servers, "_lan_addresses", lambda: ["127.0.0.1"])
    report = _doctor_servers.check()
    (entry,) = report["found"]
    assert entry["exposed_without_key"] == f"127.0.0.1:{ollama.port}"
    assert any("with no key" in w and "anyone" in w for w in entry["warnings"])
    assert any("OLLAMA_HOST=127.0.0.1" in fix for fix in entry["fixes"])
    assert "WARNING: answers at" in "\n".join(_doctor_servers.lines(report))


def test_a_runtime_without_its_own_hint_gets_the_general_one(only, monkeypatch):
    fake = FakeServer(flavor="generic", models=["m"])
    try:
        only(fake)
        monkeypatch.setattr(_doctor_servers, "_lan_addresses", lambda: ["127.0.0.1"])
        (entry,) = _doctor_servers.check()["found"]
        assert "bind it to 127.0.0.1, or make it ask for a key" in entry["fixes"]
    finally:
        fake.close()


def test_a_model_that_fell_back_to_the_cpu(only, capsys):
    fake = FakeServer(flavor="ollama", models=["big", "small"], loaded=[
        {"name": "big", "size": 1000, "size_vram": 600},
        {"name": "small", "size": 100, "size_vram": 0},
        {"name": "fits", "size": 100, "size_vram": 100},
        "not a row",
    ])
    try:
        only(fake)
        report = _doctor_servers.check()
        placement = {row["model"]: row["cpu_share"] for row in report["found"][0]["placement"]}
        assert placement == {"big": 0.4, "small": 1.0, "fits": 0.0}
        hardware = _doctor._hardware({"available": False}, {"card": False}, 8 * 1024**3, report)
        assert {(r["model"], r["cpu_share"]) for r in hardware["cpu_fallback"]} == {("big", 0.4), ("small", 1.0)}
        _doctor._emit_hardware(hardware)
        text = capsys.readouterr().out
        assert "small on Ollama runs entirely on the CPU" in text and "big on Ollama runs 40% on the CPU" in text
    finally:
        fake.close()


def test_hardware_readout_names_the_gpu(monkeypatch):
    nothing = {"found": []}
    measured = _doctor._hardware({"available": True, "device": "Apple M4 (Metal)"}, {}, 1, nothing)
    assert measured["gpu_found"] and measured["gpu"] == "Apple M4 (Metal)"
    assert _doctor._hardware({}, {"card": True}, 1, nothing)["gpu"] == "NVIDIA card"
    monkeypatch.setattr(_doctor.sys, "platform", "linux")
    none = _doctor._hardware({"available": True, "device": "CPU"}, {"card": False}, 5, nothing)
    assert none["gpu_found"] is False and none["free_memory_bytes"] == 5
    unused = _doctor._hardware({"available": True, "device": "CPU", "unused_gpu": {"card": "T4", "reason": "x"}},
                               {"card": True}, 5, nothing)
    assert unused["cpu_fallback"][0]["where"] == "Oragon engine"


@pytest.fixture
def no_engine(monkeypatch):
    from oragon.local import engine

    monkeypatch.setattr(engine, "_found_binary", lambda: None)


#: Every key `doctor --json` had before the servers section: kept, never renamed.
_EARLIER_KEYS = {
    "sdk_version", "protocol_version", "python", "platform", "ram_total_bytes", "ram_available_bytes",
    "engine_binary", "models", "speech", "gpu_memory", "capacity", "gpu_backend", "nvidia",
    "shared_engine", "saved_state", "license", "config",
}


def test_json_keeps_every_earlier_key_and_adds_servers(no_engine, ollama, capsys):
    code = _doctor.run(as_json=True, base_url=ollama.root)
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert _EARLIER_KEYS <= set(report)
    assert report["servers"]["found"][0]["runtime"] == "ollama"
    assert set(report["hardware"]) >= {"gpu_found", "gpu", "free_memory_bytes", "cpu_fallback"}


def test_text_report_and_exit_code_follow_the_address_given(no_engine, ollama, capsys):
    assert _doctor.run(base_url=ollama.root) == 0
    out = capsys.readouterr().out
    assert "servers    1 found at " + ollama.root in out and "hardware   GPU:" in out
    assert "engine " in out  # the engine checks are still there
    assert _doctor.run(base_url="http://127.0.0.1:9") == 1
    assert "nothing is listening at 127.0.0.1:9" in capsys.readouterr().out


def test_command_line_options(no_engine, ollama, capsys):
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--hash", action="store_true")
    _doctor.add_arguments(parser)
    args = parser.parse_args(["--json", "--base-url", ollama.root, "--model", "nope"])
    assert _doctor.run_from_args(args) == 0
    entry = json.loads(capsys.readouterr().out)["servers"]["found"][0]
    assert "ollama pull nope" in entry["fixes"]


def test_a_broken_runtime_profile_hint_is_ignored(tmp_path, monkeypatch):
    folder = tmp_path / "profiles"
    folder.mkdir()
    (folder / "ollama.json").write_text(json.dumps({"id": "ollama", "hints": {"get_model": 3, "bind_local": "x"}}))
    monkeypatch.setenv("ORAGON_RUNTIME_PROFILES", str(folder))
    _profiles._reset_for_tests()
    assert dict(_profiles.profile("ollama").hints) == {"bind_local": "x"}
