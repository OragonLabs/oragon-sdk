"""`oragon.runtimes.contract`: the checks a contributor runs against a
server before sending a runtime profile.

Every server is `fake_openai_server.FakeServer` on 127.0.0.1, scripted
with the replies each check needs, in the order the checks run: chat,
streaming, JSON schema, tools (reasoning and context size send nothing;
the unknown-model check is answered by the fake itself).
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon.local.errors import ServerNotRunningError  # noqa: E402
from oragon.runtimes import _profiles, contract  # noqa: E402

_CALL = [{"id": "c1", "type": "function", "function": {"name": "echo", "arguments": "{\"word\": \"hello\"}"}}]


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    monkeypatch.delenv("ORAGON_RUNTIME_PROFILES", raising=False)
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def fakes():
    made = []

    def make(**kw):
        fake = FakeServer(**kw)
        made.append(fake)
        return fake

    yield make
    for fake in made:
        fake.close()


def _script_good(fake):
    fake.reply("OK", reasoning_content="The user wants OK.")
    fake.stream([{"content": "O"}, {"content": "K", "finish_reason": "stop"}], usage={"prompt_tokens": 3, "completion_tokens": 2})
    fake.reply('{"ok": true}')
    fake.reply(None, tool_calls=_CALL)


def test_a_well_behaved_server_passes_every_check(fakes):
    fake = fakes(flavor="llamacpp", models=["small"], strict_models=True, n_ctx=8192)
    _script_good(fake)
    result = contract.run(fake.root)
    statuses = {c.name: c.status for c in result.checks}
    assert statuses == {
        "models": "PASS", "chat": "PASS", "streaming": "PASS", "json_schema": "PASS",
        "tools": "PASS", "reasoning": "PASS", "context_size": "PASS", "unknown_model": "PASS",
    }
    assert result.passed and result.runtime == "llamacpp" and result.model == "small"
    assert "reasoning_content" in result.check("reasoning").detail
    assert "8,192" in result.check("context_size").detail
    assert "usage at the end: yes" in result.check("streaming").detail
    assert result.disagreements == ()
    json.dumps(result.to_dict())  # attachable as it is


def test_a_server_that_answers_any_model_name_fails_that_check(fakes):
    fake = fakes(flavor="llamacpp", models=["small"])
    _script_good(fake)
    check = contract.run(fake.root).check("unknown_model")
    assert check.status == contract.FAIL and "does not have" in check.detail


def test_a_refused_schema_fails_and_disagrees_with_the_profile(fakes):
    fake = fakes(flavor="llamacpp", models=["small"], strict_models=True)
    fake.reply("OK")
    fake.stream([{"content": "OK", "finish_reason": "stop"}])
    fake.fail(400, {"error": {"message": "json_schema is not supported"}})
    fake.reply("I would call echo.")
    result = contract.run(fake.root, model="small")
    assert result.check("json_schema").status == contract.FAIL
    assert not result.passed
    assert {"feature": "json_schema", "profile": True, "observed": False, "check": "json_schema"} in result.disagreements
    # Accepted tools without a call is the model's choice, not a failure.
    assert result.check("tools").status == contract.PASS
    assert "without calling" in result.check("tools").detail
    assert result.check("reasoning").status == contract.SKIP


def test_reasoning_in_a_field_the_profile_does_not_list_fails(fakes):
    fake = fakes(flavor="llamacpp", models=["small"], strict_models=True)
    fake.reply("OK", reasoning_text="thinking")
    check = contract.run(fake.root).check("reasoning")
    assert check.status == contract.FAIL and "reasoning_text" in check.detail


def test_a_server_that_reports_no_context_size_fails_that_check(fakes):
    fake = fakes(flavor="generic", models=["small"], strict_models=True)
    _script_good(fake)
    check = contract.run(fake.root).check("context_size")
    assert check.status == contract.FAIL and "context_source" in check.detail


def test_no_model_skips_the_rest(fakes):
    fake = fakes(models=[])
    result = contract.run(fake.root)
    assert result.check("models").status == contract.FAIL
    assert {c.status for c in result.checks if c.name != "models"} == {contract.SKIP}


def test_nothing_running_is_the_typed_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(ServerNotRunningError):
        contract.run(f"http://127.0.0.1:{port}")


def test_the_module_tells_a_contributor_what_to_do():
    doc = contract.__doc__ or ""
    assert "Adding a runtime profile" in doc and "--report" in doc
    for name in ("models", "chat", "streaming", "json_schema", "tools", "reasoning", "context_size", "unknown_model"):
        assert f"``{name}``" in doc
