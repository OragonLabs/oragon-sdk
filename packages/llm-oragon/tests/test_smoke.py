"""The plugin imports, registers its hook, and finds nothing when told not to look."""

import pytest

pytest.importorskip("llm")


def test_reexports_the_sdk_plugin(monkeypatch):
    from oragon.integrations import llm_plugin as inside

    import llm_oragon

    assert llm_oragon.register_models is inside.register_models
    monkeypatch.setenv("ORAGON_LLM_DISCOVER", "0")
    registered = []
    llm_oragon.register_models(registered.append)
    assert registered == []
