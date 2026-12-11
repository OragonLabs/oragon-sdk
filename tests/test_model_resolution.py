"""Which file a model name resolves to, and what the file says about itself.

Both properties here were defects that presented as "the model got worse",
never as anything pointing at resolution:

- a name is matched as a filename *prefix*, so several files can answer to
  one name. Serving whichever sorted first meant a model name loading a
  3-bit rung and `phi-4-mini` loading the reasoning model, silently.
- whether a model reasons was decided by looking for a family string in its
  filename, so renaming a file (exactly what `oragon import --name` does)
  stopped the SDK budgeting for reasoning and returned empty replies.

The fixture writes real bytes only where the header has to be read; the
resolution tests need nothing but filenames.
"""

from pathlib import Path

import pytest

from oragon.local import engine as engine_mod
from oragon.local.errors import AmbiguousModelError


@pytest.fixture
def models(tmp_path, monkeypatch):
    """An empty model directory that `_find_model` will search."""
    monkeypatch.setattr(engine_mod, "_model_dirs", lambda: [tmp_path])
    return tmp_path


def _touch(directory, name):
    path = directory / name
    path.write_bytes(b"")
    return path


# --- which file answers to a name -------------------------------------------

def test_one_match_resolves(models):
    _touch(models, "phi-4-mini-instruct-q4_k_m.gguf")
    assert engine_mod._find_model("phi-4-mini").endswith("instruct-q4_k_m.gguf")


def test_two_models_under_one_prefix_is_an_error_not_a_guess(models):
    """The whole point: `phi-4-mini` must not quietly become the reasoning
    model because it sorts second. Both names appear in the message, because
    a caller cannot fix what the error will not name."""
    _touch(models, "phi-4-mini-instruct-q4_k_m.gguf")
    _touch(models, "phi-4-mini-reasoning-q4_k_m.gguf")
    with pytest.raises(AmbiguousModelError) as caught:
        engine_mod._find_model("phi-4-mini")
    body = str(caught.value.body)
    assert "phi-4-mini-instruct-q4_k_m.gguf" in body
    assert "phi-4-mini-reasoning-q4_k_m.gguf" in body


def test_an_exact_name_is_never_ambiguous(models):
    """A file named for the model asked for is what was asked for, however
    many longer siblings share its prefix."""
    _touch(models, "phi-4-mini.gguf")
    _touch(models, "phi-4-mini-reasoning-q4_k_m.gguf")
    assert Path(engine_mod._find_model("phi-4-mini")).name == "phi-4-mini.gguf"


def test_the_same_model_sealed_and_plain_is_not_a_conflict(models):
    """`x.agm` beside `x.gguf` is one model in two forms, and the plain one
    wins so development trees keep loading instantly."""
    _touch(models, "solo.gguf")
    _touch(models, "solo.agm")
    assert engine_mod._find_model("solo").endswith(".gguf")


def test_a_name_matching_nothing_still_returns_none(models):
    assert engine_mod._find_model("absent") is None


# --- what the file says about itself ----------------------------------------

def test_a_renamed_reasoning_model_is_still_recognised(models, monkeypatch):
    """`oragon import my-tune.gguf --name assistant` used to be enough to lose
    the reasoning budget: the name no longer matched a family, so the model
    reasoned, ran out of room, and returned nothing. The header is read now."""
    from oragon.local import tools

    _touch(models, "assistant.gguf")
    monkeypatch.setattr(
        tools, "_traits_of_file", lambda path: (True, True)
    )
    assert tools.reasons_natively("assistant") is True
    assert tools.can_suppress_thinking("assistant") is True


def test_a_model_not_on_disk_falls_back_to_its_name(models):
    """A catalog name about to be downloaded has no header to read yet."""
    from oragon.local import tools

    assert tools.reasons_natively("qwen3-8b-standard") is True
    assert tools.can_suppress_thinking("qwen3-8b-standard") is True
    assert tools.reasons_natively("qwen2.5-1.5b") is False


def test_a_file_that_declares_nothing_falls_back_to_its_name(models, monkeypatch):
    """Not every GGUF carries a chat template; the family lists stay the
    backstop rather than a header-less file reading as 'does not reason'."""
    from oragon.local import tools

    _touch(models, "qwen3-custom.gguf")
    monkeypatch.setattr(tools, "_traits_of_file", lambda path: None)
    assert tools.reasons_natively("qwen3-custom") is True
