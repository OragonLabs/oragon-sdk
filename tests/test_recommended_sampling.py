"""What a model's publisher recommends, read out and never applied.

The distinction is the whole feature. Filling unset sampling parameters from a
checkpoint's own metadata is a thing other runtimes do, and it would be wrong
here: this engine answers at temperature 0 unless a caller asks otherwise, and
that default is load-bearing three times over: answers repeat, `reproducible`
means something, and the answer cache only stores what will answer the same way
twice. Adopting a publisher's 0.7 silently would take all three away from every
caller who never set a temperature.

So the advice is surfaced and the choice is left with the caller. These tests
pin both halves: the figures are the publishers' own, and nothing applies them.
"""

import json

import pytest

from oragon.local import download


def test_a_publisher_that_says_nothing_reports_nothing():
    """Absent is not "the same as ours".

    Microsoft publishes no sampling settings for either Phi model. Reporting
    our own defaults there would put words in their mouth.
    """
    assert download.recommended_sampling("phi-4-mini") == {}
    assert download.recommended_sampling("phi-4-14b") == {}
    assert download.recommended_sampling("a-model-nobody-has") == {}
    assert download.recommended_sampling(None) == {}
    assert download.recommended_sampling("") == {}


def test_a_converted_model_is_read_from_its_own_checkpoint(tmp_path, monkeypatch):
    """Bring-your-own models get this too, from the file they came with."""
    sources = tmp_path / "sources" / "my-model-7b-instruct-hf"
    sources.mkdir(parents=True)
    (sources / "generation_config.json").write_text(
        json.dumps({"temperature": 0.4, "top_p": 0.85, "repetition_penalty": 1.05})
    )
    monkeypatch.setattr(download, "model_cache_dir", lambda: tmp_path / "models")

    # The conversion's output file, not the upstream directory name.
    found = download.recommended_sampling("converted-my-model-7b.gguf")
    assert found == {"temperature": 0.4, "top_p": 0.85, "repeat_penalty": 1.05}


@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        "null",
        "[]",
        '"a string"',
        '{"temperature": "warm"}',
        '{"temperature": true}',
        "{}",
    ],
)
def test_metadata_we_did_not_write_is_never_trusted(content, tmp_path, monkeypatch):
    """Valid JSON of the wrong shape is the failure that actually happens.

    A checkpoint's metadata came from somewhere else. Every one of these must
    read as "nothing recommended" rather than raising into a doctor report or,
    worse, producing a repaired figure.
    """
    sources = tmp_path / "sources" / "odd-hf"
    sources.mkdir(parents=True)
    (sources / "generation_config.json").write_text(content)
    monkeypatch.setattr(download, "model_cache_dir", lambda: tmp_path / "models")

    assert download.recommended_sampling("odd") == {}


def test_nothing_applies_it():
    """The engine is never handed these figures.

    If this ever fails, the feature has quietly become the thing it was
    designed not to be, and every caller who never set a temperature has lost
    repeatable answers and a working answer cache.
    """
    import inspect

    from oragon.local import engine

    spawn = inspect.getsource(engine.LocalEngine)
    assert "recommended_sampling" not in spawn, (
        "the engine must not read a publisher's sampling settings: they are "
        "advice for the caller, not defaults for us"
    )
