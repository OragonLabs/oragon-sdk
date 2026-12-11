"""`python -m oragon import <dir>`: the checkpoint front door.

The conversion itself is the engine's and is tested in its own crate; what
belongs to the Python layer is the routing: a directory converts before
the ordinary import flow, a missing engine is a clear refusal, and the
engine's stderr passes through the scrubber rather than reaching the
customer raw.
"""

import os
import sys
import types

import pytest

from oragon.__main__ import _import_model


def _args(file, name=None):
    return types.SimpleNamespace(file=str(file), name=name, force=False, quant="none")


def test_a_checkpoint_dir_without_an_engine_is_refused_with_a_way_forward(
    tmp_path, monkeypatch, caplog
):
    from oragon.local import engine as engine_mod

    monkeypatch.setattr(engine_mod, "_found_binary", lambda: None)
    checkpoint = tmp_path / "my-finetune"
    checkpoint.mkdir()
    assert _import_model(_args(checkpoint)) == 1
    message = " ".join(r.getMessage() for r in caplog.records)
    assert "training checkpoint" in message and "GGUF" in message


@pytest.mark.skipif(sys.platform == "win32", reason="the stub engine is a shell script")
def test_a_checkpoint_dir_converts_then_imports_and_cleans_up(tmp_path, monkeypatch):
    """The stub engine writes a minimal valid model file; the import must
    route through conversion, land the result in the cache under the
    directory's name, and leave no intermediate behind."""
    from oragon.local import engine as engine_mod

    # A fake engine binary: a script that honours --convert-out by writing
    # an empty-but-valid GGUF header (magic, version 3, 0 tensors, 0 keys).
    stub = tmp_path / "engine"
    stub.write_text(
        "#!/bin/sh\n"
        'out=""\n'
        'while [ $# -gt 0 ]; do [ "$1" = "--convert-out" ] && out="$2"; shift; done\n'
        "printf 'GGUF\\003\\000\\000\\000' > \"$out\"\n"
        "printf '\\000\\000\\000\\000\\000\\000\\000\\000' >> \"$out\"\n"
        "printf '\\000\\000\\000\\000\\000\\000\\000\\000' >> \"$out\"\n"
    )
    stub.chmod(0o755)
    monkeypatch.setattr(engine_mod, "_found_binary", lambda: stub)
    cache = tmp_path / "cache"
    monkeypatch.setattr(engine_mod, "model_cache_dir", lambda: cache)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()

    checkpoint = tmp_path / "my-finetune"
    checkpoint.mkdir()
    assert _import_model(_args(checkpoint)) == 0
    assert (cache / "my-finetune.gguf").is_file(), "converted model not in the cache"
    leftovers = list((tmp_path / "tmp").glob("oragon-*"))
    assert leftovers == [], f"intermediate not cleaned up: {leftovers}"


def test_an_import_works_in_a_private_folder_never_a_guessable_shared_one(tmp_path, monkeypatch):
    """Another user on the machine must not be able to plant files where an
    import fetches or converts: the folder is made private (0700) under a
    name nobody can guess."""
    import stat

    from oragon.local import download
    from oragon.local import engine as engine_mod

    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(engine_mod, "_found_binary", lambda: None)
    seen = []

    def fetch(repo, into):
        seen.append((into, stat.S_IMODE(into.parent.stat().st_mode)))
        into.mkdir()
        return into

    monkeypatch.setattr(download, "download_checkpoint", fetch)
    assert _import_model(_args("org/model")) == 1
    (into, mode), = seen
    assert into.parent.name.startswith("oragon-import-") and str(os.getpid()) not in into.parent.name
    assert mode == 0o700, oct(mode)
    assert not into.parent.exists(), "removed again"


def test_the_advised_name_loads_the_imported_file_even_beside_a_prefix_sibling(
    tmp_path, monkeypatch
):
    """The import says `use it as model="..."`; that name must load the file
    just imported. A third-party build sharing the prefix (found importing
    N-ATLaS beside a community GGUF of it) made the short name ambiguous."""
    from oragon.local import engine as engine_mod

    monkeypatch.setattr(engine_mod.config, "model_dir", str(tmp_path))
    ours = tmp_path / "N-ATLaS-q4_k_m.gguf"
    ours.write_bytes(b"")
    assert engine_mod._callable_name(ours) == "N-ATLaS"

    (tmp_path / "N-ATLaS.Q4_K_M.gguf").write_bytes(b"")
    name = engine_mod._callable_name(ours)
    assert name == "N-ATLaS-q4_k_m"
    assert engine_mod._find_model(name) == str(ours)
