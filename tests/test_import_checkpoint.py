"""`python -m oragon import <dir>`: the checkpoint front door.

The conversion itself is the engine's and is tested in its own crate; what
belongs to the Python layer is the routing: a directory converts before
the ordinary import flow, a missing engine is a clear refusal, and the
engine's stderr passes through the scrubber rather than reaching the
customer raw.
"""

import os
import struct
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


# -- choosing the level ------------------------------------------------------

#: What released engines answer when a level does not suit a model.
_REFUSAL = (
    "this model's architecture cannot be served correctly at $level: it loops "
    "when several requests run at once on a GPU. Use --quant-level q5_k_m or "
    "q8_0 (or auto)."
)


def _full_precision(path, file_type=1):
    """A model file with a header that says it is full precision."""
    key = b"general.file_type"
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, file_type)
    )
    return path


@pytest.fixture
def importing(tmp_path, monkeypatch):
    """Runs the import against a stand-in engine that turns `refused` levels
    away; returns (exit code, the levels asked for, the model folder)."""
    from oragon.local import engine as engine_mod
    from oragon.local import hardware

    cache = tmp_path / "cache"
    asked = tmp_path / "asked"
    monkeypatch.setattr(engine_mod, "model_cache_dir", lambda: cache)
    monkeypatch.setattr(hardware, "probe", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "recommend_level", lambda *a, **k: ("q4_k_m", "fits"))

    def run(quant, refused=(), error=_REFUSAL, file_type=1):
        stub = tmp_path / "engine"
        stub.write_text(
            "#!/bin/sh\n"
            'while [ $# -gt 0 ]; do\n'
            '  [ "$1" = "--quant-out" ] && out="$2"\n'
            '  [ "$1" = "--quant-level" ] && level="$2"\n'
            "  shift\n"
            "done\n"
            f'echo "$level" >> "{asked}"\n'
            f'case " {" ".join(refused)} " in *" $level "*) echo "{error}" >&2; exit 1;; esac\n'
            'echo stored > "$out"\n'
        )
        stub.chmod(0o755)
        monkeypatch.setattr(engine_mod, "_found_binary", lambda: stub)
        args = _args(_full_precision(tmp_path / "tuned-f16.gguf", file_type))
        args.quant = quant
        asked.unlink(missing_ok=True)
        code = _import_model(args)
        return code, asked.read_text().split() if asked.exists() else [], cache

    return run


posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="the stub engine is a shell script"
)


@posix_only
def test_auto_never_ends_on_a_level_the_engine_turned_away(importing, capsys):
    """`oragon import` with its default setting failed on some fine-tunes: the
    SDK picked q4_k_m, and the engine does not store that model there."""
    code, asked, cache = importing("auto", refused=["q4_k_m"])
    assert code == 0 and asked == ["q4_k_m", "q5_k_m"]
    assert [f.name for f in cache.iterdir()] == ["tuned-q5_k_m.gguf"], "named by what it holds"
    assert capsys.readouterr().out.strip().endswith("tuned-q5_k_m.gguf")


@posix_only
def test_auto_keeps_the_recommended_level_when_the_engine_takes_it(importing):
    code, asked, cache = importing("auto")
    assert code == 0 and asked == ["q4_k_m"]
    assert (cache / "tuned-q4_k_m.gguf").is_file()


@posix_only
def test_a_level_the_user_chose_is_refused_in_the_sdks_own_words(importing, caplog):
    code, asked, cache = importing("compact", refused=["q4_k_m"])
    assert code == 1 and asked == ["q4_k_m"], "a chosen level is never swapped quietly"
    message = caplog.records[-1].getMessage()
    assert "--quant balanced" in message and "--quant accurate" in message
    assert "--quant-level" not in message and "auto" not in message
    assert list(cache.iterdir()) == []


@posix_only
def test_any_other_failure_is_reported_once_not_retried(importing, caplog):
    code, asked, _ = importing("auto", refused=["q4_k_m"], error="the disk is full.")
    assert code == 1 and asked == ["q4_k_m"]
    assert "the disk is full. To import" in caplog.records[-1].getMessage()


@posix_only
def test_a_32_bit_float_file_is_optimized_too(importing):
    """Its number in the file format is 0, which once read as "not stated"."""
    code, asked, _ = importing("auto", file_type=0)
    assert code == 0 and asked == ["q4_k_m"]
