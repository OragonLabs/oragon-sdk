"""Minimal GGUF metadata reader: just enough to tell raw from optimized.

Reads only the header's key-value section, never tensor data, so it is
instant on multi-GB files. Written defensively for untrusted files: every
length is bounded before it is trusted, skipping is by seek, and nothing
allocates in proportion to what the header claims.
"""

import struct
import typing
from pathlib import Path

# value-type id -> struct format for fixed-size scalar values.
_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
}
_STRING = 8
_ARRAY = 9

# A key or string value longer than this is not a real GGUF header.
_MAX_STRING = 1 << 20
_MAX_KVS = 1 << 16

#: general.file_type values that mean "full precision, not yet optimized
#: for serving": F32, F16 and BF16 in the format's stable numbering.
FULL_PRECISION_FILE_TYPES = {0: "F32", 1: "F16", 32: "BF16"}


class NotGGUF(ValueError):
    """The file does not carry the model-file header this SDK expects."""


def _read(handle: typing.BinaryIO, fmt: str) -> typing.Any:
    size = struct.calcsize(fmt)
    data = handle.read(size)
    if len(data) != size:
        raise NotGGUF("model file header ends prematurely")
    return struct.unpack(fmt, data)[0]


def _read_string(handle: typing.BinaryIO) -> str:
    length = _read(handle, "<Q")
    if length > _MAX_STRING:
        raise NotGGUF("model file header names an implausible string size")
    return handle.read(length).decode("utf-8", errors="replace")


def _skip_string(handle: typing.BinaryIO) -> None:
    length = _read(handle, "<Q")
    if length > _MAX_STRING:
        raise NotGGUF("model file header names an implausible string size")
    handle.seek(length, 1)


def _read_value(handle: typing.BinaryIO, value_type: int, want: bool) -> typing.Any:
    """Read (or seek past, when not `want`ed) one metadata value."""
    if value_type in _SCALARS:
        if want:
            return _read(handle, _SCALARS[value_type])
        handle.seek(struct.calcsize(_SCALARS[value_type]), 1)
        return None
    if value_type == _STRING:
        if want:
            return _read_string(handle)
        _skip_string(handle)
        return None
    if value_type == _ARRAY:
        element_type = _read(handle, "<I")
        count = _read(handle, "<Q")
        if element_type in _SCALARS:
            handle.seek(count * struct.calcsize(_SCALARS[element_type]), 1)
        else:
            # Strings (tokenizer vocabularies) or, in principle, nested
            # arrays: element by element; never wanted, always skipped.
            for _ in range(count):
                _read_value(handle, element_type, want=False)
        return None
    raise NotGGUF(f"model file header uses unknown value type {value_type}")


def read_metadata(
    path: typing.Union[str, Path],
    keys: typing.Sequence[str],
) -> typing.Dict[str, typing.Any]:
    """The requested metadata keys present in `path`'s header.

    Raises `NotGGUF` for anything that is not a plausible model file.
    Stops reading as soon as every requested key has been seen.
    """
    wanted = set(keys)
    found: typing.Dict[str, typing.Any] = {}
    with open(path, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise NotGGUF("not a model file this SDK can read (bad magic)")
        version = _read(handle, "<I")
        if version not in (2, 3):
            raise NotGGUF(f"unsupported model file version {version}")
        _tensor_count = _read(handle, "<Q")
        kv_count = _read(handle, "<Q")
        if kv_count > _MAX_KVS:
            raise NotGGUF("model file header names an implausible entry count")
        for _ in range(kv_count):
            key = _read_string(handle)
            value_type = _read(handle, "<I")
            value = _read_value(handle, value_type, want=key in wanted)
            if key in wanted:
                found[key] = value
                if len(found) == len(wanted):
                    break
    return found


def file_type(path: typing.Union[str, Path]) -> typing.Optional[int]:
    """The model's `general.file_type`, or None when the header omits it."""
    return read_metadata(path, ("general.file_type",)).get("general.file_type")


class Geometry(typing.NamedTuple):
    """The shape of a model, as far as capacity arithmetic cares.

    `key_length` and `value_length` are per head and kept apart because some
    architectures size them differently, and the cache holds both.
    """

    layers: int
    kv_heads: int
    key_length: int
    value_length: int
    #: The context the model was trained for: the ceiling on any request,
    #: whatever the machine has room for.
    train_context: typing.Optional[int]

    def cache_bytes_per_token(self, bytes_per_element: int = 2) -> int:
        """Bytes the cache grows by for each token held in context.

        Keys and values are stored separately for every layer and every
        key/value head, which is the whole of it. Grouped-query attention
        shows up here as a smaller `kv_heads` than the model has query
        heads, and is why a modern model's cache is a fraction of what the
        same size in the multi-head era would have cost.
        """
        return self.layers * self.kv_heads * (self.key_length + self.value_length) * bytes_per_element


#: Shape keys, minus the architecture prefix every one of them carries.
_SHAPE_KEYS = {
    "block_count": "layers",
    "attention.head_count": "heads",
    "attention.head_count_kv": "kv_heads",
    "attention.key_length": "key_length",
    "attention.value_length": "value_length",
    "embedding_length": "embedding",
    "context_length": "train_context",
}


def read_geometry(path: typing.Union[str, Path]) -> typing.Optional[Geometry]:
    """The shape of the model at `path`, or None when it cannot be read.

    Two passes over the header rather than one: the shape keys are prefixed
    with the architecture's own name, so the name has to be read before the
    keys can be named. Both passes stop as soon as they have what they came
    for, and `general.architecture` is the first entry in every file we have
    seen, so the first pass reads a few dozen bytes.

    A model whose header will not give this up is not an error. Its size is
    then estimated from the file size alone.
    """
    try:
        architecture = read_metadata(path, ("general.architecture",)).get(
            "general.architecture"
        )
        if not isinstance(architecture, str) or not architecture:
            return None
        keys = {f"{architecture}.{key}": field for key, field in _SHAPE_KEYS.items()}
        raw = read_metadata(path, tuple(keys))
    except (OSError, NotGGUF, struct.error):
        return None

    found = {
        keys[key]: value
        for key, value in raw.items()
        if isinstance(value, int) and value > 0
    }
    return _assemble(found)


def _assemble(found: typing.Dict[str, int]) -> typing.Optional[Geometry]:
    """Turn what the header offered into a geometry, or None if it is short.

    Two fields are commonly absent and both have a defined fallback: a model
    that does not say how many key/value heads it has has one per query head
    (no grouping), and one that does not state a head width has the width
    that divides its embedding evenly.
    """
    layers = found.get("layers")
    heads = found.get("heads")
    if not layers or not heads:
        return None

    embedding = found.get("embedding")
    default_width = embedding // heads if embedding else None
    key_length = found.get("key_length") or default_width
    value_length = found.get("value_length") or default_width
    if not key_length or not value_length:
        return None

    return Geometry(
        layers=layers,
        kv_heads=found.get("kv_heads", heads),
        key_length=key_length,
        value_length=value_length,
        train_context=found.get("train_context"),
    )


__all__ = [
    "FULL_PRECISION_FILE_TYPES",
    "Geometry",
    "NotGGUF",
    "file_type",
    "read_geometry",
    "read_metadata",
]
