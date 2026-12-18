"""Minimal GGUF metadata reader: just enough to tell raw from optimized.

Reads only the header's key-value section, never tensor data, so it is
instant on multi-GB files. Written defensively for untrusted files: every
length is bounded before it is trusted, skipping is by offset, and nothing
allocates in proportion to what the header claims: a string is remembered
by where it sits and read only when asked for.
"""

import functools
import mmap
import os
import struct
import typing
from pathlib import Path

# value-type id -> struct reader for fixed-size scalar values.
_SCALARS = {
    type_id: struct.Struct(fmt)
    for type_id, fmt in {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
    }.items()
}
_STRING = 8
_ARRAY = 9
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")

# A key or string value longer than this is not a real GGUF header.
_MAX_STRING = 1 << 20
_MAX_KVS = 1 << 16

#: general.file_type values that mean "full precision, not yet optimized
#: for serving": F32, F16 and BF16 in the format's stable numbering.
FULL_PRECISION_FILE_TYPES = {0: "F32", 1: "F16", 32: "BF16"}


class NotGGUF(ValueError):
    """The file does not carry the model-file header this SDK expects."""


class _Span(typing.NamedTuple):
    """Where a string value sits in the file."""

    offset: int
    length: int


class _Header:
    """A walk over the header held in memory, by offset: no seek or read per entry.

    Every read is bounds-checked against the buffer, so a header that claims
    more than the file holds ends the walk with `NotGGUF`, never a crash.
    """

    def __init__(self, buffer: typing.Any):
        self.buffer, self.at, self.end = buffer, 0, len(buffer)

    def take(self, reader: struct.Struct) -> typing.Any:
        if self.at + reader.size > self.end:
            raise NotGGUF("model file header ends prematurely")
        value = reader.unpack_from(self.buffer, self.at)[0]
        self.at += reader.size
        return value

    def skip(self, size: int) -> None:
        if self.at + size > self.end:
            raise NotGGUF("model file header ends prematurely")
        self.at += size

    def span(self) -> _Span:
        length = self.take(_U64)
        if length > _MAX_STRING:
            raise NotGGUF("model file header names an implausible string size")
        start = self.at
        self.skip(length)
        return _Span(start, length)

    def key(self) -> str:
        span = self.span()
        return bytes(self.buffer[span.offset:span.offset + span.length]).decode("utf-8", errors="replace")

    def skip_strings(self, count: int) -> None:
        """Past `count` strings (tokenizer vocabularies run to hundreds of thousands)."""
        buffer, at, end, unpack = self.buffer, self.at, self.end, _U64.unpack_from
        for _ in range(count):
            if at + 8 > end:
                raise NotGGUF("model file header ends prematurely")
            length = unpack(buffer, at)[0]
            if length > _MAX_STRING:
                raise NotGGUF("model file header names an implausible string size")
            at += 8 + length
        if at > end:
            raise NotGGUF("model file header ends prematurely")
        self.at = at

    def value(self, value_type: int) -> typing.Any:
        """One metadata value: strings as their span, arrays walked past and read as None."""
        if value_type in _SCALARS:
            return self.take(_SCALARS[value_type])
        if value_type == _STRING:
            return self.span()
        if value_type == _ARRAY:
            element_type = self.take(_U32)
            count = self.take(_U64)
            if element_type in _SCALARS:
                self.skip(count * _SCALARS[element_type].size)
            elif element_type == _STRING:
                self.skip_strings(count)
            else:
                # Nested arrays, in principle: element by element.
                for _ in range(count):
                    self.value(element_type)
            return None
        raise NotGGUF(f"model file header uses unknown value type {value_type}")


def _walk(path: str) -> typing.Tuple[typing.Dict[str, typing.Any], typing.Optional[NotGGUF]]:
    """Every header entry (strings as spans, arrays as None), and the fault that ended the walk early, if any.

    Entries read before a fault are kept, so a key that sits before a damaged
    part of the header is still found, exactly as a reader that stopped at it would.
    """
    found: typing.Dict[str, typing.Any] = {}
    with open(path, "rb") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            raise NotGGUF("not a model file this SDK can read (bad magic)")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            header = _Header(mapped)
            if mapped[:4] != b"GGUF":
                raise NotGGUF("not a model file this SDK can read (bad magic)")
            header.skip(4)
            version = header.take(_U32)
            if version not in (2, 3):
                raise NotGGUF(f"unsupported model file version {version}")
            header.take(_U64)  # tensor count
            kv_count = header.take(_U64)
            if kv_count > _MAX_KVS:
                raise NotGGUF("model file header names an implausible entry count")
            try:
                for _ in range(kv_count):
                    key = header.key()
                    found.setdefault(key, header.value(header.take(_U32)))
            except NotGGUF as fault:
                return found, fault
    return found, None


@functools.lru_cache(maxsize=16)
def _entries(path: str, _file: int, _size: int, _modified_ns: int) -> typing.Tuple[typing.Dict[str, typing.Any], typing.Optional[NotGGUF]]:
    """`_walk`, once per version of a file: its inode, size and modification time name the version."""
    return _walk(path)


def read_metadata(
    path: typing.Union[str, Path],
    keys: typing.Sequence[str],
) -> typing.Dict[str, typing.Any]:
    """The requested metadata keys present in `path`'s header.

    Raises `NotGGUF` for anything that is not a plausible model file. The
    header is read once per version of a file and kept, so asking again, for
    any keys, reads nothing.
    """
    path = os.fspath(path)
    status = os.stat(path)
    entries, fault = _entries(path, status.st_ino, status.st_size, status.st_mtime_ns)
    wanted = set(keys)
    found = {key: entries[key] for key in wanted if key in entries}
    if fault is not None and len(found) < len(wanted):
        raise fault
    spans = {key: value for key, value in found.items() if isinstance(value, _Span)}
    if spans:
        with open(path, "rb") as handle:
            for key, span in spans.items():
                handle.seek(span.offset)
                data = handle.read(span.length)
                if len(data) != span.length:
                    raise NotGGUF("model file header ends prematurely")
                found[key] = data.decode("utf-8", errors="replace")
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
