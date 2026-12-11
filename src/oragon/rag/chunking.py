"""Chunking with span tracking: the citation property everything rests on.

Every chunk records exactly where in the source document it came from, and
`chunk.text == document[chunk.start:chunk.end]` holds by construction: the
chunk *is* the span, never a cleaned-up copy of it. That is what lets a
grounded answer point at real character offsets a reviewer can open and
check, instead of at "somewhere in the document".
"""

import typing

_DEFAULT_CHUNK_CHARS = 1600
_DEFAULT_OVERLAP_CHARS = 200


class Chunk(typing.NamedTuple):
    """One retrievable span of a source document."""

    text: str
    start: int
    end: int
    source: str


class CorruptIndexError(ValueError):
    """A saved index could not be read back.

    Raised by `BM25Store.load` and `VectorStore.load`. It is a `ValueError`,
    so existing callers that already catch one keep working, and it always
    names the file. The caller has to know *which* index to rebuild, and a
    bare "Expecting value: line 1 column 1" does not tell them.
    """


def chunks_from_payload(rows: typing.Any, path: typing.Any) -> typing.List["Chunk"]:
    """Rebuild chunks from what was on disk, refusing anything malformed.

    A saved index is written by the customer's own process, so every way a
    write can be interrupted is a way this file can come back: truncated by a
    full disk, half-written when the process was killed, or hand-edited. None
    of those may reach the caller as a JSONDecodeError from the json module or
    a TypeError from unpacking a row: both name our internals and neither
    says which file to rebuild.

    Silence is the other half. A payload of `[]` would otherwise load as an
    empty index and search forever returning nothing, and rows with
    wrong-typed fields would build a Chunk that failed later, somewhere the
    caller could not connect back to the file. An index with no chunks in it is a corrupt
    index, and it is refused here rather than discovered three calls later.
    """
    if not isinstance(rows, list):
        raise CorruptIndexError(
            f"{path}: saved index is not a list of chunks (found "
            f"{type(rows).__name__}). Rebuild the index from the source documents."
        )
    if not rows:
        raise CorruptIndexError(
            f"{path}: saved index contains no chunks. It was most likely "
            "truncated by an interrupted write. Rebuild it from the source "
            "documents."
        )

    chunks = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise CorruptIndexError(
                f"{path}: entry {position} is a {type(row).__name__}, not a chunk. "
                "Rebuild the index from the source documents."
            )
        missing = [field for field in Chunk._fields if field not in row]
        if missing:
            raise CorruptIndexError(
                f"{path}: entry {position} is missing {', '.join(missing)}. "
                "Rebuild the index from the source documents."
            )
        try:
            chunk = Chunk(
                text=str(row["text"]),
                start=int(row["start"]),
                end=int(row["end"]),
                source=str(row["source"]),
            )
        except (TypeError, ValueError) as exc:
            raise CorruptIndexError(
                f"{path}: entry {position} has a field of the wrong type ({exc}). "
                "Rebuild the index from the source documents."
            ) from None
        if row["text"] is None or row["source"] is None:
            raise CorruptIndexError(
                f"{path}: entry {position} has an empty text or source. "
                "Rebuild the index from the source documents."
            )
        chunks.append(chunk)
    return chunks


def _break_before(text: str, start: int, limit: int) -> int:
    """The best position to end a chunk that begins at `start`, at or before
    `limit`. Prefers a paragraph break, then a sentence end, then whitespace,
    then gives up and cuts hard: a chunk must always make progress."""
    window = text[start:limit]
    for marker, keep_marker in (("\n\n", False), (". ", True), ("\n", False), (" ", False)):
        found = window.rfind(marker)
        # Ignore a break in the first tenth of the window: honouring it would
        # produce slivers and defeat the size budget.
        if found > len(window) // 10:
            return start + found + (len(marker) if keep_marker else 0)
    return limit


def chunk_text(
    text: str,
    *,
    source: str = "",
    chunk_chars: int = _DEFAULT_CHUNK_CHARS,
    overlap_chars: int = _DEFAULT_OVERLAP_CHARS,
) -> typing.List[Chunk]:
    """Split `text` into overlapping chunks with exact source spans.

    Splits prefer paragraph boundaries, then sentence ends, then whitespace.
    Consecutive chunks overlap by roughly `overlap_chars`, so a fact that
    straddles a boundary is whole in at least one chunk.
    """
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    if overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be smaller than chunk_chars")

    chunks: typing.List[Chunk] = []
    position = 0
    length = len(text)
    while position < length:
        if length - position <= chunk_chars:
            end = length
        else:
            end = _break_before(text, position, position + chunk_chars)
        piece = text[position:end]
        if piece.strip():
            chunks.append(Chunk(text=piece, start=position, end=end, source=source))
        if end >= length:
            break
        # Step back for overlap, but never far enough to lose progress.
        position = max(end - overlap_chars, position + 1)
    return chunks


__all__ = ["Chunk", "chunk_text"]
