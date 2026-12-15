"""Document ingestion: files in, span-tracked chunks in a store out.

Text and Markdown need nothing. PDF needs `pypdf` 6.21.2 or newer, imported
only when a PDF actually arrives, so the SDK's own dependency list stays flat;
the error when it is missing names the fix rather than the symptom. PDFs are
read with their layout kept, page by page.

With Docling installed (`pip install "oragon[docling]"`, Python 3.10 or
newer), PDF, Word (.docx) and HTML files are read through it instead, which
keeps tables as tables. Without it, reading is exactly as above.
"""

import importlib.util
import re
import threading
import typing
from dataclasses import dataclass
from pathlib import Path

from .._core.api_error import ApiError
from .._logging import logger as _root_logger
from .chunking import chunk_text

log = _root_logger.getChild("rag")

# The oldest pypdf read here: earlier releases have known flaws in parsing
# hostile PDFs (unbounded loops and memory on crafted files).
_MIN_PYPDF = (6, 21, 2)

# Ceilings on what one document may cost to read. Far above any real
# report, manual or book; a file past them is refused by name rather than
# read into memory whole.
_MAX_TEXT_BYTES = 64 * 1024 * 1024
_MAX_PDF_BYTES = 512 * 1024 * 1024
_MAX_PDF_PAGES = 10_000


def _too_large(path: Path, size: int, limit: int) -> ApiError:
    return ApiError(
        body=(
            f"{path} is {size / 1_048_576:.0f} MB; documents over "
            f"{limit // 1_048_576} MB are not read. Split it into smaller files."
        )
    )


def _read_text(path: Path) -> str:
    # At most the ceiling plus one byte is ever read, so an endless or
    # enormous file cannot fill memory before it is refused.
    with open(path, "rb") as source:
        data = source.read(_MAX_TEXT_BYTES + 1)
    if len(data) > _MAX_TEXT_BYTES:
        raise _too_large(path, max(path.stat().st_size, len(data)), _MAX_TEXT_BYTES)
    return data.decode("utf-8", errors="replace")


def _version_tuple(text: str) -> typing.Tuple[int, ...]:
    # "6.21.2" -> (6, 21, 2); "7.0.0rc1" -> (7, 0, 0); unreadable -> ().
    parts = []
    for piece in text.split(".")[:3]:
        leading = re.match(r"\d+", piece)
        if leading is None:
            break
        parts.append(int(leading.group(0)))
    return tuple(parts)


def _require_pypdf() -> None:
    install = 'pip install -U pypdf  (or pip install -U "oragon[pdf]")'
    try:
        import pypdf
    except ImportError:
        raise ApiError(
            body="reading PDFs needs the pypdf package, 6.21.2 or newer:  " + install
        ) from None
    found = str(getattr(pypdf, "__version__", ""))
    if _version_tuple(found) < _MIN_PYPDF:
        raise ApiError(
            body=(
                f"reading PDFs needs pypdf 6.21.2 or newer; this environment has "
                f"{found or 'an unknown version'}:  {install}"
            )
        )


@dataclass(frozen=True)
class Page:
    """One page of a document, as `read_pages` returns it.

    `number` counts from 1, as a PDF viewer does. `name` is the page's own
    heading when it prints one plainly (a product, a property, a chapter),
    else "". `text` keeps the page's layout: table rows come out as
    `label: value` lines, split words are joined, and the printed page
    number is left out. A page that is only pictures has empty `text`, so
    an answer can say which pages it could not read.
    """

    number: int
    name: str
    text: str


# What Docling reads better than the built-in readers.
_DOCLING_SUFFIXES = (".pdf", ".docx", ".html", ".htm")
_docling_lock = threading.Lock()
_docling_converter: typing.Any = None


def _docling_installed() -> bool:
    try:
        return importlib.util.find_spec("docling") is not None
    except (ImportError, ValueError):
        return False


def _first_heading(markdown: str) -> str:
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
        if stripped:
            return ""
    return ""


def _read_with_docling(path: Path) -> typing.Optional[typing.List[Page]]:
    """The document's pages as Docling reads them, or None to read it the
    built-in way. Docling reads the file where it is; nothing is written
    beside it."""
    global _docling_converter
    try:
        with _docling_lock:
            if _docling_converter is None:
                from docling.document_converter import DocumentConverter

                _docling_converter = DocumentConverter()
            converter = _docling_converter
        document = converter.convert(str(path)).document
        count = 0
        if path.suffix.lower() == ".pdf" and callable(getattr(document, "num_pages", None)):
            count = int(document.num_pages() or 0)
        if count > _MAX_PDF_PAGES:
            return None  # the built-in reader refuses it by name
        if count > 0:
            pages = []
            for number in range(1, count + 1):
                text = document.export_to_markdown(page_no=number).strip()
                pages.append(Page(number, _first_heading(text), text))
            return pages
        text = document.export_to_markdown().strip()
        return [Page(1, _first_heading(text), text)]
    except Exception as exc:  # noqa: BLE001 - any Docling failure falls back
        log.warning("could not read %s with Docling (%s); reading it the built-in way", path, exc)
        return None


def read_pages(path: typing.Union[str, Path]) -> typing.List[Page]:
    """A document's text page by page.

    A PDF gives one `Page` per page; any other file is read as text and
    gives a single page. Reading never changes, copies or moves the file.
    With Docling installed, PDF, Word and HTML files are read through it,
    and keep their tables.

        for page in read_pages("report.pdf"):
            if not page.text:
                print(f"page {page.number} is pictures only")
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in _DOCLING_SUFFIXES and _docling_installed():
        size = path.stat().st_size
        if size > _MAX_PDF_BYTES:
            raise _too_large(path, size, _MAX_PDF_BYTES)
        pages = _read_with_docling(path)
        if pages is not None:
            return pages
    if suffix != ".pdf":
        return [Page(1, "", _read_text(path))]
    size = path.stat().st_size
    if size > _MAX_PDF_BYTES:
        raise _too_large(path, size, _MAX_PDF_BYTES)
    _require_pypdf()
    from ._pdf import read_pdf

    pages = read_pdf(str(path), max_pages=_MAX_PDF_PAGES)
    if pages is None:
        raise ApiError(
            body=(
                f"{path} has more than {_MAX_PDF_PAGES:,} pages, which is more "
                "than one document is read for. Split it into smaller files."
            )
        )
    return [Page(number, name, text) for number, name, text in pages]


def read_document(path: typing.Union[str, Path]) -> str:
    """The text of one document, as one string.

    `.pdf` gives its pages' text (as `read_pages` reads it) joined by blank
    lines, so page boundaries look like paragraph boundaries to the chunker;
    anything else is read as text.
    """
    return "\n\n".join(page.text for page in read_pages(path) if page.text)


def ingest(
    paths: typing.Iterable[typing.Union[str, Path]],
    store: typing.Any,
    *,
    chunk_chars: int = 1600,
    overlap_chars: int = 200,
) -> int:
    """Read, chunk and add every document to `store`; return chunks added.

    `store` is anything with `add(chunks)`: `MemoryRetriever`, the built-in
    `BM25Store`, `EngineRetriever` or a vector-database adapter. Each chunk's `source` is the path it came from,
    so answers can cite `file:start-end` spans a reviewer can open.
    """
    added = 0
    for path in paths:
        text = read_document(path)
        chunks = chunk_text(
            text, source=str(path), chunk_chars=chunk_chars, overlap_chars=overlap_chars
        )
        store.add(chunks)
        added += len(chunks)
        log.info("ingested %s: %d chunks", path, len(chunks))
    return added


__all__ = ["Page", "ingest", "read_document", "read_pages"]
