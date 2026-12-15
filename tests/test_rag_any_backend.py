"""Document answers on any server, and checking citations with no model.

Runs against `fake_openai_server.FakeServer`: what is checked is the SDK's
half. Ingest reads files in place, retrieval works with or without an
embedding model on the server, citations point at exact spans, a refusal is
a refusal, and `verify_citations` sorts supported from unsupported and
made-up citations on any text.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import Oragon  # noqa: E402
from oragon.local.errors import ModelNotFoundError  # noqa: E402
from oragon.rag import (  # noqa: E402
    BM25Store,
    Chunk,
    DocumentQA,
    MemoryRetriever,
    ScoredChunk,
    ingest,
    read_pages,
    verify_citations,
)
import importlib  # noqa: E402

ingest_module = importlib.import_module("oragon.rag.ingest")
from oragon.rag.qa import Answer, _close_enough  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402

HANDBOOK = (
    "Leave policy. Every new employee gets 25 days of paid leave a year, "
    "booked through the staff portal.\n\n"
    "Parking. Staff park in lot B; visitor parking costs $5 per day."
)
SECURITY = "Badges. Lost badges are replaced by the front desk within one working day."


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "handbook.md").write_text(HANDBOOK)
    (folder / "security.txt").write_text(SECURITY)
    return folder


def _server(**kw):
    return FakeServer(**kw)


def _snapshot(folder):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}


# -- retrieval on any server ------------------------------------------------


def test_a_server_without_embeddings_ranks_by_words(docs):
    server = _server()
    try:
        client = Oragon(base_url=server.root)
        retriever = MemoryRetriever(client)
        before = _snapshot(docs)
        added = ingest(sorted(docs.iterdir()), retriever)
        assert added >= 2
        assert not retriever.embedded
        assert _snapshot(docs) == before  # read in place, never written or copied
        assert list(docs.iterdir()) and len(list(docs.iterdir())) == 2
        hits = retriever.search("how many days of paid leave", k=2)
        assert hits and "25 days" in hits[0].chunk.text
        assert not [r for r in server.requests if r["path"].endswith("/embeddings") and r["body"].get("model") == "tiny-model"]
    finally:
        server.close()


def test_a_server_with_an_embedding_model_ranks_by_words_and_meaning(docs):
    server = _server(models=("tiny-model", "nomic-embed-text"))
    try:
        client = Oragon(base_url=server.root)
        retriever = MemoryRetriever(client)
        ingest(sorted(docs.iterdir()), retriever)
        assert retriever.embedded
        embeds = [r for r in server.requests if r["path"].endswith("/embeddings")]
        assert embeds and embeds[0]["body"]["model"] == "nomic-embed-text"
        hits = retriever.search("paid leave days", k=2)
        assert hits and "25 days" in hits[0].chunk.text
        # Another server's model scores on its own scale: no floor is assumed.
        assert retriever.meaning_floor is None
        semantic = retriever.search("paid leave", k=1, mode="semantic")
        assert len(semantic) == 1
    finally:
        server.close()


def test_asking_for_meaning_without_an_embedding_model_says_so(docs):
    server = _server()
    try:
        client = Oragon(base_url=server.root)
        retriever = MemoryRetriever(client, mode="hybrid")
        with pytest.raises(ModelNotFoundError):
            ingest(sorted(docs.iterdir()), retriever)
    finally:
        server.close()


def test_no_client_means_words_only(docs):
    retriever = MemoryRetriever()
    ingest(sorted(docs.iterdir()), retriever)
    assert not retriever.embedded
    assert retriever.search("badges front desk", k=1)[0].chunk.source.endswith("security.txt")
    with pytest.raises(Exception):
        retriever.search("badges", mode="semantic")
    with pytest.raises(ValueError):
        MemoryRetriever(mode="fuzzy")


def test_an_unmeasured_floor_skips_the_meaning_probe():
    class Probe:
        meaning_floor = None

        def search(self, *a, **kw):  # pragma: no cover - must not be called
            raise AssertionError("probed")

    assert _close_enough(Probe(), "anything") is True


def test_a_measured_floor_is_used_when_set():
    class Hit:
        score = 0.6
        chunk = None

    class Probe:
        meaning_floor = 0.7

        def search(self, query, k=4, *, mode=None):
            return [Hit()]

    assert _close_enough(Probe(), "q") is False


# -- DocumentQA on any server ----------------------------------------------


def test_document_qa_answers_with_citations_at_exact_spans(docs):
    server = _server()
    try:
        client = Oragon(base_url=server.root)
        retriever = MemoryRetriever(client)
        ingest(sorted(docs.iterdir()), retriever)
        server.reply("New employees get 25 days of paid leave a year [1].")
        qa = DocumentQA(client, retriever=retriever, system="You are the HR assistant.")
        result = qa.ask("How many days of paid leave do new employees get?")
        assert not result.refused
        assert result.citations == [1]
        first = result.sources[0].chunk
        original = Path(first.source).read_text()
        assert original[first.start:first.end] == first.text
        sent = server.requests[-1]["body"]["messages"]
        assert sent[0]["role"] == "system"
        assert sent[0]["content"].startswith("You are the HR assistant.")
        assert "NO_ANSWER" in sent[0]["content"] and "[1]" in sent[0]["content"]
        check = verify_citations(result)
        assert check.ok and check.supported[0].source == 1
    finally:
        server.close()


def test_document_qa_keeps_the_refusal(docs):
    server = _server()
    try:
        client = Oragon(base_url=server.root)
        retriever = MemoryRetriever(client)
        ingest(sorted(docs.iterdir()), retriever)
        server.reply("NO_ANSWER")
        result = DocumentQA(client, retriever=retriever).ask("Who won the 2018 World Cup in leave?")
        assert result.refused and result.text is None and result.sources
    finally:
        server.close()


def test_document_qa_refuses_without_generating_when_nothing_matches(docs):
    server = _server()
    try:
        client = Oragon(base_url=server.root)
        retriever = MemoryRetriever(client)
        ingest(sorted(docs.iterdir()), retriever)
        result = DocumentQA(client, retriever=retriever).ask("zzz qqq")
        assert result.refused and result.text is None
        assert not [r for r in server.requests if r["path"].endswith("/chat/completions")]
    finally:
        server.close()


# -- Docling, when installed -----------------------------------------------


def _fake_docling(monkeypatch, *, pages=0, fail=False):
    calls = []

    class Document:
        def num_pages(self):
            return pages

        def export_to_markdown(self, page_no=None):
            if page_no is None:
                return "# Price list\n\n| item | price |\n|---|---|\n| tea | 2 |"
            return f"# Page {page_no}\n\ntext of page {page_no}"

    class Converter:
        def convert(self, source):
            calls.append(source)
            if fail:
                raise RuntimeError("broken file")
            return types.SimpleNamespace(document=Document())

    package = types.ModuleType("docling")
    module = types.ModuleType("docling.document_converter")
    module.DocumentConverter = Converter
    monkeypatch.setitem(sys.modules, "docling", package)
    monkeypatch.setitem(sys.modules, "docling.document_converter", module)
    monkeypatch.setattr(ingest_module, "_docling_installed", lambda: True)
    monkeypatch.setattr(ingest_module, "_docling_converter", None)
    return calls


def test_docling_reads_word_and_html_when_installed(tmp_path, monkeypatch):
    calls = _fake_docling(monkeypatch)
    path = tmp_path / "prices.docx"
    path.write_bytes(b"PK\x03\x04 not really a zip")
    before = path.read_bytes()
    pages = read_pages(path)
    assert calls == [str(path)]
    assert len(pages) == 1 and pages[0].name == "Price list" and "| tea | 2 |" in pages[0].text
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["prices.docx"]


def test_docling_gives_pdfs_page_by_page(tmp_path, monkeypatch):
    _fake_docling(monkeypatch, pages=2)
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.4")
    pages = read_pages(path)
    assert [p.number for p in pages] == [1, 2]
    assert pages[1].name == "Page 2" and "text of page 2" in pages[1].text


def test_a_docling_failure_falls_back_to_the_built_in_reader(tmp_path, monkeypatch):
    _fake_docling(monkeypatch, fail=True)
    path = tmp_path / "page.html"
    path.write_text("<p>hello</p>")
    assert read_pages(path)[0].text == "<p>hello</p>"


def test_without_docling_reading_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_module, "_docling_installed", lambda: False)
    path = tmp_path / "page.html"
    path.write_text("<p>hello</p>")
    assert read_pages(path)[0].text == "<p>hello</p>"


# -- verify_citations --------------------------------------------------------

SOURCES = [
    "Every employee gets 25 days of paid leave a year. Staff park in lot B.",
    "Visitor parking costs $5 per day.",
]


def test_an_exact_quote_is_supported_with_its_span():
    check = verify_citations('New hires get "25 days of paid leave" [1].', SOURCES)
    assert check.ok
    (hit,) = check.supported
    assert hit.match == "exact" and hit.source == 1
    assert SOURCES[0][hit.span[0]:hit.span[1]] == "25 days of paid leave"


def test_spacing_quote_style_and_case_do_not_matter():
    check = verify_citations("He wrote \u201cevery  EMPLOYEE gets 25\ndays\u201d [1].", SOURCES)
    assert check.ok and check.supported[0].match == "exact"


def test_a_near_copy_passes_the_fuzzy_threshold():
    check = verify_citations("Every employe get 25 day of paid leave a yr [1]", SOURCES)
    assert check.ok and check.supported[0].match == "fuzzy"
    strict = verify_citations("Every employe get 25 day of paid leave a yr [1]", SOURCES, threshold=0.99, claim_threshold=None)
    assert not strict.ok


def test_a_reworded_sentence_is_supported_by_its_key_words():
    check = verify_citations("New staff are entitled to 25 paid leave days per year. [1]", SOURCES)
    assert check.ok and check.supported[0].match == "overlap"
    span = check.supported[0].span
    assert SOURCES[0][span[0]:span[1]].startswith("Every employee gets 25 days")


def test_a_wrong_number_is_never_supported():
    check = verify_citations("Employees receive 20 days of paid leave each year [1].", SOURCES)
    assert not check.ok and check.unsupported[0].citation == "[1]"
    quote = verify_citations('"Every employee gets 20 days of paid leave a year" [1]', SOURCES)
    assert not quote.ok


def test_a_citation_to_a_source_that_was_not_given_is_made_up():
    check = verify_citations("Parking is free on Sundays [3]. Visitor parking costs $5 per day [2].", SOURCES)
    assert not check.ok
    assert [r.citation for r in check.made_up] == ["[3]"]
    assert [r.source for r in check.supported] == [2]


def test_the_wrong_source_is_unsupported():
    check = verify_citations("Visitor parking costs $5 per day [1].", SOURCES)
    assert not check.ok and check.unsupported[0].source == 1


def test_a_quote_without_a_marker_must_be_in_some_source():
    good = verify_citations('The policy says "visitor parking costs $5 per day".', SOURCES)
    assert good.ok and good.supported[0].kind == "quote" and good.supported[0].source == 2
    bad = verify_citations('The policy says "parking is always free".', SOURCES)
    assert not bad.ok and bad.unsupported[0].kind == "quote"


def test_grouped_ranged_and_trailing_markers():
    check = verify_citations("Staff park in lot B. [1, 2]", SOURCES)
    assert [r.status for r in check.results] == ["supported", "unsupported"]
    ranged = verify_citations("Staff park in lot B [1-3].", SOURCES)
    assert [r.status for r in ranged.results] == ["supported", "unsupported", "made_up"]


def test_links_and_bracketed_words_are_not_citations():
    check = verify_citations("See [the portal](https://example.com) and [note] for more.", SOURCES)
    assert check.ok and check.results == []


def test_named_sources_and_chunk_offsets():
    named = verify_citations("Staff park in lot B [handbook]. Badges cost $9 [doc7].",
                             {"handbook": SOURCES[0], "doc1": SOURCES[1]})
    assert [r.status for r in named.results] == ["supported", "made_up"]
    document = "Intro text. " + SOURCES[0]
    chunk = Chunk(text=document[12:], start=12, end=len(document), source="handbook.md")
    check = verify_citations('"25 days of paid leave" [1]', [ScoredChunk(chunk, 1.0)])
    start, end = check.supported[0].span
    assert document[start:end] == "25 days of paid leave"


def test_a_refused_answer_has_nothing_to_check():
    answer = Answer(text=None, sources=[], refused=True)
    assert verify_citations(answer).ok


def test_works_on_a_bm25_hit_list():
    store = BM25Store()
    store.add([Chunk(SOURCES[0], 0, len(SOURCES[0]), "a")])
    hits = store.search("paid leave", k=1)
    assert verify_citations("Every employee gets 25 days of paid leave [1].", hits).ok
