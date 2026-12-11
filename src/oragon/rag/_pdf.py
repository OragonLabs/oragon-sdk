import re
import typing
from array import array
from bisect import bisect_left
from collections import Counter

# Reading a PDF page by page so its text can be trusted: layout kept, table
# rows written as "label: value", words the PDF split put back together, the
# printed page number left out, and each page's own name when it prints one.
#
# On a long designed report, plain extract_text() can split words ("PERF
# ORMANCE") and put a summary table's header after its numbers, so a small
# model reads last year's figure as this year's. With this reader each value
# comes out next to its label.

# A page with fewer letters than this is a picture (a photo, a scanned page,
# a name drawn as art) with at most a page number on it.
PAGE_LETTERS = 40

# How much larger than a page's ordinary text its name is printed.
NAME_SIZE = 1.4

# Word lists found on Unix-like systems. Used only to put words a PDF split
# back together ("MAR KET" is "MARKET"); with none present, that one repair
# is skipped and everything else still works.
WORD_LISTS = ("/usr/share/dict/words", "/usr/dict/words")

# A table cell holds a value: at most this many words.
TABLE_CELL_WORDS = 5

# Letters that are words on their own.
_ONE_LETTER_WORDS = ("a", "A", "I")

_words: typing.Optional[array] = None


def _known(word: str) -> bool:
    # A dictionary word or a plural or past form of one. The list is held as
    # a sorted array of 64-bit hashes (about 1.9 MB) rather than a set of
    # strings (about 20 MB), built the first time a PDF needs it.
    global _words
    if _words is None:
        found = array("q")
        for listed in WORD_LISTS:
            try:
                with open(listed, encoding="utf-8", errors="ignore") as handle:
                    found = array("q", sorted({hash(w.strip().lower()) for w in handle if w.strip()}))
                break
            except OSError:
                continue
        _words = found
    word = word.lower()
    forms = {word}
    for ending, cut in (("s", 1), ("d", 1), ("es", 2), ("ed", 2), ("ing", 3)):
        if word.endswith(ending):
            forms.add(word[:-cut])
    if word.endswith("ing"):
        forms.add(word[:-3] + "e")
    for form in forms:
        if len(form) >= 2:
            key = hash(form)
            at = bisect_left(_words, key)
            if at < len(_words) and _words[at] == key:
                return True
    return False


def _broken(parts: typing.Sequence[str]) -> bool:
    # Could these pieces be one word the PDF split? A heading in capitals with
    # a short piece ("LAU NCH"), or a stray single letter or a non-word
    # anywhere ("Rev i ew", "anniv ersary"). Two real words in ordinary text
    # ("in to", "is land") are left alone.
    if not all(p.isalpha() for p in parts):
        return False
    if all(p.isupper() for p in parts):
        return any(len(p) <= 3 or not _known(p) for p in parts)
    return any(p not in _ONE_LETTER_WORDS if len(p) == 1 else not _known(p) for p in parts)


def _rejoined(cell: str) -> str:
    # Split words in one stretch of a line put back together, only where the
    # joined form is a dictionary word.
    tokens = cell.split(" ")
    out: typing.List[str] = []
    i = 0
    while i < len(tokens):
        # "A Po r t fo l i o" is "A Portfolio", not "Aport folio".
        if tokens[i] in _ONE_LETTER_WORDS:
            out.append(tokens[i])
            i += 1
            continue
        for j in range(min(len(tokens), i + 9), i + 1, -1):
            parts = tokens[i:j]
            # "S I Z E :" and "PURPOSE:" alike: punctuation after the word.
            tail = re.search(r"[:.,;)]+$", parts[-1])
            if tail and len(parts[-1]) > len(tail.group(0)):
                parts = [*parts[:-1], parts[-1][: tail.start()]]
            if _broken(parts) and _known("".join(parts)):
                out.append("".join(parts) + (tail.group(0) if tail else ""))
                i = j
                break
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def _spaced_marks(text: str) -> str:
    # "( MAY 2025 )" and "DEC . 2025" as written: "(MAY 2025)", "DEC. 2025".
    return re.sub(r"(\w) \.(?= )", r"\1.", re.sub(r"\( ", "(", re.sub(r" \)", ")", text)))


def _numbers_in(cells: typing.Sequence[str]) -> int:
    return sum(bool(re.search(r"\d", c)) for c in cells)


def _heading(cells: typing.Sequence[str], width: int) -> typing.Optional[typing.List[str]]:
    # These cells as the column names of a row `width` cells wide, or None.
    # Names run together in one cell ("OPENING PRICE (JAN 2024) CURRENT VALUE
    # (DEC. 2025) CHANGE") are split after each closing bracket when that
    # gives exactly the row's cells. Names may end with a colon ("OPENED :");
    # a cell that is already "label: value" is not a name.
    if len(cells) < width:
        cells = [part for cell in cells for part in re.split(r"(?<=\))\s+", cell)]
    if len(cells) != width:
        return None
    names = [re.sub(r"\s*:$", "", c.strip()) for c in cells]
    if any(":" in n or not n for n in names):
        return None
    return names


def _spelled_out(lines: typing.List[typing.List[str]]) -> typing.List[str]:
    # Table rows written as plain lines, each value next to its column name.
    # A heading over rows of figures ("Metric | Q3 2024 | 2025") becomes
    # "Total Area: Q3 2024 280,000 sqm, 2025 1.2 million sqm"; a heading over
    # a single row ("OPENING PRICE | CURRENT VALUE" over "1,000,000 |
    # 1,700,000") becomes "OPENING PRICE: 1,000,000; CURRENT VALUE:
    # 1,700,000". A reader, person or model, then only has to copy.
    out: typing.List[str] = []
    i = 0
    while i < len(lines):
        rows: typing.List[typing.List[str]] = []
        head = _heading(lines[i], len(lines[i + 1])) if i + 1 < len(lines) else None
        if head and len(lines[i + 1]) >= 2:
            j = i + 1
            # Figures under a heading: each row holds more numbers than it,
            # or, for two or three cells, labels in capitals over values.
            labels = len(head) <= 3 and all(n.isupper() and not re.search(r"\d", n) for n in head)
            # A row that already says "AREA: 30 ACRES" is not values.
            while (j < len(lines) and len(lines[j]) == len(head) and not any(":" in c for c in lines[j])
                   and (_numbers_in(lines[j]) > _numbers_in(head) or (labels and j == i + 1))):
                rows.append(lines[j])
                j += 1
        # A table's values are short ("1,000,000", "HIGH (8% Available)");
        # cells of six words or more are columns of writing set side by side
        # ("Team capacity | Platform reach | Capital" over their paragraphs).
        if any(len(cell.split()) > TABLE_CELL_WORDS for row in rows for cell in row[1:]):
            rows = []
        if head and len(rows) == 1:
            out.append("; ".join(f"{h}: {v}" for h, v in zip(head, rows[0])))
        elif head and rows:
            out.extend(f"{row[0]}: " + ", ".join(f"{h} {v}" for h, v in zip(head[1:], row[1:])) for row in rows)
        else:
            out.append(" | ".join(lines[i]))
            i += 1
            continue
        i += 1 + len(rows)
    return out


def tidy_page(raw: str) -> str:
    # One page as laid out, made readable and small. Wide gaps are columns,
    # written " | " so a table keeps its shape; a justified paragraph line
    # (many gaps of one width) is prose, not columns.
    lines: typing.List[typing.List[str]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        # "T O T A L   A R E A": runs of single letters, each word one run.
        line = re.sub(r"(?<!\S)(?:\S ){2,}\S(?!\S)", lambda m: m.group(0).replace(" ", ""), line.strip())
        wide = [len(g) for g in re.findall(r" {2,}", line)]
        justified = len(wide) >= 4 and max(wide) - min(wide) <= 1
        cells = [line] if justified else re.split(r" {4,}", line)
        lines.append([_rejoined(_spaced_marks(re.sub(r" {2,}", " ", c))) for c in cells])
    text = "\n".join(_spelled_out(lines))
    # The printed page number, alone on the last line ("09").
    return re.sub(r"\n\s*\d{1,3}\s*$", "", text)


def _sized_runs(page: typing.Any) -> typing.List[typing.Tuple[float, str]]:
    # The page's pieces of text with letters and no figures, as (printed size,
    # letters only in capitals): "RIVER PARK" at 22 points is (22.0,
    # "RIVERPARK").
    runs: typing.List[typing.Tuple[float, str]] = []

    def visit(text: str, cm: typing.Sequence[float], tm: typing.Sequence[float], font: typing.Any, size: float) -> None:
        letters = re.sub(r"[^A-Za-z]", "", text).upper()
        if len(letters) >= 3 and not re.search(r"\d", text):
            runs.append((size * (abs(tm[3] * cm[3]) or 1.0), letters))

    try:
        page.extract_text(visitor_text=visit)
    except Exception:  # noqa: BLE001 - a page whose sizes cannot be read has no name
        return []
    return runs


def shown_name(cell: str) -> str:
    # "RIVER PARK II" as "River Park II"; a name in mixed case as it is.
    if not cell.isupper():
        return cell
    return re.sub(
        r"[A-Z][A-Z']*",
        lambda m: m.group(0) if re.fullmatch(r"[IVX]+", m.group(0)) else m.group(0).capitalize(),
        cell,
    )


def _page_name(runs: typing.Sequence[typing.Tuple[float, str]], text: str, common: Counter) -> str:
    # What a page is about, when it says so plainly: the largest text among
    # its first three lines, printed well above the page's ordinary text, and
    # not a label printed on many pages ("HIGH", "PHASE"). "" otherwise, as
    # on a page whose name is a picture: no name is better than a guess.
    if not runs:
        return ""
    cells: typing.Dict[str, str] = {}
    for line in text.splitlines()[:3]:
        for cell in line.split(" | "):
            cell = cell.strip()
            if cell[:1].isupper() and ":" not in cell and not re.search(r"\d", cell):
                cells.setdefault(re.sub(r"[^A-Za-z]", "", cell).upper(), cell)
    ordinary = sorted(size for size, _ in runs)[len(runs) // 2]
    for size, letters in sorted(runs, key=lambda run: -run[0]):
        if size >= NAME_SIZE * ordinary and common[letters] < 3 and letters in cells:
            return shown_name(cells[letters])
    return ""


def _layout_text(page: typing.Any) -> str:
    try:
        return page.extract_text(extraction_mode="layout") or ""
    except TypeError:
        # pypdf before layout extraction: plain text, still tidied.
        return page.extract_text() or ""


def read_pdf(
    path: str, max_pages: int
) -> typing.Optional[typing.List[typing.Tuple[int, str, str]]]:
    # Every page as (number, name, text); a picture-only page has text "".
    # None when the document has more than `max_pages` pages: counted before
    # any page is read, so a huge file costs only its page count.
    from pypdf import PdfReader

    pdf_pages = PdfReader(path).pages
    if len(pdf_pages) > max_pages:
        return None
    read = [(tidy_page(_layout_text(page)), _sized_runs(page)) for page in pdf_pages]
    common = Counter(letters for _, runs in read for letters in {r[1] for r in runs})
    pages = []
    for number, (text, runs) in enumerate(read, 1):
        if sum(c.isalpha() for c in text) < PAGE_LETTERS:
            pages.append((number, "", ""))
        else:
            pages.append((number, _page_name(runs, text, common), text))
    return pages
