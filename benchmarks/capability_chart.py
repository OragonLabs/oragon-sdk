#!/usr/bin/env python3
"""Draw a feature-by-feature comparison as one SVG chart. Standard library only.

    python benchmarks/capability_chart.py benchmarks/results/capabilities-vs-ollama.json -o docs/media/capabilities-vs-ollama.svg

One row per feature, grouped in sections, one column per runtime. Each cell
is a mark (yes, partly, no) with its word beside it, so nothing is told by
colour alone, and a short note where the answer has a limit. The chart
follows the viewer's light or dark theme; the date the features were checked
is printed under it, and every source is in the JSON file.
"""

import argparse
import html
import json
import pathlib

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
WIDTH = 1040
FEATURE_X, ORAGON_X, OLLAMA_X = 24, 486, 776
ROW, SECTION_GAP, TOP = 27, 18, 96

STYLE = """
.surface { fill: #ffffff; }
.ink { fill: #191919; }
.ink-2 { fill: #666666; }
.rule { stroke: #e7e7e7; stroke-width: 1; }
.s1 { fill: #257de0; } .s2 { fill: #f47230; }
.yes { fill: #191919; } .no { fill: #9c9c9c; }
.ring { fill: none; stroke: #191919; stroke-width: 1.5; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #191919; }
  .ink { fill: #efefef; }
  .ink-2 { fill: #9c9c9c; }
  .rule { stroke: #303030; }
  .s1 { fill: #338ced; } .s2 { fill: #e76624; }
  .yes { fill: #efefef; } .no { fill: #666666; }
  .ring { stroke: #efefef; }
}
text { font-family: %s; }
""" % FONT

WORDS = {"yes": "Yes", "partly": "Partly", "no": "No"}


def text(x, y, body, cls="ink", size=12, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'font-weight="{weight}">{html.escape(str(body))}</text>')


def mark(x, y, state):
    """A filled dot for yes, a half-filled ring for partly, a dash for no."""
    if state == "yes":
        return f'<circle cx="{x}" cy="{y}" r="5" class="yes"/>'
    if state == "partly":
        return (f'<circle cx="{x}" cy="{y}" r="4.5" class="ring"/>'
                f'<path d="M{x},{y - 4.5} a4.5,4.5 0 0 0 0,9 z" class="yes"/>')
    return f'<rect x="{x - 5}" y="{y - 1}" width="10" height="2" rx="1" class="no"/>'


def cell(x, y, value):
    state, note = value
    out = [mark(x + 6, y - 4, state),
           text(x + 18, y, WORDS[state], "ink" if state != "no" else "ink-2", 12, "600" if state == "yes" else "normal")]
    if note:
        out.append(text(x + 70, y, note, "ink-2", 11))
    return out


def draw(report: dict) -> str:
    rows = sum(len(section["rows"]) for section in report["sections"])
    height = TOP + rows * ROW + len(report["sections"]) * (SECTION_GAP + 8) + 44
    body = [f'<rect width="{WIDTH}" height="{height}" rx="8" class="surface"/>',
            text(FEATURE_X, 34, report["title"], "ink", 16, "600"),
            f'<rect x="{ORAGON_X}" y="62" width="12" height="12" rx="2" class="s1"/>',
            text(ORAGON_X + 18, 72, "Oragon", "ink", 13, "600"),
            f'<rect x="{OLLAMA_X}" y="62" width="12" height="12" rx="2" class="s2"/>',
            text(OLLAMA_X + 18, 72, f"Ollama {report.get('ollama_version', '')}".strip(), "ink", 13, "600")]
    y = TOP
    for section in report["sections"]:
        y += SECTION_GAP
        body.append(text(FEATURE_X, y, section["title"], "ink", 13, "600"))
        y += 8
        for row in section["rows"]:
            body.append(f'<line x1="{FEATURE_X}" x2="{WIDTH - 24}" y1="{y:.1f}" y2="{y:.1f}" class="rule"/>')
            y += ROW
            line = y - 9
            body.append(text(FEATURE_X, line, row["feature"], "ink", 12))
            body += cell(ORAGON_X, line, row["oragon"])
            body += cell(OLLAMA_X, line, row["ollama"])
    body.append(text(FEATURE_X, height - 16, f"Checked {report['checked']} against each project's documentation; "
                     "sources in benchmarks/results/capabilities-vs-ollama.json.", "ink-2", 11))
    described = "; ".join(f"{row['feature']}: Oragon {WORDS[row['oragon'][0]].lower()}"
                          f"{(' (' + row['oragon'][1] + ')') if row['oragon'][1] else ''}, Ollama "
                          f"{WORDS[row['ollama'][0]].lower()}{(' (' + row['ollama'][1] + ')') if row['ollama'][1] else ''}"
                          for section in report["sections"] for row in section["rows"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
            f'height="{height}" role="img" aria-labelledby="title desc">'
            f'<title id="title">{html.escape(report["title"])}</title>'
            f'<desc id="desc">{html.escape(described)}.</desc>'
            f"<style>{STYLE}</style>{''.join(body)}</svg>\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("report")
    parser.add_argument("-o", "--out", required=True)
    args = parser.parse_args()
    pathlib.Path(args.out).write_text(draw(json.loads(pathlib.Path(args.report).read_text())))


if __name__ == "__main__":
    main()
