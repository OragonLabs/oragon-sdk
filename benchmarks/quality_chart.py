#!/usr/bin/env python3
"""Draw the quality comparison with Ollama as one SVG chart. Standard library only.

    python benchmarks/quality_chart.py benchmarks/results/m4-macbook-16gb-quality-vs-ollama.json -o docs/media/quality-vs-ollama.svg

One panel per measure, each with its own scale (the most a model can get),
one row per model and one bar per runtime. Each runtime keeps one colour
everywhere, as in the speed chart (benchmarks/chart.py). Every bar carries its
figure and a hover title, and the chart follows the viewer's light or dark
theme. The machine and method are printed under it.
"""

import argparse
import html
import json
import pathlib

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
WIDTH = 960
LEFT_LABELS = 112
PANEL_GAP = 28
TOP = 92
BAR, BAR_GAP, ROW_GAP = 9, 2, 14

NAMES = {"oragon": "Oragon", "ollama": "Ollama"}
# Colour follows the runtime, never its rank; the palette is the speed chart's.
CLASS = {"oragon": "s1", "ollama": "s2"}

STYLE = """
.surface { fill: #ffffff; }
.ink { fill: #191919; }
.ink-2 { fill: #666666; }
.grid { stroke: #e7e7e7; stroke-width: 1; }
.axis { stroke: #c2c2c2; stroke-width: 1; }
.s1 { fill: #257de0; } .s2 { fill: #f47230; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #191919; }
  .ink { fill: #efefef; }
  .ink-2 { fill: #9c9c9c; }
  .grid { stroke: #303030; }
  .axis { stroke: #474747; }
  .s1 { fill: #338ced; } .s2 { fill: #e76624; }
}
text { font-family: %s; }
""" % FONT


def text(x, y, body, cls="ink", size=12, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(body))}</text>')


def bar(x, y, width, cls, title):
    """A bar rounded at its data end only, anchored square to the baseline."""
    width = max(width, 1.0)
    r = min(4.0, width / 2, BAR / 2)
    path = (f"M{x:.1f},{y:.1f} h{width - r:.1f} a{r},{r} 0 0 1 {r},{r} "
            f"v{BAR - 2 * r:.1f} a{r},{r} 0 0 1 {-r},{r} h{-(width - r):.1f} z")
    return f'<path d="{path}" class="{cls}"><title>{html.escape(title)}</title></path>'


def panel(spec, x, top, width, show_labels):
    series, rows, most = spec["series"], spec["rows"], spec["of"]
    out = [text(x, top - 22, spec["title"], size=13, weight="600"),
           text(x, top - 8, spec.get("subtitle", f"out of {most}"), cls="ink-2", size=11)]
    span = width - 30
    for tick in (0, most // 2, most):
        gx = x + span * tick / most
        out.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + height(spec)}" class="grid"/>')
    y = top + ROW_GAP / 2
    for model, values in rows.items():
        block = len(series) * (BAR + BAR_GAP) - BAR_GAP
        if show_labels:
            out.append(text(x - 10, y + block / 2 + 4, model, size=12, anchor="end"))
        for name in series:
            value = values.get(name)
            if value is None:
                out.append(text(x + 4, y + BAR - 1, f"{NAMES[name]}: not available", cls="ink-2", size=10))
                y += BAR + BAR_GAP
                continue
            length = span * value / most
            unit = spec.get("unit", "")
            reading = f"{value}{unit}" if unit else f"{value} of {most}"
            out.append(bar(x, y, length, CLASS[name], f"{model}, {NAMES[name]}: {reading}"))
            out.append(text(x + length + 4, y + BAR - 1, f"{value}{unit}", cls="ink-2", size=10))
            y += BAR + BAR_GAP
        y += ROW_GAP - BAR_GAP
    out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + height(spec)}" class="axis"/>')
    return out


def height(spec):
    per_row = len(spec["series"]) * (BAR + BAR_GAP) - BAR_GAP + ROW_GAP
    return per_row * len(spec["rows"])


def legend(names, y, labels):
    out, x = [], LEFT_LABELS
    for name in names:
        out.append(f'<rect x="{x}" y="{y - 9}" width="12" height="10" rx="2" class="{CLASS[name]}"/>')
        label = labels.get(name, NAMES[name])
        out.append(text(x + 18, y, label, size=12))
        x += 30 + 7.2 * len(label)
    return out


def sections(panels):
    """Consecutive panels over the same models share a band and one set of
    model names; each band spans the chart's width."""
    bands = []
    for spec in panels:
        if (bands and list(bands[-1][-1]["rows"]) == list(spec["rows"])
                and bands[-1][-1].get("band") == spec.get("band")):
            bands[-1].append(spec)
        else:
            bands.append([spec])
    return bands


def draw(report: dict) -> str:
    names = [n for n in NAMES if any(n in p["series"] for p in report["panels"])]
    body, top = [], TOP
    for band in sections(report["panels"]):
        width = (WIDTH - LEFT_LABELS - 24 - PANEL_GAP * (len(band) - 1)) / len(band)
        for i, spec in enumerate(band):
            body += panel(spec, LEFT_LABELS + i * (width + PANEL_GAP), top, width, show_labels=i == 0)
        top += max(height(p) for p in band) + 64
    total = top + 4
    head = [f'<rect width="{WIDTH}" height="{total}" class="surface"/>',
            text(16, 28, report.get("title", "Answer quality: Oragon and Ollama on the same model files"),
                 size=16, weight="600")] + legend(names, 52, report.get("legend", {}))
    foot = [text(16, total - 30, f'{report["machine"]}, measured {report["measured"]}. '
                 + report.get("reading", "Higher is better in every panel."), cls="ink-2", size=11),
            text(16, total - 14, report.get("method", "Method and every case: benchmarks/quality.py in this repository."),
                 cls="ink-2", size=11)]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {total}" '
            f'width="{WIDTH}" height="{total}" role="img" '
            f'aria-label="{html.escape(report.get("title", "Answer quality of Oragon and Ollama on the same model files"))}">'
            f"<style>{STYLE}</style>{''.join(head + body + foot)}</svg>\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("-o", "--out", required=True)
    args = parser.parse_args()
    report = json.loads(pathlib.Path(args.report).read_text())
    pathlib.Path(args.out).write_text(draw(report))


if __name__ == "__main__":
    main()
