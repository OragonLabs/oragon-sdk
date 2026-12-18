#!/usr/bin/env python3
"""Draw a vs_ollama.py result as one SVG chart. Standard library only.

    python benchmarks/chart.py benchmarks/results/vs-ollama.local.json -o docs/media/benchmark-vs-ollama.svg

Three small panels, each on its own axis: total tokens per second, time to
the first token, and peak memory. Each runtime keeps one colour everywhere,
is named in a legend and at the end of its line, and the chart follows the
viewer's light or dark theme. The machine, model and versions are printed
under it, because a number without its machine is not a measurement.
"""

import argparse
import html
import json
import math
import pathlib
import sys

WIDTH, HEIGHT = 960, 380
PANEL_TOP, PANEL_HEIGHT = 112, 196
PANEL_LEFT, PANEL_GAP, PANEL_WIDTH = 56, 100, 216
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Colour follows the runtime, never its rank. Slots 1 and 2 of a validated
# categorical palette, with their own steps for a dark page.
SERIES = {"oragon": 1, "ollama": 2}
NAMES = {"oragon": "Oragon", "ollama": "Ollama"}


def label(report: dict, name: str) -> str:
    """A runtime's name with how many requests it answers at once, as run."""
    lanes = (report.get("lanes") or {}).get(name)
    if not isinstance(lanes, int):
        return NAMES[name] if name == "oragon" else f"{NAMES[name]}, default settings"
    return f"{NAMES[name]}, {lanes} {'lanes' if name == 'oragon' else 'parallel'}"

STYLE = """
.surface { fill: #ffffff; }
.ink { fill: #191919; }
.ink-2 { fill: #666666; }
.grid { stroke: #e7e7e7; stroke-width: 1; }
.axis { stroke: #c2c2c2; stroke-width: 1; }
.ring { stroke: #ffffff; }
.s1 { fill: #257de0; } .l1 { stroke: #257de0; fill: none; }
.s2 { fill: #f47230; } .l2 { stroke: #f47230; fill: none; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #191919; }
  .ink { fill: #efefef; }
  .ink-2 { fill: #9c9c9c; }
  .grid { stroke: #303030; }
  .axis { stroke: #474747; }
  .ring { stroke: #191919; }
  .s1 { fill: #338ced; } .l1 { stroke: #338ced; }
  .s2 { fill: #e76624; } .l2 { stroke: #e76624; }
}
text { font-family: %s; }
""" % FONT


def nice_step(value: float) -> float:
    """The smallest 1, 2 or 5 times a power of ten at or above `value`."""
    if value <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 5, 10):
        if step * power >= value:
            return step * power
    return 10 * power


def number(value: float) -> str:
    if value >= 1000:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.0f}"
    return f"{value:.1f}".rstrip("0").rstrip(".")


def text(x: float, y: float, words: str, css: str = "ink-2", size: int = 12, anchor: str = "start",
         weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{css}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{html.escape(words)}</text>')


def series_by_runtime(report: dict, key: str) -> dict:
    """{runtime: [(concurrency, value), ...]} for one measure, in run order."""
    lines = {}
    for run in report.get("runs", []):
        value = run.get(key)
        if isinstance(value, (int, float)):
            lines.setdefault(run["runtime"], []).append((run["concurrency"], float(value)))
    return {name: points for name, points in lines.items() if name in SERIES}


def line_panel(x0: float, title: str, note: str, unit: str, lines: dict, levels: list) -> list:
    """One measure against requests at once: a line per runtime, one axis."""
    parts = [text(x0, PANEL_TOP - 30, title, "ink", 14, weight="600"),
             text(x0, PANEL_TOP - 12, note, "ink-2", 12)]
    top = 4 * nice_step(max((value for points in lines.values() for _, value in points), default=1) * 1.08 / 4)
    bottom = PANEL_TOP + PANEL_HEIGHT

    def y_of(value: float) -> float:
        return bottom - value / top * PANEL_HEIGHT

    def x_of(level: int) -> float:
        index = levels.index(level)
        return x0 + 12 + index * (PANEL_WIDTH - 24) / max(len(levels) - 1, 1)

    for step in range(5):
        value = top * step / 4
        y = y_of(value)
        parts.append(f'<line x1="{x0}" x2="{x0 + PANEL_WIDTH}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'class="{"axis" if step == 0 else "grid"}"/>')
        parts.append(text(x0 - 6, y + 4, number(value), "ink-2", 11, "end"))
    for level in levels:
        parts.append(text(x_of(level), bottom + 16, str(level), "ink-2", 11, "middle"))
    parts.append(text(x0 + PANEL_WIDTH / 2, bottom + 34, "requests at once", "ink-2", 11, "middle"))

    ends = []
    for name, points in lines.items():
        slot = f"s{SERIES[name]}"
        coords = [(x_of(level), y_of(value)) for level, value in points if level in levels]
        if not coords:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
        parts.append(f'<path d="{path}" class="l{SERIES[name]}" stroke-width="2" '
                     f'stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="{slot} ring" stroke-width="2" '
                         f'paint-order="stroke"/>')
        ends.append([coords[-1][0] + 8, coords[-1][1] + 4, f"{number(points[-1][1])} {unit}"])
    # One label per line, at its end. Two ends close together move apart.
    if len(ends) == 2 and abs(ends[0][1] - ends[1][1]) < 16:
        upper, lower = sorted(ends, key=lambda end: end[1])
        middle = (upper[1] + lower[1]) / 2
        upper[1], lower[1] = middle - 8, middle + 8
    parts += [text(x, y, words, "ink", 11) for x, y, words in ends]
    return parts


def memory_panel(x0: float, report: dict) -> list:
    """Peak memory per runtime: one bar each, from a zero baseline."""
    parts = [text(x0, PANEL_TOP - 30, "Peak memory", "ink", 14, weight="600"),
             text(x0, PANEL_TOP - 12, "lower is better", "ink-2", 12)]
    peaks = {}
    for run in report.get("runs", []):
        value = run.get("peak_memory_mb")
        if run.get("runtime") in SERIES and isinstance(value, (int, float)):
            peaks[run["runtime"]] = max(peaks.get(run["runtime"], 0.0), float(value))
    if not peaks:
        parts.append(text(x0, PANEL_TOP + 20, "not measured", "ink-2", 12))
        return parts
    top = 4 * nice_step(max(peaks.values()) * 1.15 / 4)
    bar_height, gap = 24, 28
    y = PANEL_TOP + 40
    label_width = 56
    span = PANEL_WIDTH - label_width - 56
    parts.append(f'<line x1="{x0 + label_width}" x2="{x0 + label_width}" y1="{PANEL_TOP + 24}" '
                 f'y2="{PANEL_TOP + 40 + len(peaks) * (bar_height + gap)}" class="axis"/>')
    for name in SERIES:
        if name not in peaks:
            continue
        length = max(peaks[name] / top * span, 2)
        left = x0 + label_width
        # Square at the baseline, 4px round at the data end.
        parts.append(f'<path d="M{left:.1f},{y:.1f} h{length - 4:.1f} a4,4 0 0 1 4,4 v{bar_height - 8} '
                     f'a4,4 0 0 1 -4,4 h{-(length - 4):.1f} z" class="s{SERIES[name]}" stroke="none"/>')
        parts.append(text(x0 + label_width - 8, y + bar_height / 2 + 4, NAMES[name], "ink", 12, "end"))
        parts.append(text(left + length + 6, y + bar_height / 2 + 4, f"{number(peaks[name])} MB", "ink", 11))
        y += bar_height + gap
    parts.append(text(x0 + label_width, y + 4, "the server and its child processes", "ink-2", 11))
    return parts


def caption(report: dict) -> str:
    machine = report.get("machine") or {}
    where = machine.get("chip") or machine.get("processor") or "unknown machine"
    if machine.get("memory_gb"):
        where += f", {number(machine['memory_gb'])} GB"
    versions = report.get("versions") or {}
    models = report.get("models") or {}
    model = models.get("oragon") or models.get("ollama") or "unknown model"
    date = str(machine.get("measured_at") or "")[:10]
    if report.get("same_file"):
        model = f"the same file on both ({model})"
    pieces = [where, model, f"Oragon {versions.get('oragon', '?')}", f"Ollama {versions.get('ollama', '?')}",
              f"{report.get('max_tokens', '?')} tokens per answer", date]
    return " · ".join(piece for piece in pieces if piece)


def render(report: dict) -> str:
    levels = sorted({run["concurrency"] for run in report.get("runs", [])})
    if not levels:
        raise ValueError("the result has no runs to draw")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
             f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
             '<title id="title">Oragon and Ollama on the same machine and model</title>',
             f'<desc id="desc">{html.escape(describe(report))}</desc>',
             f"<style>{STYLE}</style>",
             f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" class="surface"/>',
             text(PANEL_LEFT - 32, 30, "Oragon and Ollama, same model, same machine", "ink", 16, weight="600")]

    # Legend: every runtime that has a run, in a fixed order.
    x = PANEL_LEFT - 32
    for name in SERIES:
        if any(run.get("runtime") == name for run in report.get("runs", [])):
            parts.append(f'<rect x="{x}" y="42" width="12" height="12" rx="2" class="s{SERIES[name]}" stroke="none"/>')
            parts.append(text(x + 18, 52, label(report, name), "ink", 12))
            x += 18 + 7 * len(label(report, name)) + 24

    panel = PANEL_LEFT
    parts += line_panel(panel, "Total tokens per second", "higher is better", "tok/s",
                        series_by_runtime(report, "total_tokens_per_second"), levels)
    panel += PANEL_WIDTH + PANEL_GAP
    parts += line_panel(panel, "Time to first token", "median, lower is better", "ms",
                        series_by_runtime(report, "ttft_median_ms"), levels)
    panel += PANEL_WIDTH + PANEL_GAP
    parts += memory_panel(panel, report)

    parts.append(text(PANEL_LEFT - 32, HEIGHT - 14, caption(report), "ink-2", 11))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def describe(report: dict) -> str:
    """The chart's numbers in words, for screen readers."""
    sentences = []
    for run in report.get("runs", []):
        if run.get("runtime") in SERIES:
            sentences.append(
                f"{label(report, run['runtime'])}, {run['concurrency']} at once: "
                f"{run.get('total_tokens_per_second')} tokens per second, first token "
                f"{run.get('ttft_median_ms')} ms, peak memory {run.get('peak_memory_mb')} MB.")
    return " ".join(sentences)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw a vs_ollama.py result as an SVG chart.")
    parser.add_argument("result", help="the JSON file vs_ollama.py wrote")
    parser.add_argument("-o", "--output", help="where to write the SVG (default: beside the JSON)")
    args = parser.parse_args()
    source = pathlib.Path(args.result)
    report = json.loads(source.read_text())
    output = pathlib.Path(args.output) if args.output else source.with_suffix(".svg")
    output.write_text(render(report))
    print(output, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
