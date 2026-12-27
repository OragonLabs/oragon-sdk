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
PANEL_LEFT, PANEL_GAP, PANEL_WIDTH = 56, 116, 208
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Colour follows the runtime, never its rank. Slots 1 and 2 of a validated
# categorical palette, with their own steps for a dark page.
SERIES = {"oragon": 1, "ollama": 2}
NAMES = {"oragon": "Oragon", "ollama": "Ollama"}
# A second setting of the same runtime keeps its colour and is drawn dashed.
DASHED = {"ollama_matched": "ollama"}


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
.h1 { fill: #ffffff; stroke: #257de0; } .h2 { fill: #ffffff; stroke: #f47230; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #191919; }
  .ink { fill: #efefef; }
  .ink-2 { fill: #9c9c9c; }
  .grid { stroke: #303030; }
  .axis { stroke: #474747; }
  .ring { stroke: #191919; }
  .s1 { fill: #338ced; } .l1 { stroke: #338ced; }
  .s2 { fill: #e76624; } .l2 { stroke: #e76624; }
  .h1 { fill: #191919; stroke: #338ced; } .h2 { fill: #191919; stroke: #e76624; }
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


def line_panel(x0: float, title: str, note: str, unit: str, lines: dict, levels: list,
               panel_top: float = PANEL_TOP, panel_height: float = PANEL_HEIGHT,
               width: float = PANEL_WIDTH) -> list:
    """One measure against requests at once: a line per runtime, one axis."""
    parts = [text(x0, panel_top - 30, title, "ink", 14, weight="600"),
             text(x0, panel_top - 12, note, "ink-2", 12)]
    top = 4 * nice_step(max((value for points in lines.values() for _, value in points), default=1) * 1.08 / 4)
    bottom = panel_top + panel_height

    def y_of(value: float) -> float:
        return bottom - value / top * panel_height

    def x_of(level: int) -> float:
        index = levels.index(level)
        return x0 + 12 + index * (width - 24) / max(len(levels) - 1, 1)

    for step in range(5):
        value = top * step / 4
        y = y_of(value)
        parts.append(f'<line x1="{x0}" x2="{x0 + width}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'class="{"axis" if step == 0 else "grid"}"/>')
        parts.append(text(x0 - 6, y + 4, number(value), "ink-2", 11, "end"))
    for level in levels:
        parts.append(text(x_of(level), bottom + 16, str(level), "ink-2", 11, "middle"))
    parts.append(text(x0 + width / 2, bottom + 34, "requests at once", "ink-2", 11, "middle"))

    ends = []
    for name, points in lines.items():
        series = SERIES[DASHED.get(name, name)]
        coords = [(x_of(level), y_of(value)) for level, value in points if level in levels]
        if not coords:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
        dash = ' stroke-dasharray="5 4"' if name in DASHED else ""
        parts.append(f'<path d="{path}" class="l{series}" stroke-width="2"{dash} '
                     f'stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in coords:
            marker = f"h{series}" if name in DASHED else f"s{series} ring"
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="{marker}" stroke-width="2" '
                         f'paint-order="stroke"/>')
        ends.append([coords[-1][0] + 8, coords[-1][1] + 4, f"{number(points[-1][1])} {unit}", series,
                     name in DASHED])
    # One label per line, at its end. Ends closer than 14px move apart, in order.
    ends.sort(key=lambda end: end[1])
    for _ in range(len(ends)):
        for upper, lower in zip(ends, ends[1:]):
            if lower[1] - upper[1] < 14:
                middle = (upper[1] + lower[1]) / 2
                upper[1], lower[1] = middle - 7, middle + 7
    # A small key before each label, so ends that sit close still say which line is which.
    for x, y, words, series, dashed in ends:
        if dashed:
            parts.append(f'<line x1="{x:.1f}" x2="{x + 8:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" class="l{series}" '
                         f'stroke-width="2" stroke-dasharray="3 2"/>')
        else:
            parts.append(f'<rect x="{x:.1f}" y="{y - 8:.1f}" width="8" height="8" rx="2" class="s{series}"/>')
        parts.append(text(x + 12, y, words, "ink", 11))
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
    elif models.get("oragon") and models.get("ollama") and models["oragon"] != models["ollama"]:
        model = f"Oragon {models['oragon']}, Ollama {models['ollama']}"
    pieces = [where, model, f"Oragon {versions.get('oragon', '?')}", f"Ollama {versions.get('ollama', '?')}",
              f"{report.get('max_tokens', '?')} tokens per answer", date]
    return " · ".join(piece for piece in pieces if piece)


def render(report: dict, title: str = "") -> str:
    levels = sorted({run["concurrency"] for run in report.get("runs", [])})
    if not levels:
        raise ValueError("the result has no runs to draw")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
             f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
             '<title id="title">Oragon and Ollama on the same machine and model</title>',
             f'<desc id="desc">{html.escape(describe(report))}</desc>',
             f"<style>{STYLE}</style>",
             f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" class="surface"/>',
             text(PANEL_LEFT - 32, 30, title or "Oragon and Ollama, same model, same machine", "ink", 16,
                  weight="600")]

    # Legend: every runtime that has a run, in a fixed order.
    x = PANEL_LEFT - 32
    for name in SERIES:
        if any(run.get("runtime") == name for run in report.get("runs", [])):
            parts.append(f'<rect x="{x}" y="42" width="12" height="12" rx="2" class="s{SERIES[name]}" stroke="none"/>')
            parts.append(text(x + 18, 52, label(report, name), "ink", 12))
            x += 18 + 7 * len(label(report, name)) + 24

    panel = PANEL_LEFT
    parts += line_panel(panel, "Text per second (tokens)", "higher is better", "tok/s",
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


# ------------------------------------------------- scenarios.py results

def _median(values: list):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    values.sort()
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def figures(report: dict) -> dict:
    """The numbers the scenarios chart and tables show: the median over rounds, with the spread.

    Each figure is {"value": median, "low": lowest round, "high": highest round}.
    """
    runs = [run for run in report.get("runs", []) if run.get("round", 0) > 0]

    def over_rounds(runtime: str, config: str, pick) -> dict:
        found = []
        for run in runs:
            if run.get("runtime") == runtime and run.get("config") == config:
                try:
                    found.append(pick(run))
                except (KeyError, IndexError, TypeError):
                    pass
        found = [v for v in found if isinstance(v, (int, float))]
        if not found:
            return {"value": None, "low": None, "high": None}
        return {"value": _median(found), "low": min(found), "high": max(found)}

    def level(rows: list, at_once: int) -> dict:
        return next(row for row in rows if row["at_once"] == at_once)

    best, levels = "best settings", report.get("levels") or []
    matched = f"OLLAMA_NUM_PARALLEL={report.get('free_lanes', 4)}"
    out = {"levels": levels, "shared": {}, "first": {}, "repeat": {}, "flood": {}, "json": {}}
    for name, runtime, config in (("oragon", "oragon", best), ("ollama", "ollama", best),
                                  ("ollama_matched", "ollama", matched)):
        out["shared"][name] = {
            "tokens_per_second": [over_rounds(runtime, config, lambda r, n=n: level(r["shared_prompt"], n)
                                              ["total_tokens_per_second"]) for n in levels],
            "ttft_p95_ms": [over_rounds(runtime, config, lambda r, n=n: level(r["shared_prompt"], n)
                                        ["ttft_ms"]["p95"]) for n in levels]}
    for name, runtime, config, flood_config in (
            ("oragon", "oragon", best, "best settings + max_queue_wait=10"),
            ("ollama", "ollama", best, "best settings, overload"),
            ("ollama_matched", "ollama", matched, f"{matched}, overload")):
        out["json"][name] = {key: over_rounds(runtime, config, lambda r, key=key: r["json_schema"][-1][key])
                             for key in ("at_once", "requests", "valid", "answers_per_second")}
        out["flood"][name] = {
            key: over_rounds(runtime, flood_config, lambda r, key=key: r["flood"][-1][key])
            for key in ("requests", "makespan_seconds", "answered_first_try", "answered_after_resending",
                        "never_answered", "peak_memory_mb")}
    out["first"] = {
        "oragon_warm_prompt": over_rounds("oragon", "best settings + warm_prompt",
                                          lambda r: r["first_request"]["first_with_system_prompt_ttft_ms"]),
        "oragon": over_rounds("oragon", best, lambda r: r["first_request"]["first_with_system_prompt_ttft_ms"]),
        "ollama": over_rounds("ollama", best, lambda r: r["first_request"]["first_with_system_prompt_ttft_ms"]),
    }
    cache_runs = [run for run in runs if run.get("config") == "best settings + answer_cache"]
    out["repeat"] = {
        # Only the rounds the cache served: a median across a hit and a miss describes neither.
        "oragon_answer_cache": over_rounds("oragon", "best settings + answer_cache",
                                           lambda r: r["repeated"]["repeat_answer_ms_p50"]
                                           if r["repeated"].get("served_from_answer_cache") else None),
        "cache_rounds": (sum(1 for run in cache_runs if run["repeated"].get("served_from_answer_cache")),
                         len(cache_runs)),
        "ollama": over_rounds("ollama", best, lambda r: r["repeated"]["repeat_answer_ms_p50"]),
    }
    return out


def bar_panel(x0: float, top: float, width: float, title: str, note: str, rows: list) -> list:
    """Horizontal bars from one zero baseline: (label, runtime, value, shown) per row."""
    parts = [text(x0, top - 30, title, "ink", 14, weight="600"), text(x0, top - 12, note, "ink-2", 12)]
    values = [value for _, _, value, _ in rows if isinstance(value, (int, float))]
    if not values:
        return parts + [text(x0, top + 20, "not measured", "ink-2", 12)]
    longest = max(values) * 1.3
    span = width - 8
    y = top + 8
    parts.append(f'<line x1="{x0}" x2="{x0}" y1="{top}" y2="{top + len(rows) * 42}" class="axis"/>')
    for label_text, runtime, value, shown in rows:
        parts.append(text(x0 + 6, y + 6, label_text, "ink", 12))
        if isinstance(value, (int, float)):
            length = max(value / longest * span, 3)
            slot = f"s{SERIES[DASHED.get(runtime, runtime)]}"
            # A second setting of the same runtime: its colour, lighter, and named in the label.
            lighter = ' fill-opacity="0.55"' if runtime in DASHED else ""
            if length > 4:
                parts.append(f'<path d="M{x0:.1f},{y + 12:.1f} h{length - 4:.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 '
                             f'h{-(length - 4):.1f} z" class="{slot}" stroke="none"{lighter}/>')
            else:
                parts.append(f'<rect x="{x0:.1f}" y="{y + 12:.1f}" width="{length:.1f}" height="16" '
                             f'class="{slot}"{lighter}/>')
            parts.append(text(x0 + length + 6, y + 25, shown, "ink", 11))
        y += 42
    return parts


SCENARIO_WIDTH, SCENARIO_HEIGHT = 1040, 600


def _unanswered(flood: dict) -> float:
    """How many requests were never answered: the median over rounds, like
    every other figure; the highest round when the median hides one."""
    left = flood["never_answered"]
    return left["value"] or left["high"] or 0


def _fmt(value, unit: str) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    if unit == "ms" and value < 10:
        return f"{value:.1f} ms"
    if unit == "per s":
        return f"{value:.1f} per s"
    if unit == "s" and value >= 60:
        return f"{value / 60:.1f} min"
    return f"{number(value)} {unit}"


def render_scenarios(report: dict, title: str = "") -> str:
    """One summary chart for a scenarios.py result: many requests at once first, then the rest."""
    fig = figures(report)
    levels = fig["levels"]
    lanes = {"oragon": f"{report.get('free_lanes', 4)} lanes",
             "ollama": f"{(report.get('chosen') or {}).get('ollama', {}).get('env', {}).get('OLLAMA_NUM_PARALLEL', '?')} parallel"}
    names = {"oragon": f"Oragon, {lanes['oragon']}", "ollama": f"Ollama, {lanes['ollama']}",
             "ollama_matched": f"Ollama, {report.get('free_lanes', 4)} parallel"}
    left, width, gap = 64, 236, 116
    columns = [left, left + width + gap, left + 2 * (width + gap)]
    row_one, row_two = 120, 424
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{SCENARIO_WIDTH}" height="{SCENARIO_HEIGHT}" '
             f'viewBox="0 0 {SCENARIO_WIDTH} {SCENARIO_HEIGHT}" role="img" aria-labelledby="title desc">',
             '<title id="title">Oragon and Ollama on the same machine and model, scenario by scenario</title>',
             f'<desc id="desc">{html.escape(describe_scenarios(fig, names))}</desc>',
             f"<style>{STYLE}</style>",
             f'<rect width="{SCENARIO_WIDTH}" height="{SCENARIO_HEIGHT}" rx="8" class="surface"/>',
             text(left - 40, 30, f"{title + ': ' if title else ''}Oragon and Ollama, same model file, one at a time", "ink", 16,
                  weight="600")]
    x = left - 40
    # Ollama's best setting may already be Oragon's lane count: then the
    # matched run is the same run, and is not drawn twice.
    shown = ("oragon", "ollama") if names["ollama"] == names["ollama_matched"] else (
        "oragon", "ollama", "ollama_matched")
    for name in shown:
        series = SERIES[DASHED.get(name, name)]
        if name in DASHED:
            parts.append(f'<line x1="{x}" x2="{x + 16}" y1="48" y2="48" class="l{series}" stroke-width="2" '
                         f'stroke-dasharray="5 4"/>')
            x += 4
        else:
            parts.append(f'<rect x="{x}" y="42" width="12" height="12" rx="2" class="s{series}" stroke="none"/>')
        parts.append(text(x + 18, 52, names[name], "ink", 12))
        x += 18 + 7 * len(names[name]) + 24

    def line(name: str, key: str) -> list:
        return [(n, v["value"]) for n, v in zip(levels, fig["shared"][name][key]) if v["value"] is not None]

    shared_note = "1,577-token shared system prompt"
    parts += line_panel(columns[0], "Text per second (tokens)", shared_note + ", higher is better", "tok/s",
                        {n: line(n, "tokens_per_second") for n in shown}, levels, row_one, 190, width)
    parts += line_panel(columns[1], "Time to first word, 95th percentile", "same requests, lower is better", "ms",
                        {n: line(n, "ttft_p95_ms") for n in shown}, levels, row_one, 190, width)
    flood = fig["flood"]
    in_flood = [name for name in shown if flood[name]["makespan_seconds"]["value"] is not None]
    flood_rows = []
    count = flood["oragon"]["requests"]["value"] or flood["ollama"]["requests"]["value"] or 0
    for name in in_flood:
        f = flood[name]
        unanswered = _unanswered(f)
        if unanswered:
            # It never answered every one, so it has no "time until every one
            # was answered": no bar, and the label says how many it left.
            flood_rows.append((f"{NAMES[DASHED.get(name, name)]}: {number(unanswered)} never answered",
                               name, None, ""))
            continue
        flood_rows.append((f"{names[name]}: {number(f['answered_first_try']['value'] or 0)} first try, "
                           f"{number(f['answered_after_resending']['value'] or 0)} resent",
                           name, f["makespan_seconds"]["value"], _fmt(f["makespan_seconds"]["value"], "s")))
    parts += bar_panel(columns[2], row_one, width, f"{number(count)} requests at once",
                       "time until every one was answered", flood_rows)
    notes_at = row_one + 8 + 42 * len(in_flood) + 14
    never = sum(_unanswered(flood[name]) for name in in_flood)
    parts.append(text(columns[2], notes_at, "never answered: 0 in every run" if never == 0 else
                      "never answered: " + ", ".join(f"{NAMES[DASHED.get(n, n)]} {number(_unanswered(flood[n]))}"
                                                     for n in in_flood), "ink-2", 11))
    parts.append(text(columns[2], notes_at + 16, "declined requests kept and resent by the client", "ink-2", 11))
    if never:
        parts.append(text(columns[2], notes_at + 32, "never answered: still waiting at the 10-minute limit",
                          "ink-2", 11))

    first = fig["first"]
    parts += bar_panel(columns[0], row_two, width, "First request with the long prompt",
                       "time to first word, lower is better", [
        ("Oragon, warm_prompt", "oragon", first["oragon_warm_prompt"]["value"],
         _fmt(first["oragon_warm_prompt"]["value"], "ms")),
        ("Oragon, no warm-up", "oragon", first["oragon"]["value"], _fmt(first["oragon"]["value"], "ms")),
        ("Ollama, model preloaded", "ollama", first["ollama"]["value"], _fmt(first["ollama"]["value"], "ms"))])
    repeat = fig["repeat"]
    served, rounds = repeat["cache_rounds"]
    cache_label = "Oragon, answer_cache" + (f" ({served} of {rounds} rounds)" if served < rounds else "")
    parts += bar_panel(columns[1], row_two, width, "The same question again", "whole answer, lower is better", [
        (cache_label, "oragon", repeat["oragon_answer_cache"]["value"],
         _fmt(repeat["oragon_answer_cache"]["value"], "ms")),
        ("Ollama", "ollama", repeat["ollama"]["value"], _fmt(repeat["ollama"]["value"], "ms"))])
    js = fig["json"]
    at_once = number(js["oragon"]["at_once"]["value"] or js["ollama"]["at_once"]["value"] or 0)
    parts += bar_panel(columns[2], row_two, width, "Orders read from messages",
                       f"{at_once} at once, per second, higher is better", [
        (f"{names[n]}: {number(js[n]['valid']['low'] or 0)} of {number(js[n]['requests']['value'] or 0)} right", n,
         js[n]["answers_per_second"]["value"], _fmt(js[n]["answers_per_second"]["value"], "per s"))
        for n in shown if js[n]["answers_per_second"]["value"] is not None])
    machine = report.get("machine") or {}
    where = machine.get("chip") or machine.get("processor") or "unknown machine"
    if machine.get("memory_gb"):
        where += f", {number(machine['memory_gb'])} GB"
    versions = report.get("versions") or {}
    oragon = f"Oragon {versions.get('oragon', '?')}"
    caption_text = " · ".join([where, oragon, f"Ollama {versions.get('ollama', '?')}",
                               "medians of " + str(max((r.get("round", 0) for r in report.get("runs", [])), default=0))
                               + " rounds", str(machine.get("measured_at") or "")[:10]])
    parts.append(text(left - 40, SCENARIO_HEIGHT - 14, caption_text, "ink-2", 11))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def describe_scenarios(fig: dict, names: dict) -> str:
    """The chart's numbers in words, for screen readers."""
    def value(figure: dict, unit: str) -> str:
        return _fmt(figure.get("value"), unit)

    sentences = []
    matched = fig["shared"]["ollama_matched"]
    if any(v.get("value") is not None for v in matched["tokens_per_second"]):
        sentences.append(f"{names['ollama_matched']}, shared system prompt: " + ", ".join(
            f"{n} at once {value(v, 'tok/s')}" for n, v in zip(fig["levels"], matched["tokens_per_second"])) + ".")
    for name in SERIES:
        shared = fig["shared"][name]
        points = ", ".join(f"{n} at once {value(v, 'tok/s')} (first token p95 {value(p, 'ms')})"
                           for n, v, p in zip(fig["levels"], shared["tokens_per_second"], shared["ttft_p95_ms"]))
        flood = fig["flood"][name]
        sentences.append(f"{names[name]}, shared system prompt: {points}. "
                         f"{number(flood['requests']['value'] or 0)} requests at once: every one answered in "
                         f"{value(flood['makespan_seconds'], 's')}, {number(_unanswered(flood))} "
                         f"never answered.")
    first, repeat = fig["first"], fig["repeat"]
    sentences.append(f"First request with the system prompt: Oragon with warm_prompt "
                     f"{value(first['oragon_warm_prompt'], 'ms')}, Oragon without {value(first['oragon'], 'ms')}, "
                     f"Ollama with the model preloaded {value(first['ollama'], 'ms')}.")
    served, rounds = repeat["cache_rounds"]
    sentences.append(f"The same question again: Oragon with answer_cache {value(repeat['oragon_answer_cache'], 'ms')} "
                     f"in the {served} of {rounds} rounds its cache served, "
                     f"Ollama {value(repeat['ollama'], 'ms')}.")
    js, flood = fig["json"], fig["flood"]["ollama_matched"]
    if flood["makespan_seconds"]["value"] is not None:
        sentences.append(f"{names['ollama_matched']}, {number(flood['requests']['value'] or 0)} requests at once: "
                         f"every one answered in {value(flood['makespan_seconds'], 's')}.")
    sentences.append("Orders read from messages: " + ", ".join(
        f"{names[n]} {value(js[n]['answers_per_second'], 'per s')}"
        for n in ("oragon", "ollama", "ollama_matched") if js[n]["answers_per_second"]["value"] is not None) + ".")
    return " ".join(sentences)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw a vs_ollama.py result as an SVG chart.")
    parser.add_argument("result", help="the JSON file vs_ollama.py wrote")
    parser.add_argument("-o", "--output", help="where to write the SVG (default: beside the JSON)")
    parser.add_argument("--title", default="", help="scenario charts: the machine, put first in the title; others: the whole title")
    args = parser.parse_args()
    source = pathlib.Path(args.result)
    report = json.loads(source.read_text())
    output = pathlib.Path(args.output) if args.output else source.with_suffix(".svg")
    output.write_text(render_scenarios(report, args.title) if "free_lanes" in report else render(report, args.title))
    print(output, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
