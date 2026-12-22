#!/usr/bin/env python3
"""Print the tables of a scenarios.py result, as benchmarks/README.md shows them.

    python benchmarks/scenario_tables.py benchmarks/results/m4-macbook-16gb-scenarios.json

Every figure is the median over the result's rounds, with the lowest and
highest round in brackets when they differ. Standard library only, so the
numbers in the README come from the result file and nothing else.
"""

import argparse
import json
import statistics
import sys


def number(value, digits=0) -> str:
    if value is None:
        return "?"
    if digits == 0:
        return f"{round(value):,}"
    return f"{value:,.{digits}f}"


def runs_of(report: dict, runtime: str, config: str) -> list:
    return [run for run in report["runs"] if run.get("runtime") == runtime and run.get("config") == config]


def figure(values: list, digits=0, unit="") -> str:
    """The median, and the range when the rounds differ."""
    values = [v for v in values if v is not None]
    if not values:
        return "?"
    mid = statistics.median(values)
    text = number(mid, digits) + unit
    low, high = min(values), max(values)
    if len(values) > 1 and number(low, digits) != number(high, digits):
        text += f" ({number(low, digits)} to {number(high, digits)})"
    return text


def median_of(rows: list, pick):
    """The median of what `pick` reads from each row; None when no row has it."""
    values = [v for v in (pick(row) for row in rows) if v is not None]
    return statistics.median(values) if values else None


def at(rows: list, at_once: int) -> dict:
    return next(row for row in rows if row["at_once"] == at_once)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("result")
    args = parser.parse_args()
    report = json.load(open(args.result))
    best = "best settings"
    o_best, l_best = runs_of(report, "oragon", best), runs_of(report, "ollama", best)
    # The counts each runtime ran with, as its runs recorded them.
    oragon = f"Oragon, {o_best[0].get('lanes_or_parallel', '?')} lanes"
    ollama = f"Ollama, {l_best[0].get('lanes_or_parallel', '?')} parallel"
    o_flood = runs_of(report, "oragon", "best settings + max_queue_wait=10")
    l_flood = runs_of(report, "ollama", "best settings, overload")
    out = []

    out += ["**Many requests at once, all sharing one 1,577-token system prompt**, three waves per level:", "",
            f"| At once | {oragon} | {ollama} | First token p50 / p95, Oragon | First token p50 / p95, Ollama "
            "| Whole answer p99, Oragon / Ollama | Peak memory, Oragon / Ollama |",
            "|---|---|---|---|---|---|---|"]
    for n in report["levels"]:
        o = [at(r["shared_prompt"], n) for r in o_best]
        l = [at(r["shared_prompt"], n) for r in l_best]
        out.append(
            f"| {n} | {figure([x['total_tokens_per_second'] for x in o], unit=' tok/s')} "
            f"| {figure([x['total_tokens_per_second'] for x in l], unit=' tok/s')} "
            f"| {number(median_of(o, lambda x: x['ttft_ms']['p50']))} / {number(median_of(o, lambda x: x['ttft_ms']['p95']))} ms "
            f"| {number(median_of(l, lambda x: x['ttft_ms']['p50']))} / {number(median_of(l, lambda x: x['ttft_ms']['p95']))} ms "
            f"| {number(median_of(o, lambda x: x['latency_s']['p99']), 1)} / {number(median_of(l, lambda x: x['latency_s']['p99']), 1)} s "
            f"| {number(median_of(o, lambda x: x['peak_memory_mb']) / 1024, 1)} / "
            f"{number(median_of(l, lambda x: x['peak_memory_mb']) / 1024, 1)} GB |")

    out += ["", "**Mixed traffic**:", "",
            "| At once | | Text per second (tokens) | First token p50 / p95 / p99 | Whole answer p95 / p99 | Answered | Peak memory |",
            "|---|---|---|---|---|---|---|"]
    for n in sorted({row["at_once"] for run in o_best for row in run["mixed"]}):
        for name, runs in ((oragon, o_best), (ollama, l_best)):
            rows = [at(r["mixed"], n) for r in runs]
            out.append(
                f"| {n} | {name} | {figure([x['total_tokens_per_second'] for x in rows])} "
                f"| {number(median_of(rows, lambda x: x['ttft_ms']['p50']))} / {number(median_of(rows, lambda x: x['ttft_ms']['p95']))} / "
                f"{number(median_of(rows, lambda x: x['ttft_ms']['p99']))} ms "
                f"| {number(median_of(rows, lambda x: x['latency_s']['p95']), 1)} / {number(median_of(rows, lambda x: x['latency_s']['p99']), 1)} s "
                f"| {number(median_of(rows, lambda x: x['answered']))} of {number(median_of(rows, lambda x: x['requests']))} "
                f"| {number(median_of(rows, lambda x: x['peak_memory_mb']) / 1024, 1)} GB |")

    capacity = (f"{figure([r['capacity_requests_per_second'] for r in o_flood], 1)} requests a second for Oragon and "
                f"{figure([r['capacity_requests_per_second'] for r in l_flood], 1)} for Ollama")
    out += ["", f"**Production overload.** Capacity measured first, at 32 at once: {capacity}.", "",
            "| Test | | Every one answered in | First try / resent / never | Declines | Timed out "
            "| Latency p50 / p95 / p99 | Peak memory |", "|---|---|---|---|---|---|---|---|"]
    tests = [(f"{number(f['requests'])} at once", "flood", i) for i, f in enumerate(o_flood[0]["flood"])]
    tests += [(f"{a['times_capacity']:g} times capacity for 60 s", "arrival_rate", i)
              for i, a in enumerate(o_flood[0]["arrival_rate"])]
    for label, key, i in tests:
        for name, runs in ((oragon, o_flood), (ollama, l_flood)):
            rows = [r[key][i] for r in runs]
            out.append(
                f"| {label} | {name} | {figure([x['makespan_seconds'] for x in rows], unit=' s')} "
                f"| {number(median_of(rows, lambda x: x['answered_first_try']))} / "
                f"{number(median_of(rows, lambda x: x['answered_after_resending']))} / {number(median_of(rows, lambda x: x['never_answered']))} "
                f"| {number(median_of(rows, lambda x: x['declines_total']))} | {number(median_of(rows, lambda x: x['timed_out']))} "
                f"| {number(median_of(rows, lambda x: x['latency_s']['p50']))} / {number(median_of(rows, lambda x: x['latency_s']['p95']))} / "
                f"{number(median_of(rows, lambda x: x['latency_s']['p99']))} s "
                f"| {number((median_of(rows, lambda x: x.get('peak_memory_mb')) or 0) / 1024, 1)} GB |")

    warm = runs_of(report, "oragon", "best settings + warm_prompt")
    cache = runs_of(report, "oragon", "best settings + answer_cache")
    def first(runs, key):
        return [r["first_request"].get(key) for r in runs]
    served = sum(r["repeated"].get("served_from_answer_cache", 0) for r in cache)
    out += ["", "**First request, repeats and long documents**", "", "| | Oragon | Ollama |", "|---|---|---|",
            f"| Process start to the first token of a short answer, median of 5 starts | "
            f"{figure([x / 1000 for x in first(o_best, 'start_to_first_token_ms')], 2, ' s')} | "
            f"{figure([x / 1000 for x in first(l_best, 'start_to_first_token_ms')], 2, ' s')} |",
            f"| First request carrying the 1,577-token prompt, model loaded | "
            f"{figure(first(o_best, 'first_with_system_prompt_ttft_ms'), unit=' ms')} | "
            f"{figure(first(l_best, 'first_with_system_prompt_ttft_ms'), unit=' ms')} |",
            f"| The same, Oragon with `warm_prompt=` | {figure(first(warm, 'first_with_system_prompt_ttft_ms'), unit=' ms')} | |",
            f"| Second request carrying that prompt | {figure(first(o_best, 'second_with_system_prompt_ttft_ms'), unit=' ms')} | "
            f"{figure(first(l_best, 'second_with_system_prompt_ttft_ms'), unit=' ms')} |",
            f"| The same question again, whole answer, median of 10 | with `answer_cache=\"auto\"`: "
            f"{figure([r['repeated']['repeat_answer_ms_p50'] for r in cache], 1, ' ms')} ({served} of "
            f"{sum(r['repeated']['repeats'] for r in cache)} from the cache); "
            f"{figure([r['repeated']['repeat_answer_ms_p50'] for r in o_best], unit=' ms')} without | "
            f"{figure([r['repeated']['repeat_answer_ms_p50'] for r in l_best], unit=' ms')} |",
            f"| A different 3,000-token document each time, first token | "
            f"{figure([r['long_document']['ttft_ms_p50'] for r in o_best], unit=' ms')} | "
            f"{figure([r['long_document']['ttft_ms_p50'] for r in l_best], unit=' ms')} |"]

    def js(runs, n):
        return [at(r["json_schema"], n) for r in runs]
    out += ["", "**Orders read from messages** (JSON that must match a schema), 16 orders:", "", f"| | Oragon | {ollama} |", "|---|---|---|"]
    for n in sorted({row["at_once"] for run in o_best for row in run["json_schema"]}):
        o, l = js(o_best, n), js(l_best, n)
        out.append(f"| {n} at once | {figure([x['answers_per_second'] for x in o], 1, ' a second')}, "
                   f"{min(x['valid'] for x in o)} of {o[0]['requests']} right | "
                   f"{figure([x['answers_per_second'] for x in l], 1, ' a second')}, "
                   f"{min(x['valid'] for x in l)} of {l[0]['requests']} right |")

    def conv(runs, key):
        return statistics.median(r[key]["later_turns_ttft_ms_p50"] for r in runs)

    def conv95(runs, key):
        return statistics.median(r[key]["later_turns_ttft_ms_p95"] for r in runs)
    out += ["", f"**Conversations**: 4 at once, 5 turns each. First token on turns 2 to 5, p50 / p95: "
            f"Oragon {number(conv(o_best, 'conversations'))} / {number(conv95(o_best, 'conversations'))} ms, "
            f"Oragon with `session=` {number(conv(o_best, 'conversations_with_session'))} / "
            f"{number(conv95(o_best, 'conversations_with_session'))} ms, "
            f"Ollama {number(conv(l_best, 'conversations'))} / {number(conv95(l_best, 'conversations'))} ms."]

    large_o, large_l = runs_of(report, "oragon", "larger model"), runs_of(report, "ollama", "larger model")
    draft = runs_of(report, "oragon", "larger model + draft_model")
    def alone(runs, key):
        return figure([r["alone"][key] for r in runs], unit=" tok/s" if "tokens" in key else " ms")
    out += ["", "**One request alone**, 256-token answers:", "", "| | Oragon | Ollama |", "|---|---|---|",
            f"| 0.5B, generation | {alone(o_best, 'tokens_per_second_p50')} | {alone(l_best, 'tokens_per_second_p50')} |",
            f"| 0.5B, first token | {alone(o_best, 'ttft_ms_p50')} | {alone(l_best, 'ttft_ms_p50')} |",
            f"| 1.5B, generation | {alone(large_o, 'tokens_per_second_p50')} | {alone(large_l, 'tokens_per_second_p50')} |",
            f"| 1.5B with `draft_model=` | {alone(draft, 'tokens_per_second_p50')} | |"]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
