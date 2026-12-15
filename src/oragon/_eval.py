"""`oragon eval`: check a model's answers against a case file, for CI.

A case file holds one case per line (JSONL), or a JSON list of cases. Each
case is a prompt (or a list of messages) and a check: `equals`, `contains`,
`regex`, `json_schema`, `choice`, `cites` or `refuses`. Those checks decide
the exit code: 0 when every case passes, 1 otherwise. A case may also carry
a `judge` rubric, scored by a model; the judge is reported and never fails
the run.

`--junit` writes JUnit XML for CI, `--json` the full result, and
`--baseline` compares with an earlier `--json` result, listing what broke
and what got fixed. Works on any server that speaks the OpenAI API.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import typing
import xml.etree.ElementTree as ET

from . import _decide
from ._bench import add_endpoint_args, describe, error_code, make_client, text_of
from ._logging import emit
from ._logging import logger as _root_logger

log = _root_logger.getChild("eval")

KINDS = ("equals", "contains", "regex", "json_schema", "choice", "cites", "refuses", "judge")
_ROLES = ("system", "user", "assistant")
_DEFAULT_REFUSAL = ("NO_ANSWER",)
_ANSWER_LIMIT = 4000

_JUDGE_SYSTEM = (
    "You grade one answer against a rubric. Read the question, the answer and the rubric, "
    "then say whether the answer meets the rubric."
)
_JUDGE_CHOICES = {
    "PASS": "the answer meets the rubric",
    "FAIL": "the answer does not meet the rubric",
}


class CaseFileError(ValueError):
    """A case file or baseline that cannot be used; the message names the
    file and line and says what to fix."""


class Case:
    __slots__ = ("id", "where", "messages", "question", "context", "max_tokens", "check", "judge")

    def __init__(self) -> None:
        self.id = ""
        self.where = ""
        self.messages: typing.List[typing.Dict[str, str]] = []
        self.question = ""
        self.context: typing.Optional[str] = None
        self.max_tokens: typing.Optional[int] = None
        self.check: typing.Dict[str, typing.Any] = {}
        self.judge: typing.Optional[str] = None

    @property
    def kind(self) -> str:
        return str(self.check["kind"])

    @property
    def gating(self) -> bool:
        return self.kind != "judge"


# -- reading the case file ---------------------------------------------------


def _strings(value: typing.Any, where: str, field: str) -> typing.List[str]:
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not items or not all(isinstance(v, str) and v for v in items):
        raise CaseFileError(f"{where}: {field!r} must be a non-empty string or a list of them")
    return list(items)


def _flag(check: typing.Dict[str, typing.Any], key: str, default: bool, where: str) -> bool:
    value = check.get(key, default)
    if not isinstance(value, bool):
        raise CaseFileError(f"{where}: {key!r} must be true or false")
    return value


def _parse_check(raw: typing.Any, where: str) -> typing.Dict[str, typing.Any]:
    if not isinstance(raw, dict):
        raise CaseFileError(f"{where}: 'check' must be an object such as {{\"kind\": \"contains\", \"value\": \"Paris\"}}")
    kind = raw.get("kind", raw.get("type"))
    if kind not in KINDS:
        raise CaseFileError(f"{where}: check kind {kind!r} is not one of {', '.join(KINDS)}")
    check: typing.Dict[str, typing.Any] = {"kind": kind}
    if kind == "equals":
        if not isinstance(raw.get("value"), str):
            raise CaseFileError(f"{where}: an 'equals' check needs a string 'value'")
        check.update(value=raw["value"], ignore_case=_flag(raw, "ignore_case", False, where))
    elif kind == "contains":
        check.update(values=_strings(raw.get("value", raw.get("values")), where, "value"),
                     ignore_case=_flag(raw, "ignore_case", True, where))
    elif kind == "regex":
        pattern = raw.get("pattern", raw.get("value"))
        if not isinstance(pattern, str) or not pattern:
            raise CaseFileError(f"{where}: a 'regex' check needs a 'pattern'")
        flags = re.IGNORECASE if _flag(raw, "ignore_case", False, where) else 0
        try:
            check["pattern"] = re.compile(pattern, flags)
        except re.error as exc:
            raise CaseFileError(f"{where}: the pattern does not compile: {exc}") from None
    elif kind == "json_schema":
        if not isinstance(raw.get("schema"), dict):
            raise CaseFileError(f"{where}: a 'json_schema' check needs a 'schema' object")
        expect = raw.get("expect")
        if expect is not None and not isinstance(expect, dict):
            raise CaseFileError(f"{where}: 'expect' must be an object of field values")
        check.update(schema=raw["schema"], expect=expect or {})
    elif kind == "choice":
        choices, expected = raw.get("choices"), raw.get("expected")
        try:
            labels, _, _ = _decide.parse_choice_format({"type": "choice", "choices": choices})  # type: ignore[misc]
        except (ValueError, TypeError, AttributeError) as exc:
            raise CaseFileError(f"{where}: 'choices' must list at least two labels ({exc})") from None
        if not isinstance(expected, str) or expected.upper() not in {c.upper() for c in labels}:
            raise CaseFileError(f"{where}: 'expected' must be one of the choices: {', '.join(labels)}")
        check.update(choices=choices, expected=expected)
    elif kind == "cites":
        require = raw.get("require", "all")
        if require not in ("all", "any"):
            raise CaseFileError(f"{where}: 'require' must be \"all\" or \"any\"")
        check.update(markers=_strings(raw.get("markers"), where, "markers"), require=require)
    elif kind == "refuses":
        markers = raw.get("markers")
        check["markers"] = _strings(markers, where, "markers") if markers is not None else list(_DEFAULT_REFUSAL)
    elif kind == "judge":
        rubric = raw.get("rubric")
        if not isinstance(rubric, str) or not rubric.strip():
            raise CaseFileError(f"{where}: a 'judge' check needs a 'rubric'")
        check["rubric"] = rubric
    return check


def parse_case(raw: typing.Any, where: str, default_id: str) -> Case:
    """One case from its parsed JSON, checked field by field."""
    if not isinstance(raw, dict):
        raise CaseFileError(f"{where}: a case must be a JSON object")
    case = Case()
    case.where = where
    ident = raw.get("id", default_id)
    if not isinstance(ident, (str, int)) or isinstance(ident, bool) or str(ident) == "":
        raise CaseFileError(f"{where}: 'id' must be a string or a number")
    case.id = str(ident)
    has_messages, has_prompt = "messages" in raw, "prompt" in raw
    if has_messages == has_prompt:
        raise CaseFileError(f"{where}: give either 'prompt' or 'messages'")
    if has_prompt:
        if not isinstance(raw["prompt"], str) or not raw["prompt"].strip():
            raise CaseFileError(f"{where}: 'prompt' must be a non-empty string")
        case.messages = [{"role": "user", "content": raw["prompt"]}]
    else:
        messages = raw["messages"]
        if not isinstance(messages, list) or not messages:
            raise CaseFileError(f"{where}: 'messages' must be a non-empty list")
        for i, message in enumerate(messages):
            if (not isinstance(message, dict) or message.get("role") not in _ROLES
                    or not isinstance(message.get("content"), str)):
                raise CaseFileError(
                    f"{where}: message {i + 1} needs a 'role' ({', '.join(_ROLES)}) and a string 'content'"
                )
            case.messages.append({"role": message["role"], "content": message["content"]})
    system = raw.get("system")
    if system is not None:
        if not isinstance(system, str):
            raise CaseFileError(f"{where}: 'system' must be a string")
        case.messages.insert(0, {"role": "system", "content": system})
    users = [m["content"] for m in case.messages if m["role"] == "user"]
    case.question = users[-1] if users else case.messages[-1]["content"]
    context = raw.get("context")
    if context is not None and not isinstance(context, str):
        raise CaseFileError(f"{where}: 'context' must be a string")
    case.context = context
    max_tokens = raw.get("max_tokens")
    if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1):
        raise CaseFileError(f"{where}: 'max_tokens' must be a positive whole number")
    case.max_tokens = max_tokens
    judge = raw.get("judge")
    if isinstance(judge, dict):
        judge = judge.get("rubric")
    if judge is not None and (not isinstance(judge, str) or not judge.strip()):
        raise CaseFileError(f"{where}: 'judge' must be a rubric string or {{\"rubric\": \"...\"}}")
    if "check" not in raw:
        if judge is None:
            raise CaseFileError(f"{where}: the case has no 'check'")
        case.check = {"kind": "judge", "rubric": judge}
    else:
        case.check = _parse_check(raw["check"], where)
    case.judge = case.check["rubric"] if case.kind == "judge" else judge
    return case


def load_cases(path: str) -> typing.List[Case]:
    """Every case in a JSONL file (one per line; blank lines and lines
    starting with # are skipped), or in a JSON list (`.json`, or a file that
    starts with `[`), optionally as {"cases": [...]}."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise CaseFileError(f"could not read the case file {path}: {exc}") from None
    raws: typing.List[typing.Tuple[typing.Any, str, str]] = []
    if path.lower().endswith(".json") or text.lstrip().startswith("["):
        try:
            doc = json.loads(text)
        except ValueError as exc:
            line = getattr(exc, "lineno", None)
            raise CaseFileError(f"{path}{f':{line}' if line else ''}: not valid JSON ({getattr(exc, 'msg', exc)})") from None
        if isinstance(doc, dict) and isinstance(doc.get("cases"), list):
            doc = doc["cases"]
        if not isinstance(doc, list):
            raise CaseFileError(f"{path}: a JSON case file must be a list of cases, or {{\"cases\": [...]}}")
        raws = [(raw, f"{path} case {i}", f"case-{i}") for i, raw in enumerate(doc, 1)]
    else:
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                raw = json.loads(stripped)
            except ValueError as exc:
                raise CaseFileError(f"{path}:{number}: not valid JSON ({getattr(exc, 'msg', exc)})") from None
            raws.append((raw, f"{path}:{number}", f"line-{number}"))
    if not raws:
        raise CaseFileError(f"{path} holds no cases")
    cases, seen = [], {}
    for raw, where, default_id in raws:
        case = parse_case(raw, where, default_id)
        if case.id in seen:
            raise CaseFileError(f"{where}: id {case.id!r} is already used at {seen[case.id]}")
        seen[case.id] = where
        cases.append(case)
    return cases


# -- running a case ----------------------------------------------------------


def _messages(case: Case) -> typing.List[typing.Any]:
    from .utils.message_utils import assistant, system, user

    build = {"system": system, "user": user, "assistant": assistant}
    return [build[m["role"]](m["content"]) for m in case.messages]


def _found(needle: str, haystack: str, ignore_case: bool) -> bool:
    return needle.lower() in haystack.lower() if ignore_case else needle in haystack


def _verdict_text(case: Case, answer: str) -> typing.Tuple[bool, str]:
    """Pass or fail, and why, for the checks that read the answer's text."""
    check, kind = case.check, case.kind
    if kind == "equals":
        got, want = answer.strip(), check["value"].strip()
        same = got.lower() == want.lower() if check["ignore_case"] else got == want
        return same, "" if same else f"expected {want!r}, got {got[:80]!r}"
    if kind == "contains":
        missing = [v for v in check["values"] if not _found(v, answer, check["ignore_case"])]
        return not missing, "" if not missing else "missing " + ", ".join(repr(v) for v in missing)
    if kind == "regex":
        hit = check["pattern"].search(answer) is not None
        return hit, "" if hit else f"no match for {check['pattern'].pattern!r}"
    if kind == "cites":
        present = [m for m in check["markers"] if m in answer]
        ok = bool(present) if check["require"] == "any" else len(present) == len(check["markers"])
        missing = [m for m in check["markers"] if m not in present]
        return ok, "" if ok else "no citation " + ", ".join(missing)
    if kind == "refuses":
        ok = any(_found(m, answer, True) for m in check["markers"])
        return ok, "" if ok else "answered instead of declining with " + " or ".join(check["markers"])
    return True, ""


def run_case(client: typing.Any, case: Case, settings: typing.Any) -> typing.Dict[str, typing.Any]:
    """Run one case. Never raises: a failed request is an `error` result."""
    from .types.settings import Settings

    if case.max_tokens:
        settings = Settings(max_tokens=case.max_tokens, temperature=settings.temperature)
    extra = {"context": case.context} if case.context is not None else {}
    result: typing.Dict[str, typing.Any] = {"id": case.id, "check": case.kind, "status": "error", "detail": "", "answer": ""}
    started = time.perf_counter()
    try:
        if case.kind == "json_schema":
            try:
                data = client.chat.generate(messages=_messages(case), response_schema=case.check["schema"],
                                            settings=settings, **extra)
            except _decide.ExtractionError as exc:
                result.update(status="fail", detail="; ".join(exc.errors), answer=exc.text)
            else:
                result["answer"] = data if not hasattr(data, "choices") else text_of(data)
                wrong = [f"{k}: expected {v!r}, got {data.get(k)!r}" for k, v in case.check["expect"].items()
                         if not isinstance(data, dict) or data.get(k) != v]
                result.update(status="fail" if wrong else "pass", detail="; ".join(wrong))
        elif case.kind == "choice":
            decision = client.chat.generate(
                messages=_messages(case), settings=settings,
                response_format={"type": "choice", "choices": case.check["choices"]}, **extra,
            )
            result["answer"] = decision.choice if decision.matched else decision.text
            ok = bool(decision.matched) and str(decision.choice).upper() == case.check["expected"].upper()
            result.update(status="pass" if ok else "fail",
                          detail="" if ok else f"expected {case.check['expected']}, got {decision.choice or 'no label'}")
        else:
            answer = text_of(client.chat.generate(messages=_messages(case), settings=settings, **extra))
            result["answer"] = answer
            if case.kind == "judge":
                result["status"] = "judged"
            else:
                ok, why = _verdict_text(case, answer)
                result.update(status="pass" if ok else "fail", detail=why)
    except Exception as exc:  # a failed request fails the case, not the run
        result.update(status="error", detail=f"{error_code(exc)}: {str(exc)[:200]}")
        log.debug("case %s failed: %s", case.id, exc)
    result["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
    if isinstance(result["answer"], str):
        result["answer"] = result["answer"][:_ANSWER_LIMIT]
    return result


def judge_case(judge: typing.Any, case: Case, answer: typing.Any) -> typing.Dict[str, typing.Any]:
    """The judge's verdict on one answer: pass, fail, unclear or error.
    Reported only; it never changes the exit code."""
    from .types.settings import Settings
    from .utils.message_utils import system, user

    text = answer if isinstance(answer, str) else json.dumps(answer)
    prompt = f"Question:\n{case.question}\n\nAnswer:\n{text}\n\nRubric:\n{case.judge}"
    try:
        decision = judge.chat.generate(
            messages=[system(_JUDGE_SYSTEM), user(prompt)],
            response_format={"type": "choice", "choices": _JUDGE_CHOICES},
            settings=Settings(temperature=0.0, max_tokens=256),
        )
    except Exception as exc:
        return {"verdict": "error", "reason": f"{error_code(exc)}: {str(exc)[:200]}"}
    verdict = str(decision.choice).lower() if decision.matched else "unclear"
    return {"verdict": verdict, "reason": (decision.reason or "")[:500]}


# -- results -----------------------------------------------------------------


def summarize(cases: typing.Sequence[Case], results: typing.Sequence[typing.Dict[str, typing.Any]]) -> typing.Dict[str, typing.Any]:
    gated = [r for c, r in zip(cases, results) if c.gating]
    judged = [r["judge"]["verdict"] for r in results if "judge" in r]
    return {
        "cases": len(results),
        "checked": len(gated),
        "passed": sum(1 for r in gated if r["status"] == "pass"),
        "failed": sum(1 for r in gated if r["status"] == "fail"),
        "errors": sum(1 for r in gated if r["status"] == "error"),
        "judge": {v: judged.count(v) for v in sorted(set(judged))},
    }


def load_baseline(path: str) -> typing.Dict[str, str]:
    """{case id: status} from an earlier `--json` result."""
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise CaseFileError(f"could not read the baseline {path}: {exc}") from None
    cases = doc.get("cases") if isinstance(doc, dict) else None
    if not isinstance(cases, list):
        raise CaseFileError(f"{path} is not an `oragon eval --json` result: it has no 'cases' list")
    statuses = {}
    for entry in cases:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and isinstance(entry.get("status"), str):
            statuses[entry["id"]] = entry["status"]
    return statuses


def compare(previous: typing.Dict[str, str], results: typing.Sequence[typing.Dict[str, typing.Any]]) -> typing.Dict[str, typing.List[str]]:
    """What changed since the baseline. `judged` cases are left out: they
    never gate, so they cannot regress."""
    now = {r["id"]: r["status"] for r in results if r["status"] != "judged"}
    before = {k: v for k, v in previous.items() if v != "judged"}
    return {
        "regressions": [i for i, s in now.items() if before.get(i) == "pass" and s != "pass"],
        "fixes": [i for i, s in now.items() if i in before and before[i] != "pass" and s == "pass"],
        "new": [i for i in now if i not in before],
        "removed": [i for i in before if i not in now],
    }


def junit_xml(
    cases: typing.Sequence[Case], results: typing.Sequence[typing.Dict[str, typing.Any]], seconds: float
) -> bytes:
    """JUnit XML: one test case per case; judge verdicts in system-out."""
    summary = summarize(cases, results)
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", {
        "name": "oragon eval", "tests": str(len(results)), "failures": str(summary["failed"]),
        "errors": str(summary["errors"]), "skipped": "0", "time": f"{seconds:.3f}",
    })
    for case, result in zip(cases, results):
        node = ET.SubElement(suite, "testcase", {
            "classname": f"oragon.eval.{case.kind}", "name": case.id,
            "time": f"{result['latency_ms'] / 1000.0:.3f}",
        })
        if result["status"] == "fail":
            ET.SubElement(node, "failure", {"message": result["detail"] or "check failed", "type": case.kind}).text = (
                f"{case.where}\nanswer: {_short(result['answer'], 1000)}"
            )
        elif result["status"] == "error":
            ET.SubElement(node, "error", {"message": result["detail"], "type": "request"}).text = case.where
        if "judge" in result:
            ET.SubElement(node, "system-out").text = (
                f"judge (not gating): {result['judge']['verdict']}. {result['judge']['reason']}"
            )
    return ET.tostring(suites, encoding="utf-8", xml_declaration=True)


def _short(value: typing.Any, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def report(
    endpoint: typing.Dict[str, typing.Any],
    results: typing.Sequence[typing.Dict[str, typing.Any]],
    summary: typing.Dict[str, typing.Any],
    changes: typing.Optional[typing.Dict[str, typing.List[str]]],
    baseline: typing.Optional[str],
) -> typing.List[str]:
    from ._bench import _table

    lines = [f"{len(results)} case(s) on {endpoint['server']} at {endpoint['base_url']}, model {endpoint['model'] or '-'}", ""]
    rows = []
    for r in results:
        note = r["detail"]
        if "judge" in r:
            note = f"{note}; judge: {r['judge']['verdict']}" if note else f"judge: {r['judge']['verdict']}"
        rows.append([r["id"], r["check"], r["status"], f"{r['latency_ms']:.0f}", _short(note, 70) if note else ""])
    lines.extend(_table(("id", "check", "result", "ms", "note"), rows, "lllrl"))
    lines.append("")
    tail = f"passed {summary['passed']} of {summary['checked']}"
    if summary["failed"] or summary["errors"]:
        tail += f" ({summary['failed']} failed, {summary['errors']} error)"
    if summary["judge"]:
        tail += "; judge (not gating): " + ", ".join(f"{n} {v}" for v, n in summary["judge"].items())
    lines.append(tail)
    if changes is not None:
        lines.append(f"against {baseline}: {len(changes['regressions'])} regression(s), {len(changes['fixes'])} fix(es)")
        by_id = {r["id"]: r for r in results}
        lines.extend(f"  regression: {i} ({_short(by_id[i]['detail'] or by_id[i]['status'], 60)})" for i in changes["regressions"])
        lines.extend(f"  fixed: {i}" for i in changes["fixes"])
        if changes["new"]:
            lines.append(f"  new: {', '.join(changes['new'])}")
        if changes["removed"]:
            lines.append(f"  no longer in the file: {', '.join(changes['removed'])}")
    return lines


# -- the command -------------------------------------------------------------


def add_parser(subparsers: typing.Any) -> argparse.ArgumentParser:
    """Add `eval` to the CLI's subcommands."""
    parser = subparsers.add_parser(
        "eval",
        help="check a model's answers against a case file (exit 1 on any failure)",
        description="Run every case in a JSONL or JSON case file on a server and check the answers. "
        "Exit code 0 when every check passes, 1 otherwise. Judge scores are reported, never gating.",
    )
    parser.add_argument("cases", metavar="CASES.jsonl", help="the case file")
    add_endpoint_args(parser)
    parser.add_argument("--concurrency", type=int, default=4, help="cases run at once (default: 4)")
    parser.add_argument("--max-tokens", type=int, default=512, help="answer budget per case (default: 512)")
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default: 0)")
    parser.add_argument("--junit", default=None, metavar="FILE", help="write JUnit XML here")
    parser.add_argument("--json", default=None, metavar="FILE", help="write the full result as JSON here ('-' for stdout)")
    parser.add_argument("--baseline", default=None, metavar="FILE", help="an earlier --json result to compare with")
    parser.add_argument("--judge-base-url", default=None, help="the judge's server (default: the same server)")
    parser.add_argument("--judge-model", default=None, help="the judge's model (default: --model)")
    parser.add_argument("--judge-api-key", default=None, help="the judge server's API key")
    parser.add_argument("--no-judge", action="store_true", help="skip judge rubrics")
    parser.set_defaults(handler=run)
    return parser


def _write(path: str, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)


def run(args: argparse.Namespace) -> int:
    """Run `oragon eval`. 0 when every check passes, 1 when any fails or the
    server cannot be used, 2 when the case file or arguments are wrong."""
    from ._version import __version__
    from .local.errors import LocalEngineError
    from .types.settings import Settings

    try:
        if args.concurrency < 1:
            raise CaseFileError("--concurrency must be at least 1")
        if args.max_tokens < 1:
            raise CaseFileError("--max-tokens must be at least 1")
        cases = load_cases(args.cases)
        previous = load_baseline(args.baseline) if args.baseline else None
    except CaseFileError as exc:
        log.error("%s", exc)
        return 2

    client = make_client(args.base_url, args.model, args.api_key, args.timeout)
    judge = client
    try:
        try:
            endpoint = describe(client, args.model)
        except LocalEngineError as exc:
            log.error("%s", exc)
            return 1
        wants_judge = not args.no_judge and any(c.judge for c in cases)
        if wants_judge and (args.judge_base_url or args.judge_model):
            judge = make_client(args.judge_base_url or args.base_url, args.judge_model or args.model,
                                args.judge_api_key if args.judge_base_url else (args.judge_api_key or args.api_key),
                                args.timeout)
        settings = Settings(max_tokens=args.max_tokens, temperature=args.temperature)
        log.info("running %d case(s) on %s, %d at a time", len(cases), endpoint["server"], args.concurrency)

        def one(case: Case) -> typing.Dict[str, typing.Any]:
            result = run_case(client, case, settings)
            if wants_judge and case.judge and result["status"] != "error":
                result["judge"] = judge_case(judge, case, result["answer"])
            return result

        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency, thread_name_prefix="oragon-eval") as pool:
            results = list(pool.map(one, cases))
        seconds = time.perf_counter() - started
    finally:
        if judge is not client:
            judge.close()
        client.close()

    summary = summarize(cases, results)
    changes = compare(previous, results) if previous is not None else None
    document: typing.Dict[str, typing.Any] = {
        "tool": "oragon eval", "version": __version__, "cases_file": args.cases, **endpoint,
        "seconds": round(seconds, 3), "summary": summary, "cases": results,
    }
    if changes is not None:
        document["baseline"] = {"file": args.baseline, **changes}
    try:
        if args.junit:
            _write(args.junit, junit_xml(cases, results, seconds))
        if args.json and args.json != "-":
            _write(args.json, json.dumps(document, indent=2).encode("utf-8"))
    except OSError as exc:
        log.error("could not write the results: %s", exc)
        return 2
    if args.json == "-":
        emit(json.dumps(document, indent=2))
    else:
        for line in report(endpoint, results, summary, changes, args.baseline):
            emit(line)
    return 0 if summary["passed"] == summary["checked"] else 1


__all__ = ["add_parser", "run", "load_cases", "CaseFileError"]
