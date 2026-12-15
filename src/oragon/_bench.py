"""`oragon bench`: speed and answer quality under load, on any server.

Runs a ladder of concurrency levels against a server that speaks the OpenAI
API (Oragon's engine, Ollama, LM Studio, other open servers, a cloud API) and reports, per
level, what a caller feels: time to the first token, the gap between tokens,
tokens per second per request and in total, requests per second, errors by
code, and the share of answers that still pass a check (`--check`) while the
server is busy. `--compare` runs the same ladder on a second server and puts
the two side by side. `--audio` measures speech to text instead: word error
rate against a reference, and the real-time factor.

Everything is measured from the client side, with one bounded thread pool
per level. Requests are not retried: a busy answer counts as an error, which
is the point of measuring under load.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import itertools
import json
import os
import re
import threading
import time
import typing
import wave

from . import _decide
from ._logging import emit
from ._logging import logger as _root_logger

log = _root_logger.getChild("bench")

DEFAULT_PROMPT = "In two sentences, explain why the sky is blue."
DEFAULT_LEVELS = (1, 2, 4, 8)
DEFAULT_REQUESTS = 8
MAX_CONCURRENCY = 256


# -- shared with `oragon eval` ---------------------------------------------


def add_endpoint_args(parser: argparse.ArgumentParser) -> None:
    """The flags that say which server and model to use."""
    parser.add_argument(
        "--base-url", default="auto",
        help="the server's address, such as http://127.0.0.1:11434/v1, or 'auto' "
        "to find one running on this machine (default: auto)",
    )
    parser.add_argument("--model", default=None, help="the model to use (default: the first the server lists)")
    parser.add_argument("--api-key", default=None, help="the server's API key, when it needs one")
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="seconds to wait for one answer (default: 300)"
    )


def make_client(base_url: str, model: typing.Optional[str], api_key: typing.Optional[str], timeout: float) -> typing.Any:
    """A client on the server, with retries off so every failure is counted."""
    from .client import Oragon

    client = Oragon(base_url=base_url, model=model, api_key=api_key, timeout=timeout)
    transport = getattr(client, "_transport", None)
    if transport is not None:
        transport._retries = 0
    return client


def describe(client: typing.Any, model: typing.Optional[str]) -> typing.Dict[str, typing.Any]:
    """Which server and model a client reaches. Finds the server, so a
    server that is not there fails here, before any measuring."""
    server = client.server
    name = model or (server.models[0] if server.models else None)
    return {"server": server.name, "runtime": server.runtime, "base_url": server.base_url, "model": name}


def error_code(exc: BaseException) -> str:
    """The SDK's stable code for a failure, for counting and reports."""
    code = getattr(exc, "error_code", None)
    if isinstance(code, str) and code:
        return code
    if isinstance(exc, _decide.ExtractionError):
        return "invalid_output"
    return "client_error"


def percentile(values: typing.Sequence[float], share: float) -> typing.Optional[float]:
    """The `share` percentile (0..1) by linear interpolation, None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * share
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def text_of(response: typing.Any) -> str:
    """The answer text of a `ChatCompletionResponse`, or ''."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    return getattr(choices[0].message, "content", None) or ""


def completion_tokens(response: typing.Any) -> int:
    usage = getattr(response, "usage", None)
    if isinstance(usage, dict):
        value = usage.get("completion_tokens")
        return value if isinstance(value, int) and value > 0 else 0
    return 0


# -- word error rate -------------------------------------------------------

_PUNCTUATION = re.compile(r"[^\w\s]")


def words(text: str) -> typing.List[str]:
    """Lowercase words with punctuation stripped."""
    return _PUNCTUATION.sub("", (text or "").lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance divided by the reference's word count."""
    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, other in enumerate(hyp, 1):
            current[j] = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + (word != other),  # substitution
            )
        previous = current
    return previous[-1] / len(ref)


# -- one request -----------------------------------------------------------


class Check:
    """What an answer must satisfy to pass under load."""

    def __init__(self, spec: typing.Optional[str]):
        self.kind: typing.Optional[str] = None
        self.word = ""
        self.labels: typing.Tuple[str, ...] = ()
        self.schema: typing.Dict[str, typing.Any] = {}
        if not spec:
            return
        kind, _, rest = spec.partition(":")
        kind = kind.strip().lower()
        if kind == "contains":
            if not rest.strip():
                raise ValueError("--check contains:WORD needs a word")
            self.kind, self.word = kind, rest.strip()
        elif kind == "choice":
            labels = tuple(x.strip() for x in (rest or "yes,no").split(",") if x.strip())
            _decide.parse_choice_format({"type": "choice", "choices": labels})  # validates
            self.kind, self.labels = kind, labels
        elif kind == "json":
            self.kind = kind
            if rest.strip():
                self.schema = _read_schema(rest.strip())
        else:
            raise ValueError(f"--check {spec!r} is not a check; use json, json:SCHEMA.json, choice:A,B or contains:WORD")

    def describe(self) -> str:
        if self.kind == "contains":
            return f"contains {self.word!r}"
        if self.kind == "choice":
            return "one of " + ", ".join(self.labels)
        if self.kind == "json":
            return "valid JSON" + (" for the schema" if self.schema else "")
        return ""


def _read_schema(path: str) -> typing.Dict[str, typing.Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            schema = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read the JSON schema {path}: {exc}") from exc
    if not isinstance(schema, dict):
        raise ValueError(f"{path} does not hold a JSON schema object")
    return schema


class Sample:
    """What one request measured."""

    __slots__ = ("ok", "code", "latency", "ttft", "itl", "tokens", "decode_tps", "passed", "wer", "rtf")

    def __init__(self) -> None:
        self.ok = False
        self.code: typing.Optional[str] = None
        self.latency = 0.0
        self.ttft: typing.Optional[float] = None
        self.itl: typing.Optional[float] = None
        self.tokens = 0
        self.decode_tps: typing.Optional[float] = None
        self.passed: typing.Optional[bool] = None
        self.wer: typing.Optional[float] = None
        self.rtf: typing.Optional[float] = None


def _settings(max_tokens: int, temperature: typing.Optional[float]) -> typing.Any:
    from .types.settings import Settings

    return Settings(max_tokens=max_tokens, temperature=temperature)


def _chat_once(client: typing.Any, prompt: str, check: Check, settings: typing.Any) -> Sample:
    from .utils.message_utils import user

    sample = Sample()
    messages = [user(prompt)]
    started = time.perf_counter()
    try:
        if check.kind == "choice":
            # A label is parsed from the whole reply, so it is not streamed:
            # this level reports latency, not time to first token.
            decision = client.chat.generate(
                messages=messages, settings=settings,
                response_format={"type": "choice", "choices": list(check.labels)},
            )
            sample.latency = time.perf_counter() - started
            sample.tokens = completion_tokens(decision.response)
            sample.passed = bool(decision.matched)
        else:
            # The JSON check asks the server exactly as `response_schema`
            # does while streaming, and checks the whole answer the same way
            # afterwards, so the stream keeps its token counts.
            directive = None
            if check.kind == "json":
                directive = {"kind": "json", **({"schema": check.schema} if check.schema else {})}
            parts: typing.List[str] = []
            chunks = 0
            first: typing.Optional[float] = None
            final: typing.Any = None
            for item in client.chat.generate(messages=messages, settings=settings, stream=True, directive=directive):
                if isinstance(item, str):
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                    parts.append(item)
                else:
                    final = item
            ended = time.perf_counter()
            sample.latency = ended - started
            sample.ttft = (first - started) if first is not None else None
            # Servers that do not report usage on a stream: count the pieces.
            sample.tokens = completion_tokens(final) or chunks
            if first is not None and sample.tokens > 1:
                sample.itl = (ended - first) / (sample.tokens - 1)
                sample.decode_tps = (sample.tokens - 1) / (ended - first) if ended > first else None
            text = "".join(parts)
            if check.kind == "contains":
                sample.passed = check.word.lower() in text.lower()
            elif check.kind == "json":
                _, errors = _decide.check_json_reply(check.schema, text.strip())
                sample.passed = not errors
        sample.ok = True
    except Exception as exc:  # every failure is counted, none stops the run
        sample.latency = time.perf_counter() - started
        sample.code = error_code(exc)
        if check.kind:
            sample.passed = False
        log.debug("request failed (%s): %s", sample.code, exc)
    return sample


class Audio:
    """A recording read once, with its length."""

    def __init__(self, path: str, reference: str):
        try:
            with open(path, "rb") as fh:
                self.data = fh.read()
        except OSError as exc:
            raise ValueError(f"could not read {path}: {exc}") from exc
        self.format = (os.path.splitext(path)[1].lstrip(".") or "wav").lower()
        self.reference = reference
        self.seconds = _wav_seconds(self.data)


def _wav_seconds(data: bytes) -> typing.Optional[float]:
    try:
        with wave.open(io.BytesIO(data)) as fh:
            rate = fh.getframerate()
            return fh.getnframes() / float(rate) if rate else None
    except (wave.Error, EOFError, OSError):
        return None


def _speech_once(client: typing.Any, audio: Audio, model: typing.Optional[str]) -> Sample:
    sample = Sample()
    started = time.perf_counter()
    try:
        transcript = client.audio.transcribe(audio.data, model=model, format=audio.format)
        sample.latency = time.perf_counter() - started
        sample.wer = word_error_rate(audio.reference, transcript.text)
        seconds = audio.seconds or (transcript.duration if transcript.duration else None)
        sample.rtf = sample.latency / seconds if seconds else None
        sample.ok = True
    except Exception as exc:
        sample.latency = time.perf_counter() - started
        sample.code = error_code(exc)
        log.debug("request failed (%s): %s", sample.code, exc)
    return sample


# -- one level, one ladder ---------------------------------------------------


def _ms(value: typing.Optional[float]) -> typing.Optional[float]:
    return round(value * 1000.0, 1) if value is not None else None


def _mean(values: typing.Sequence[float]) -> typing.Optional[float]:
    return sum(values) / len(values) if values else None


def _round(value: typing.Optional[float], digits: int = 2) -> typing.Optional[float]:
    return round(value, digits) if value is not None else None


def summarize(concurrency: int, samples: typing.Sequence[Sample], wall: float, speech: bool) -> typing.Dict[str, typing.Any]:
    """One level's figures, as plain numbers (milliseconds, per second)."""
    ok = [s for s in samples if s.ok]
    errors: typing.Dict[str, int] = {}
    for s in samples:
        if not s.ok and s.code:
            errors[s.code] = errors.get(s.code, 0) + 1
    latencies = [s.latency for s in ok]
    level: typing.Dict[str, typing.Any] = {
        "concurrency": concurrency,
        "requests": len(samples),
        "ok": len(ok),
        "errors": errors,
        "wall_s": round(wall, 3),
        "requests_per_s": _round(len(ok) / wall if wall > 0 else None),
        "latency_ms_p50": _ms(percentile(latencies, 0.5)),
        "latency_ms_p95": _ms(percentile(latencies, 0.95)),
    }
    if speech:
        wers = [s.wer for s in ok if s.wer is not None]
        rtfs = [s.rtf for s in ok if s.rtf is not None]
        level.update({
            "wer": _round(_mean(wers), 4),
            "rtf_p50": _round(percentile(rtfs, 0.5), 3),
            "rtf_p95": _round(percentile(rtfs, 0.95), 3),
        })
        return level
    ttfts = [s.ttft for s in ok if s.ttft is not None]
    itls = [s.itl for s in ok if s.itl is not None]
    rates = [s.decode_tps for s in ok if s.decode_tps is not None]
    checked = [s for s in samples if s.passed is not None]
    level.update({
        "ttft_ms_p50": _ms(percentile(ttfts, 0.5)),
        "ttft_ms_p95": _ms(percentile(ttfts, 0.95)),
        "itl_ms_p50": _ms(percentile(itls, 0.5)),
        "tokens": sum(s.tokens for s in ok),
        "tokens_per_s_per_request": _round(percentile(rates, 0.5), 1),
        "tokens_per_s_total": _round(sum(s.tokens for s in ok) / wall if wall > 0 else None, 1),
        "pass_rate": _round(sum(1 for s in checked if s.passed) / len(checked), 4) if checked else None,
    })
    return level


def run_level(
    work: typing.Callable[[int], Sample], concurrency: int, requests: int
) -> typing.Tuple[typing.List[Sample], float]:
    """`requests` calls of `work`, at most `concurrency` at a time."""
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="oragon-bench") as pool:
        samples = list(pool.map(work, range(requests)))
    return samples, time.perf_counter() - started


def run_ladder(
    *,
    base_url: str,
    model: typing.Optional[str],
    api_key: typing.Optional[str],
    timeout: float,
    levels: typing.Sequence[int],
    requests: int,
    prompts: typing.Sequence[str] = (DEFAULT_PROMPT,),
    max_tokens: int = 128,
    temperature: typing.Optional[float] = None,
    check: typing.Optional[Check] = None,
    audio: typing.Optional[Audio] = None,
    warmup: int = 1,
) -> typing.Dict[str, typing.Any]:
    """Measure one server at every level. Raises the SDK's typed error when
    the server cannot be reached."""
    check = check or Check(None)
    client = make_client(base_url, model, api_key, timeout)
    try:
        endpoint = describe(client, model)
        settings = _settings(max_tokens, temperature)
        counter = itertools.count()
        lock = threading.Lock()

        def work(_: int) -> Sample:
            if audio is not None:
                return _speech_once(client, audio, model)
            with lock:
                n = next(counter)
            return _chat_once(client, prompts[n % len(prompts)], check, settings)

        for _ in range(max(0, warmup)):
            # The first request loads the model on many servers; it is not
            # what a busy server feels like, so it is not counted.
            first = work(0)
            if not first.ok:
                log.warning("the warm-up request failed (%s)", first.code)
        result: typing.Dict[str, typing.Any] = dict(endpoint)
        result["mode"] = "speech" if audio is not None else "chat"
        result["check"] = check.describe() or None
        result["levels"] = []
        for level in levels:
            count = max(requests, level)
            log.info("%s: %d request(s) at concurrency %d", endpoint["server"], count, level)
            samples, wall = run_level(work, level, count)
            result["levels"].append(summarize(level, samples, wall, audio is not None))
        return result
    finally:
        client.close()


# -- reporting ---------------------------------------------------------------


def _cell(value: typing.Any, unit: str = "", digits: int = 0) -> str:
    if value is None:
        return "-"
    if unit == "%":
        return f"{value * 100:.0f}%"
    if isinstance(value, float):
        return f"{value:.{digits}f}{unit}"
    return f"{value}{unit}"


def _errors_text(errors: typing.Dict[str, int]) -> str:
    return ", ".join(f"{code} x{count}" for code, count in sorted(errors.items())) or "-"


def _table(
    header: typing.Sequence[str], rows: typing.Sequence[typing.Sequence[str]], align: typing.Optional[str] = None
) -> typing.List[str]:
    """A plain text table; `align` has one letter per column, l or r (default:
    the first column left, the rest right)."""
    align = align or "l" + "r" * (len(header) - 1)
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    out = ["  ".join(str(c).ljust(w) if a == "l" else str(c).rjust(w) for c, w, a in zip(row, widths, align)).rstrip()
           for row in [header, *rows]]
    out.insert(1, "  ".join("-" * w for w in widths))
    return out


def _row(level: typing.Dict[str, typing.Any], speech: bool) -> typing.List[str]:
    if speech:
        return [
            str(level["concurrency"]), str(level["ok"]), str(sum(level["errors"].values())),
            _cell(level["latency_ms_p50"], " ms"), _cell(level["latency_ms_p95"], " ms"),
            _cell(level["rtf_p50"], "", 3), _cell(level["wer"], "%"), _cell(level["requests_per_s"], "", 2),
        ]
    return [
        str(level["concurrency"]), str(level["ok"]), str(sum(level["errors"].values())),
        _cell(level["ttft_ms_p50"], " ms"), _cell(level["ttft_ms_p95"], " ms"), _cell(level["itl_ms_p50"], " ms", 1),
        _cell(level["tokens_per_s_per_request"], "", 1), _cell(level["tokens_per_s_total"], "", 1),
        _cell(level["requests_per_s"], "", 2), _cell(level["pass_rate"], "%"),
    ]


_CHAT_HEADER = ("conc", "ok", "err", "TTFT p50", "TTFT p95", "ITL", "tok/s req", "tok/s all", "req/s", "pass")
_SPEECH_HEADER = ("conc", "ok", "err", "time p50", "time p95", "RTF", "WER", "req/s")


def report(results: typing.Sequence[typing.Dict[str, typing.Any]]) -> typing.List[str]:
    """The result tables, as lines."""
    lines: typing.List[str] = []
    speech = results[0]["mode"] == "speech"
    for label, result in zip("AB", results):
        tag = f"{label}: " if len(results) > 1 else ""
        lines.append(f"{tag}{result['server']} at {result['base_url']}, model {result['model'] or '-'}")
    if results[0].get("check"):
        lines.append(f"check: {results[0]['check']}")
    lines.append("")
    if len(results) == 1:
        result = results[0]
        rows = [_row(level, speech) for level in result["levels"]]
        lines.extend(_table(_SPEECH_HEADER if speech else _CHAT_HEADER, rows))
        failing = [(lv["concurrency"], lv["errors"]) for lv in result["levels"] if lv["errors"]]
    else:
        lines.extend(_compare(results, speech))
        failing = []
        for label, result in zip("AB", results):
            failing.extend((f"{label} {lv['concurrency']}", lv["errors"]) for lv in result["levels"] if lv["errors"])
    if failing:
        lines.append("")
        lines.extend(f"errors at {where}: {_errors_text(errors)}" for where, errors in failing)
    return lines


def _compare(results: typing.Sequence[typing.Dict[str, typing.Any]], speech: bool) -> typing.List[str]:
    a, b = results
    by_level = {lv["concurrency"]: lv for lv in b["levels"]}
    if speech:
        metrics = (("time p50", "latency_ms_p50", " ms", 0), ("RTF", "rtf_p50", "", 3), ("WER", "wer", "%", 0),
                   ("req/s", "requests_per_s", "", 2))
    else:
        metrics = (("TTFT p50", "ttft_ms_p50", " ms", 0), ("TTFT p95", "ttft_ms_p95", " ms", 0),
                   ("tok/s all", "tokens_per_s_total", "", 1), ("req/s", "requests_per_s", "", 2),
                   ("pass", "pass_rate", "%", 0))
    header = ["conc", *(f"{name} A / B" for name, _, _, _ in metrics), "err A / B"]
    rows = []
    for level in a["levels"]:
        other = by_level.get(level["concurrency"], {})
        row = [str(level["concurrency"])]
        for _, key, unit, digits in metrics:
            row.append(f"{_cell(level.get(key), unit, digits)} / {_cell(other.get(key), unit, digits)}")
        row.append(f"{sum(level['errors'].values())} / {sum(other.get('errors', {}).values()) if other else '-'}")
        rows.append(row)
    return _table(header, rows)


# -- the command -------------------------------------------------------------


def _levels(raw: str) -> typing.List[int]:
    try:
        levels = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{raw!r} is not a list of numbers such as 1,2,4,8") from None
    if not levels or any(n < 1 or n > MAX_CONCURRENCY for n in levels):
        raise argparse.ArgumentTypeError(f"each concurrency level must be between 1 and {MAX_CONCURRENCY}")
    return levels


def read_prompts(path: str) -> typing.List[str]:
    """One prompt per non-empty line."""
    try:
        with open(path, encoding="utf-8") as fh:
            prompts = [line.strip() for line in fh if line.strip()]
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"could not read the prompts file {path}: {exc}") from exc
    if not prompts:
        raise ValueError(f"{path} holds no prompts: write one per line")
    return prompts


def add_parser(subparsers: typing.Any) -> argparse.ArgumentParser:
    """Add `bench` to the CLI's subcommands."""
    parser = subparsers.add_parser(
        "bench",
        help="measure speed and answer quality under load on any OpenAI-compatible server",
        description="Measure a server at several concurrency levels: time to first token, "
        "tokens per second, requests per second, errors and the share of answers that pass a check.",
    )
    add_endpoint_args(parser)
    parser.add_argument("--concurrency", type=_levels, default=list(DEFAULT_LEVELS),
                        help="concurrency levels to measure, comma separated (default: 1,2,4,8)")
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS,
                        help=f"requests per level, at least the level itself (default: {DEFAULT_REQUESTS})")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", default=None, help="the prompt to send")
    prompt.add_argument("--prompts", default=None, metavar="FILE", help="a file with one prompt per line, used in turn")
    parser.add_argument("--max-tokens", type=int, default=128, help="answer budget per request (default: 128)")
    parser.add_argument("--temperature", type=float, default=None, help="sampling temperature (default: the server's)")
    parser.add_argument("--check", default=None,
                        help="what an answer must satisfy: json, json:SCHEMA.json, choice:A,B,C or contains:WORD")
    parser.add_argument("--warmup", type=int, default=1, help="uncounted requests before measuring (default: 1)")
    parser.add_argument("--compare", default=None, metavar="URL", help="a second server to measure the same way")
    parser.add_argument("--compare-model", default=None, help="the model on the second server (default: --model)")
    parser.add_argument("--compare-api-key", default=None, help="the second server's API key (default: --api-key)")
    parser.add_argument("--audio", default=None, metavar="FILE", help="measure speech to text with this recording")
    parser.add_argument("--reference", default=None, help="what the recording says, for the word error rate")
    parser.add_argument("--json", action="store_true", help="write the results as JSON")
    parser.set_defaults(handler=run)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run `oragon bench`. 0 when it measured, 1 when a server could not be
    used or every request failed, 2 when the arguments are wrong."""
    from .local.errors import LocalEngineError

    try:
        if args.requests < 1:
            raise ValueError("--requests must be at least 1")
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be at least 1")
        audio = None
        if args.audio or args.reference is not None:
            if not args.audio or args.reference is None:
                raise ValueError("speech mode needs both --audio FILE and --reference TEXT")
            if args.check:
                raise ValueError("--check applies to chat; speech mode reports the word error rate instead")
            audio = Audio(args.audio, args.reference)
        check = Check(args.check)
        prompts = read_prompts(args.prompts) if args.prompts else [args.prompt or DEFAULT_PROMPT]
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    targets = [(args.base_url, args.model, args.api_key)]
    if args.compare:
        targets.append((args.compare, args.compare_model or args.model, args.compare_api_key or args.api_key))
    results = []
    for base_url, model, api_key in targets:
        try:
            results.append(run_ladder(
                base_url=base_url, model=model, api_key=api_key, timeout=args.timeout,
                levels=args.concurrency, requests=args.requests, prompts=prompts,
                max_tokens=args.max_tokens, temperature=args.temperature, check=check,
                audio=audio, warmup=args.warmup,
            ))
        except LocalEngineError as exc:
            log.error("%s", exc)
            return 1

    if args.json:
        emit(json.dumps({"tool": "oragon bench", "results": results}, indent=2))
    else:
        for line in report(results):
            emit(line)
    every_failed = any(all(level["ok"] == 0 for level in result["levels"]) for result in results)
    if every_failed:
        log.error("every request failed; see the errors above")
        return 1
    return 0


__all__ = ["add_parser", "run", "word_error_rate", "percentile"]
