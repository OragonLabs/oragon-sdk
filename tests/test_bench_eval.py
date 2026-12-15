"""`oragon bench` and `oragon eval` against a stand-in OpenAI server.

No model runs: `fake_openai_server.FakeServer` answers from a script, so what
is checked is the tools' half: what they send, what they measure and count,
how they report, and the exit codes CI relies on.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import _bench, _eval  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


@pytest.fixture
def second():
    fake = FakeServer(flavor="ollama")
    yield fake
    fake.close()


def _parse(command, argv):
    parser = argparse.ArgumentParser(prog="oragon")
    sub = parser.add_subparsers(dest="command", required=True)
    (_bench if command == "bench" else _eval).add_parser(sub)
    return parser.parse_args([command, *argv])


def _bench_run(argv, capsys):
    args = _parse("bench", argv)
    code = args.handler(args)
    return code, capsys.readouterr().out


def _streams(fake, count, words=("The ", "sky ", "is ", "blue."), usage=True):
    for _ in range(count):
        fake.stream([{"content": w} for w in words] + [{"finish_reason": "stop"}],
                    usage={"prompt_tokens": 9, "completion_tokens": len(words)} if usage else None)


# -- word error rate and percentiles ----------------------------------------


def test_word_error_rate_ignores_case_and_punctuation():
    assert _bench.word_error_rate("Hello, world!", "hello world") == 0.0
    assert _bench.word_error_rate("the cat sat", "the cat sat down") == pytest.approx(1 / 3)
    assert _bench.word_error_rate("the cat sat", "a cat") == pytest.approx(2 / 3)
    assert _bench.word_error_rate("", "") == 0.0
    assert _bench.word_error_rate("", "noise") == 1.0
    assert _bench.word_error_rate("wetin dey happen", "wetin dey happen") == 0.0


def test_percentile_interpolates():
    assert _bench.percentile([], 0.5) is None
    assert _bench.percentile([3.0], 0.95) == 3.0
    assert _bench.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5


# -- bench --------------------------------------------------------------------


def test_bench_ladder_measures_every_level(server, capsys):
    _streams(server, 1 + 2 + 2)
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1,2", "--requests", "2", "--json"], capsys)
    assert code == 0
    doc = json.loads(out)
    result = doc["results"][0]
    assert result["model"] == "tiny-model" and result["mode"] == "chat"
    levels = result["levels"]
    assert [lv["concurrency"] for lv in levels] == [1, 2]
    for level in levels:
        assert level["ok"] == 2 and level["errors"] == {}
        assert level["ttft_ms_p50"] is not None and level["ttft_ms_p95"] >= level["ttft_ms_p50"]
        assert level["tokens"] == 8
        assert level["tokens_per_s_total"] > 0 and level["requests_per_s"] > 0
        assert level["pass_rate"] is None  # no --check
    sent = [r for r in server.requests if r["path"].endswith("/chat/completions")]
    assert len(sent) == 5 and all(r["body"]["stream"] for r in sent)
    assert sent[0]["body"]["max_tokens"] == 128


def test_bench_counts_pieces_when_the_server_sends_no_usage(server, capsys):
    _streams(server, 2, usage=False)
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "1", "--json"], capsys)
    assert code == 0
    assert json.loads(out)["results"][0]["levels"][0]["tokens"] == 4


def test_bench_pass_rate_contains(server, capsys):
    _streams(server, 1)  # warm-up
    _streams(server, 2, words=("blue",))
    _streams(server, 2, words=("green",))
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "4",
                            "--check", "contains:BLUE", "--json"], capsys)
    assert code == 0
    assert json.loads(out)["results"][0]["levels"][0]["pass_rate"] == 0.5


def test_bench_pass_rate_json_asks_for_json(server, capsys):
    _streams(server, 1, words=('{"a": 1}',))
    _streams(server, 1, words=('{"a": ', "1}"))
    _streams(server, 1, words=("not json",))
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "2",
                            "--check", "json", "--json"], capsys)
    assert code == 0
    assert json.loads(out)["results"][0]["levels"][0]["pass_rate"] == 0.5
    assert server.requests[-1]["body"]["response_format"]["type"] in ("json_object", "json_schema")


def test_bench_pass_rate_choice(server, capsys):
    for text in ("yes", "no", "maybe", "MAYBE"):
        server.reply(text)
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "2",
                            "--check", "choice:yes,no", "--json"], capsys)
    assert code == 0
    level = json.loads(out)["results"][0]["levels"][0]
    # "no" passes; "maybe" names no label, the label round gets "MAYBE": fail.
    assert level["pass_rate"] == 0.5
    assert level["ttft_ms_p50"] is None and level["latency_ms_p50"] is not None


def test_bench_counts_errors_by_code_and_does_not_retry(server, capsys):
    _streams(server, 2)
    server.fail(503, {"error": "busy"}, {"Retry-After": "0"})
    server.fail(429, {"error": "slow down"})
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "3",
                            "--check", "contains:blue", "--json"], capsys)
    assert code == 0
    level = json.loads(out)["results"][0]["levels"][0]
    assert level["ok"] == 1
    assert level["errors"] == {"overloaded": 1, "rate_limited": 1}
    assert level["pass_rate"] == pytest.approx(1 / 3, abs=1e-3)


def test_bench_every_request_failing_is_exit_1(server, capsys):
    for _ in range(3):
        server.fail(500, {"error": "boom"})
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "2"], capsys)
    assert code == 1
    assert "server_error x2" in out


def test_bench_table_and_compare(server, second, capsys):
    _streams(server, 1 + 2)
    _streams(second, 1 + 2)
    code, out = _bench_run(["--base-url", server.root, "--compare", second.root, "--concurrency", "2",
                            "--requests", "2"], capsys)
    assert code == 0
    assert out.startswith("A: ")
    assert "B: Ollama" in out
    assert "TTFT p50 A / B" in out
    row = next(line for line in out.splitlines() if line.startswith("2 "))
    assert row.count("/") >= 5
    assert "\u2014" not in out  # no em dash in output


def test_bench_single_table_has_every_column(server, capsys):
    _streams(server, 2)
    code, out = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "1",
                            "--check", "contains:sky"], capsys)
    assert code == 0
    for column in ("TTFT p50", "TTFT p95", "ITL", "tok/s req", "tok/s all", "req/s", "pass"):
        assert column in out
    assert "100%" in out and "check: contains 'sky'" in out


def test_bench_prompts_file_rotates(server, tmp_path, capsys):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("first\n\nsecond\n")
    _streams(server, 3)
    code, _ = _bench_run(["--base-url", server.root, "--concurrency", "1", "--requests", "2",
                          "--prompts", str(prompts), "--warmup", "0", "--json"], capsys)
    assert code == 0
    asked = [r["body"]["messages"][-1]["content"] for r in server.requests if r["path"].endswith("/chat/completions")]
    assert asked == ["first", "second"]


def test_bench_speech_reports_wer_and_rtf(server, tmp_path, capsys):
    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(16000)
        fh.writeframes(b"\x00\x00" * 8000)
    code, out = _bench_run(["--base-url", server.root, "--model", "whisper-1", "--audio", str(audio),
                            "--reference", "Hello, World", "--concurrency", "1,2", "--requests", "2", "--json"], capsys)
    assert code == 0
    result = json.loads(out)["results"][0]
    assert result["mode"] == "speech"
    for level in result["levels"]:
        assert level["ok"] == 2
        assert level["wer"] == 0.0
        assert level["rtf_p50"] is not None and level["rtf_p50"] > 0
    assert len(server.files) == 1 + 2 + 2


@pytest.mark.parametrize("argv", [
    ["--check", "bogus"],
    ["--check", "contains:"],
    ["--audio", "x.wav"],
    ["--requests", "0"],
    ["--prompts", "/nonexistent/prompts.txt"],
])
def test_bench_bad_arguments_are_exit_2(server, capsys, argv):
    code, out = _bench_run(["--base-url", server.root, *argv], capsys)
    assert code == 2 and out == ""


def test_bench_bad_concurrency_is_refused_by_the_parser():
    with pytest.raises(SystemExit):
        _parse("bench", ["--concurrency", "0,2"])


def test_bench_unreachable_server_is_exit_1(capsys):
    code, out = _bench_run(["--base-url", "http://127.0.0.1:9", "--concurrency", "1"], capsys)
    assert code == 1 and out == ""


# -- eval: case files ---------------------------------------------------------


def _cases(tmp_path, lines, name="cases.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines) + "\n")
    return str(path)


def test_case_file_errors_name_the_file_and_line(tmp_path):
    path = _cases(tmp_path, [{"prompt": "hi", "check": {"kind": "contains", "value": "x"}}, "{not json"])
    with pytest.raises(_eval.CaseFileError, match=r"cases\.jsonl:2: not valid JSON"):
        _eval.load_cases(path)


@pytest.mark.parametrize("case,message", [
    ("\"just text\"", "must be a JSON object"),
    ({"check": {"kind": "contains", "value": "x"}}, "either 'prompt' or 'messages'"),
    ({"prompt": "hi", "messages": [], "check": {}}, "either 'prompt' or 'messages'"),
    ({"prompt": "hi"}, "has no 'check'"),
    ({"prompt": "hi", "check": {"kind": "nope"}}, "is not one of"),
    ({"prompt": "hi", "check": None}, "'check' must be an object"),
    ({"prompt": "hi", "check": {"kind": "regex", "pattern": "("}}, "does not compile"),
    ({"prompt": "hi", "check": {"kind": "choice", "choices": ["a"], "expected": "a"}}, "at least two"),
    ({"prompt": "hi", "check": {"kind": "choice", "choices": ["a", "b"], "expected": "c"}}, "one of the choices"),
    ({"prompt": "hi", "check": {"kind": "json_schema", "schema": "x"}}, "'schema' object"),
    ({"prompt": "hi", "check": {"kind": "cites", "markers": []}}, "'markers'"),
    ({"messages": [{"role": "robot", "content": "x"}], "check": {"kind": "refuses"}}, "message 1"),
    ({"prompt": "hi", "max_tokens": -1, "check": {"kind": "refuses"}}, "max_tokens"),
    ({"id": True, "prompt": "hi", "check": {"kind": "refuses"}}, "'id'"),
])
def test_bad_cases_are_named(tmp_path, case, message):
    path = _cases(tmp_path, [case])
    with pytest.raises(_eval.CaseFileError, match=r"cases\.jsonl:1") as caught:
        _eval.load_cases(path)
    assert message in str(caught.value)


def test_duplicate_ids_and_empty_files(tmp_path):
    dup = _cases(tmp_path, [{"id": "a", "prompt": "x", "check": {"kind": "refuses"}}] * 2)
    with pytest.raises(_eval.CaseFileError, match="already used at"):
        _eval.load_cases(dup)
    empty = _cases(tmp_path, ["# only a comment", ""], name="empty.jsonl")
    with pytest.raises(_eval.CaseFileError, match="holds no cases"):
        _eval.load_cases(empty)
    with pytest.raises(_eval.CaseFileError, match="could not read"):
        _eval.load_cases(str(tmp_path / "missing.jsonl"))


def test_json_list_case_files(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [{"prompt": "x", "check": {"kind": "refuses"}}]}))
    cases = _eval.load_cases(str(path))
    assert [c.id for c in cases] == ["case-1"] and cases[0].check["markers"] == ["NO_ANSWER"]
    path.write_text("[1,\n 2")
    with pytest.raises(_eval.CaseFileError, match=r"cases\.json:2"):
        _eval.load_cases(str(path))
    path.write_text('{"cases": 3}')
    with pytest.raises(_eval.CaseFileError, match="must be a list"):
        _eval.load_cases(str(path))


# -- eval: running -------------------------------------------------------------


def _eval_run(argv, capsys):
    args = _parse("eval", argv)
    code = args.handler(args)
    return code, capsys.readouterr().out


def test_every_check_kind(server, tmp_path, capsys):
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    path = _cases(tmp_path, [
        {"id": "eq", "prompt": "capital?", "check": {"kind": "equals", "value": "Paris", "ignore_case": True}},
        {"id": "has", "prompt": "say", "check": {"kind": "contains", "value": ["sky", "blue"]}},
        {"id": "re", "prompt": "num", "check": {"kind": "regex", "pattern": r"\b4\d\b"}},
        {"id": "js", "prompt": "json", "check": {"kind": "json_schema", "schema": schema, "expect": {"city": "Lagos"}}},
        {"id": "pick", "prompt": "label", "check": {"kind": "choice", "choices": ["approve", "reject"], "expected": "reject"}},
        {"id": "cite", "prompt": "rag", "context": "[1] doc one [2] doc two",
         "check": {"kind": "cites", "markers": ["[1]", "[2]"]}},
        {"id": "no", "messages": [{"role": "user", "content": "unknown"}], "check": {"kind": "refuses"}},
    ])
    for text in ("  paris ", "The SKY is Blue", "It is 42.", '{"city": "Lagos"}', "reject: it is late",
                 "See [1] and [2].", "NO_ANSWER"):
        server.reply(text)
    code, out = _eval_run([path, "--base-url", server.root, "--concurrency", "1"], capsys)
    assert code == 0, out
    assert "passed 7 of 7" in out
    rag = [r for r in server.requests if "doc one" in json.dumps(r["body"])]
    assert rag, "the case's context was not sent"
    assert server.requests[0]["body"]["temperature"] == 0.0


def test_failures_set_exit_1_and_write_junit_and_json(server, tmp_path, capsys):
    path = _cases(tmp_path, [
        {"id": "good", "prompt": "a", "check": {"kind": "contains", "value": "yes"}},
        {"id": "bad", "prompt": "b", "check": {"kind": "equals", "value": "42"}},
        {"id": "broken", "prompt": "c", "check": {"kind": "contains", "value": "x"}},
    ])
    server.reply("yes")
    server.reply("41")
    server.fail(400, {"error": "bad request"})
    junit, result = tmp_path / "out.xml", tmp_path / "out.json"
    code, out = _eval_run([path, "--base-url", server.root, "--concurrency", "1",
                           "--junit", str(junit), "--json", str(result)], capsys)
    assert code == 1
    assert "passed 1 of 3 (1 failed, 1 error)" in out
    suite = ET.parse(str(junit)).getroot().find("testsuite")
    assert suite.get("tests") == "3" and suite.get("failures") == "1" and suite.get("errors") == "1"
    names = {tc.get("name"): tc for tc in suite.iter("testcase")}
    assert names["bad"].find("failure") is not None and "expected '42'" in names["bad"].find("failure").get("message")
    assert names["broken"].find("error").get("message").startswith("malformed_request")
    doc = json.loads(result.read_text())
    assert doc["summary"]["passed"] == 1 and [c["status"] for c in doc["cases"]] == ["pass", "fail", "error"]


def test_invalid_json_schema_answer_fails_the_case(server, tmp_path, capsys):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    path = _cases(tmp_path, [{"id": "js", "prompt": "x", "check": {"kind": "json_schema", "schema": schema}}])
    server.reply("no json here")
    server.reply("still none")
    code, out = _eval_run([path, "--base-url", server.root], capsys)
    assert code == 1
    assert "fail" in out and "no JSON in the reply" in out


def test_judge_is_reported_and_never_gates(server, tmp_path, capsys):
    path = _cases(tmp_path, [
        {"id": "kind", "prompt": "be kind", "check": {"kind": "contains", "value": "thanks"},
         "judge": {"rubric": "polite"}},
        {"id": "style", "prompt": "write", "judge": "short and clear"},
    ])
    server.reply("thanks!")   # case 1 answer
    server.reply("FAIL")      # judge on case 1
    server.reply("some text")  # case 2 answer
    server.reply("FAIL")      # judge on case 2
    result = tmp_path / "r.json"
    code, out = _eval_run([path, "--base-url", server.root, "--concurrency", "1", "--json", str(result)], capsys)
    assert code == 0, out
    assert "passed 1 of 1" in out and "judge (not gating): 2 fail" in out
    doc = json.loads(result.read_text())
    assert doc["cases"][1]["status"] == "judged"
    assert all(c["judge"]["verdict"] == "fail" for c in doc["cases"])


def test_no_judge_skips_the_judge(server, tmp_path, capsys):
    path = _cases(tmp_path, [{"id": "style", "prompt": "write", "judge": "short"}])
    server.reply("text")
    code, out = _eval_run([path, "--base-url", server.root, "--no-judge"], capsys)
    assert code == 0
    assert len([r for r in server.requests if r["path"].endswith("/chat/completions")]) == 1


def test_baseline_lists_regressions_and_fixes(server, tmp_path, capsys):
    path = _cases(tmp_path, [
        {"id": "a", "prompt": "a", "check": {"kind": "contains", "value": "ok"}},
        {"id": "b", "prompt": "b", "check": {"kind": "contains", "value": "ok"}},
        {"id": "c", "prompt": "c", "check": {"kind": "contains", "value": "ok"}},
    ])
    baseline = tmp_path / "before.json"
    baseline.write_text(json.dumps({"cases": [
        {"id": "a", "status": "pass"}, {"id": "b", "status": "fail"}, {"id": "gone", "status": "pass"},
    ]}))
    for text in ("nope", "ok", "ok"):
        server.reply(text)
    result = tmp_path / "after.json"
    code, out = _eval_run([path, "--base-url", server.root, "--concurrency", "1", "--baseline", str(baseline),
                           "--json", str(result)], capsys)
    assert code == 1
    assert "1 regression(s), 1 fix(es)" in out
    assert "regression: a" in out and "fixed: b" in out and "new: c" in out and "no longer in the file: gone" in out
    doc = json.loads(result.read_text())
    assert doc["baseline"]["regressions"] == ["a"] and doc["baseline"]["fixes"] == ["b"]


def test_bad_baseline_is_exit_2(server, tmp_path, capsys):
    path = _cases(tmp_path, [{"prompt": "a", "check": {"kind": "refuses"}}])
    baseline = tmp_path / "before.json"
    baseline.write_text("[]")
    code, out = _eval_run([path, "--base-url", server.root, "--baseline", str(baseline)], capsys)
    assert code == 2 and out == ""


def test_json_to_stdout_is_alone(server, tmp_path, capsys):
    path = _cases(tmp_path, [{"id": "x", "prompt": "a", "check": {"kind": "refuses", "markers": ["I don't know"]}}])
    server.reply("i don't know")
    code, out = _eval_run([path, "--base-url", server.root, "--json", "-"], capsys)
    assert code == 0
    doc = json.loads(out)
    assert doc["tool"] == "oragon eval" and doc["summary"]["passed"] == 1


def test_concurrent_cases_keep_their_order(server, tmp_path, capsys):
    path = _cases(tmp_path, [{"id": f"c{i}", "prompt": f"q{i}", "check": {"kind": "contains", "value": "ok"}}
                             for i in range(8)])
    for _ in range(8):
        server.reply("ok")
    result = tmp_path / "r.json"
    code, _ = _eval_run([path, "--base-url", server.root, "--concurrency", "4", "--json", str(result)], capsys)
    assert code == 0
    assert [c["id"] for c in json.loads(result.read_text())["cases"]] == [f"c{i}" for i in range(8)]


def test_eval_bad_case_file_is_exit_2_and_unreachable_is_1(server, tmp_path, capsys):
    bad = _cases(tmp_path, ["{oops"])
    code, out = _eval_run([bad, "--base-url", server.root], capsys)
    assert code == 2 and out == ""
    good = _cases(tmp_path, [{"prompt": "a", "check": {"kind": "refuses"}}], name="good.jsonl")
    code, out = _eval_run([good, "--base-url", "http://127.0.0.1:9"], capsys)
    assert code == 1 and out == ""
