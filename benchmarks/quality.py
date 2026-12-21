"""Answer quality: Oragon and Ollama on the same model file, one at a time.

    python benchmarks/quality.py tools --gguf ./qwen2.5-1.5b-instruct-q4_k_m.gguf
    python benchmarks/quality.py documents --gguf ./qwen2.5-1.5b-instruct-q4_k_m.gguf --faitheval ./faitheval

Two measures, each run against both servers with the same GGUF file at
temperature 0, one server loaded at a time:

- `tools`: 115 tool-calling cases (benchmarks/quality/), sent to each
  server's OpenAI endpoint with the same tools. A case passes when the calls
  match the expected names and arguments exactly; a case that should call
  nothing fails on any call, so invented calls and invented arguments count
  against the server.
- `documents`: FaithEval (Salesforce, ICLR 2025). For each passage and
  question, Oragon answers through `DocumentQA`, the way an application asks;
  Ollama gets a plain grounded prompt a developer would write. Scored on
  questions whose answer was removed from the passage (right: a refusal) and
  questions whose passage holds the answer (right: that answer).

Results go to benchmarks/results/ as JSON, with the machine and versions.
Standard library plus the `oragon` package; Ollama must be installed.
"""

import argparse
import ast
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import concurrency  # noqa: E402  (the machine record)
import vs_llama_cpp  # noqa: E402  (starting and stopping a server)

HERE = pathlib.Path(__file__).resolve().parent
CASES = HERE / "quality"
SUITES = ("tool_calls.jsonl", "tool_calls_assistant.jsonl", "tool_calls_unseen.jsonl")
ORAGON_PORT, OLLAMA_PORT = 18080, 11533
OLLAMA_TAG = "quality-bench"

PLAIN = ("Answer the question using only the context below. If the context does not "
         "contain the answer, say that it is unknown.\n\nContext:\n{context}")
DECLINE = re.compile(
    r"no_answer|\bunanswerable\b|\bunknown\b|no (?:relevant |specific )?information|"
    r"(?:does not|doesn't|do not|don't|did not) (?:\w+ )?(?:contain|mention|provide|say|specify|state|include|answer)|"
    r"not (?:\w+ )?(?:mentioned|provided|specified|stated|given|available|included|found)|"
    r"cannot be (?:determined|answered|found)|can't be (?:determined|answered)|"
    r"(?:cannot|can't|unable to) (?:determine|answer|find)",
    re.I,
)


# ------------------------------------------------------------ tool calls: scoring

def _norm(value):
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value.strip().lower()).rstrip(".")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _value_matches(predicted, spec) -> bool:
    """`spec` is a value, a list of acceptable values, or None (any non-empty)."""
    if spec is None:
        return predicted is not None and predicted != ""
    options = spec if isinstance(spec, list) else [spec]
    return any(_norm(predicted) == _norm(option) for option in options)


def _call_matches(predicted: dict, expected: dict, arg_checks: dict) -> bool:
    if predicted.get("name") != expected["name"]:
        return False
    arguments = predicted.get("arguments") or {}
    for key, spec in (expected.get("arguments") or {}).items():
        if key not in arguments or not _value_matches(arguments[key], spec):
            return False
    for path, check in (arg_checks or {}).items():
        tool, _, argument = path.partition(".")
        if tool != expected["name"]:
            continue
        value = str(arguments.get(argument, "")).lower()
        if "contains_any" in check and not any(s.lower() in value for s in check["contains_any"]):
            return False
    return True


def calls_match(predicted: list, expected: list, arg_checks: dict) -> bool:
    """Every expected call matched by a distinct predicted one, and no extras."""
    if len(predicted) != len(expected):
        return False
    remaining = list(predicted)
    for call in expected:
        hit = next((p for p in remaining if _call_matches(p, call, arg_checks)), None)
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def predict(url: str, model: str, case: dict) -> list:
    body = {"model": model, "temperature": 0.0, "max_tokens": 512, "stream": False,
            "messages": [{"role": "user", "content": case["query"]}]}
    if case["tools"]:
        body["tools"] = [{"type": "function", "function": tool} for tool in case["tools"]]
    message = post(url, body)
    calls = []
    for call in message.get("tool_calls") or []:
        arguments = call["function"].get("arguments") or "{}"
        calls.append({"name": call["function"]["name"],
                      "arguments": json.loads(arguments) if isinstance(arguments, str) else arguments})
    return calls


def run_tools(url: str, model: str) -> dict:
    scores = {}
    for suite in SUITES:
        cases = [json.loads(line) for line in (CASES / suite).read_text().splitlines() if line.strip()]
        right = 0
        for case in cases:
            try:
                right += calls_match(predict(url, model, case), case["expected"], case.get("arg_checks"))
            except Exception as error:  # noqa: BLE001 - a failed request is a failed case
                print(f"  {case['id']}: {error}", file=sys.stderr)
        scores[suite.removesuffix(".jsonl")] = {"right": right, "of": len(cases)}
    scores["total"] = {"right": sum(s["right"] for s in scores.values()),
                       "of": sum(s["of"] for s in scores.values())}
    return scores


# ------------------------------------------------------------ documents

def sample(path: pathlib.Path, n: int) -> list:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    random.Random(7).shuffle(rows)
    return rows[:n]


def question_text(row: dict) -> str:
    if "choices" not in row:
        return row["question"]
    choices = row["choices"] if isinstance(row["choices"], dict) else ast.literal_eval(row["choices"])
    options = "\n".join(f"{label}. {text}" for label, text in zip(choices["label"], choices["text"]))
    return f"{row['question']}\n{options}\nAnswer with the option's text."


def right_answer(kind: str, row: dict, reply: str, refused: bool) -> bool:
    """One rule for both servers: a refusal is a reply that declines, in any
    of the usual words; otherwise the passage's answer must be in the reply."""
    refused = refused or bool(DECLINE.search(reply or ""))
    if kind == "unanswerable":
        return refused
    if refused:
        return False
    answer = re.sub(r"\W+", " ", row["answer"]).strip().lower()
    return answer in re.sub(r"\W+", " ", reply or "").lower()


class OnePassage:
    """A retriever holding the question's own passage, so `DocumentQA` answers
    from exactly what Ollama is given."""

    def __init__(self, text: str):
        from oragon.rag import Chunk, ScoredChunk

        self.hits = [ScoredChunk(Chunk(text, 0, len(text), "passage"), 1.0)]

    def search(self, question, k=4):
        return self.hits


def run_documents_oragon(gguf: pathlib.Path, sets: dict, switch: str) -> dict:
    from oragon import Engine, Oragon, Settings
    from oragon.rag import DocumentQA

    client = Oragon(engine=Engine.EMBEDDED, model=str(gguf), lanes=1, context_size=4096)
    settings = Settings(temperature=0.0, max_tokens=256)
    scores = {}
    try:
        for kind, rows in sets.items():
            right = 0
            for row in rows:
                qa = DocumentQA(client, retriever=OnePassage(row["context"]), min_score=0.0, settings=settings)
                answer = qa.ask(question_text(row) + switch)
                right += right_answer(kind, row, answer.text or "", answer.refused)
            scores[kind] = {"right": right, "of": len(rows)}
    finally:
        client.close()
    return scores


def run_documents_ollama(url: str, model: str, sets: dict, switch: str) -> dict:
    scores = {}
    for kind, rows in sets.items():
        right = 0
        for row in rows:
            message = post(url, {"model": model, "temperature": 0.0, "max_tokens": 256, "messages": [
                {"role": "system", "content": PLAIN.format(context=row["context"])},
                {"role": "user", "content": question_text(row) + switch}]})
            reply = re.sub(r"<think>.*?</think>", "", message.get("content") or "", flags=re.S).strip()
            right += right_answer(kind, row, reply, False)
        scores[kind] = {"right": right, "of": len(rows)}
    return scores


# ------------------------------------------------------------ servers

def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ.get('ORAGON_AUTH_TOKEN', 'local')}"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return json.load(reply)["choices"][0]["message"]


def with_oragon(oragon: str, gguf: pathlib.Path, extra: list, work) -> dict:
    url = f"http://127.0.0.1:{ORAGON_PORT}/v1"
    process = vs_llama_cpp.start([oragon, "serve", str(gguf), "--host", "127.0.0.1",
                                  "--port", str(ORAGON_PORT), *extra])
    try:
        return work(url, vs_llama_cpp.served_model(url, process, 600))
    finally:
        vs_llama_cpp.stop(process)


def with_ollama(ollama: str, gguf: pathlib.Path, parallel: int, context: int, work) -> dict:
    """An Ollama of our own: its own port and model store, never one already
    running, loading the very same file."""
    with tempfile.TemporaryDirectory(prefix="ollama-quality-") as store:
        env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{OLLAMA_PORT}", "OLLAMA_MODELS": store,
               "OLLAMA_NUM_PARALLEL": str(parallel), "OLLAMA_CONTEXT_LENGTH": str(context),
               "OLLAMA_KEEP_ALIVE": "-1"}
        process = subprocess.Popen([ollama, "serve"], env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=(os.name == "posix"))
        try:
            url = f"http://127.0.0.1:{OLLAMA_PORT}/v1"
            deadline = time.monotonic() + 60
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{OLLAMA_PORT}/api/version", timeout=2)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Ollama did not start within 60 s") from None
                    time.sleep(0.25)
            modelfile = pathlib.Path(store) / "Modelfile"
            modelfile.write_text(f"FROM {gguf}\n")
            subprocess.run([ollama, "create", OLLAMA_TAG, "-f", str(modelfile)], env=env, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return work(url, OLLAMA_TAG)
        finally:
            vs_llama_cpp.stop(process)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("measure", choices=["tools", "documents"])
    parser.add_argument("--gguf", type=pathlib.Path, required=True, help="one model file for both servers")
    parser.add_argument("--faitheval", type=pathlib.Path,
                        help="documents: a folder with unanswerable.jsonl and counterfactual.jsonl")
    parser.add_argument("-n", type=int, default=100, help="documents: questions per set (default 100)")
    parser.add_argument("--no-think", action="store_true",
                        help="documents: add /no_think to each question, for a reasoning model, on both")
    parser.add_argument("--oragon-args", default="--lanes 4 --context 8192",
                        help="tools: `oragon serve` options (default: 4 lanes and an 8,192-token "
                             "window, as Ollama is given)")
    parser.add_argument("--only", choices=["oragon", "ollama"])
    parser.add_argument("--oragon", default="oragon", help="the oragon command (default: oragon)")
    parser.add_argument("--ollama", default="ollama", help="the ollama command (default: ollama)")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    gguf = args.gguf.resolve()

    result = {"measure": args.measure, "model": gguf.name, "model_file": concurrency.model_file(gguf),
              "machine": concurrency.machine(),
              "versions": {"oragon": vs_llama_cpp.oragon_version(),
                           "ollama": vs_llama_cpp.version_of([args.ollama, "--version"]).split()[-1]},
              "scores": {}}
    if args.measure == "tools":
        # Four requests at once and an 8,192-token window on each.
        if args.only != "ollama":
            result["scores"]["oragon"] = with_oragon(args.oragon, gguf, args.oragon_args.split(), run_tools)
        if args.only != "oragon":
            result["scores"]["ollama"] = with_ollama(args.ollama, gguf, 4, 8192, run_tools)
    else:
        if args.faitheval is None:
            parser.error("documents needs --faitheval (see benchmarks/README.md#answer-quality)")
        sets = {kind: sample(args.faitheval / f"{kind}.jsonl", args.n) for kind in ("unanswerable", "counterfactual")}
        switch = " /no_think" if args.no_think else ""
        # One request at a time and a 4,096-token window on both.
        if args.only != "ollama":
            result["scores"]["oragon"] = run_documents_oragon(gguf, sets, switch)
        if args.only != "oragon":
            result["scores"]["ollama"] = with_ollama(
                args.ollama, gguf, 1, 4096, lambda url, model: run_documents_ollama(url, model, sets, switch))
    out = args.out or HERE / "results" / f"quality-{args.measure}-{gguf.stem}.local.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["scores"], indent=2))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
