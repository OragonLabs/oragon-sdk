"""Speech to text and text to speech: Oragon and Ollama on the same machine, one at a time.

    pip install oragon                   # and install Ollama 0.40.11 or later (Apple Silicon for its speech)
    python benchmarks/voice.py           # 73 LibriSpeech clips, 12 sentences to speak
    python benchmarks/voice.py --cpu     # the same, Ollama's models kept off the GPU

Speech to text: the same recorded clips (LibriSpeech, read English, with the
words that were said) go to Oragon's `client.audio.transcribe` and to
Ollama's `/v1/audio/transcriptions` with `gemma4:e2b`, the model its
documentation names for audio. Scored by word error rate against what was
said, and by how many seconds of audio each transcribes per second. Numbers under 100
count as the words said for them ("3rd" is "third") on both sides.

Text to speech: the same sentences go to Oragon's `client.audio.speak_stream`
and to Ollama's `/v1/audio/speech` with `phonon`, its speech model, both
streamed: time to the first audio, and seconds of audio made per second.
Each spoken sentence is then transcribed by both transcribers above and
scored against the sentence, so neither side is judged only by itself.

Both run on the same compute where they can. `--cpu` keeps Ollama's models
off the GPU (a copy of each with `num_gpu 0`); Oragon's speech models run on
the CPU either way. Where each one ran is recorded (`ollama ps`): on a Mac,
Ollama's speech models run on the Apple GPU whatever `num_gpu` says, so say
so if you quote a Mac result.

One runtime is loaded at a time: Oragon first, then Ollama (its own port,
the models from Ollama's store), then Oragon again to transcribe what Ollama
said. Results go to benchmarks/results/ as JSON. Standard library plus the
`oragon` package.
"""

import argparse
import io
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import concurrency  # noqa: E402  (the machine record)
import vs_llama_cpp  # noqa: E402  (versions, stopping a server)

HERE = pathlib.Path(__file__).resolve().parent
CLIPS = HERE / "results" / "voice-clips.local"
OLLAMA_PORT = 11536
OLLAMA_STT, OLLAMA_TTS = "gemma4:e2b", "phonon"
ROWS = ("https://datasets-server.huggingface.co/rows?dataset=hf-internal-testing%2Flibrispeech_asr_dummy"
        "&config=clean&split=validation&offset={offset}&length={length}")
SENTENCES = [
    "Your order ships on the third of March and arrives two days later.",
    "Please hold while I check the account details for you.",
    "The clinic opens at eight in the morning on weekdays.",
    "I have moved your appointment to Thursday afternoon.",
    "Can you confirm the last four digits of your card?",
    "The quarterly report is attached to this message.",
    "Turn left at the second traffic light and the office is on your right.",
    "We could not find a booking under that name.",
    "Your refund was approved and will reach your account this week.",
    "The meeting has been moved to the larger room on the fifth floor.",
    "Thank you for waiting, a member of the team will join shortly.",
    "Remember to bring a photo identity card to the appointment.",
]


# ------------------------------------------------------------------ scoring

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}


def spoken(token: str) -> list:
    """A number under 100 as the words said for it ("3" three, "3rd" third),
    so a transcriber writing digits and a sentence written in words score
    alike; anything else as it is."""
    match = re.fullmatch(r"(\d{1,2})(st|nd|rd|th)?", token)
    if not match:
        return [token]
    n = int(match.group(1))
    said = [ONES[n]] if n < 20 else [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if match.group(2):
        last = said[-1]
        said[-1] = ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return said


def words(text: str) -> list:
    raw = re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower().replace("-", " ")).split()
    return [w for token in raw for w in spoken(token)]


def errors(reference: str, said: str) -> tuple:
    """(word edits, reference words): substitutions, insertions and deletions."""
    ref, hyp = words(reference), words(said)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1], len(ref)


def wer(pairs: list) -> float:
    edits = sum(e for e, _ in pairs)
    total = sum(n for _, n in pairs)
    return round(100 * edits / total, 1) if total else None


def seconds_of(path: pathlib.Path) -> float:
    with wave.open(str(path)) as audio:
        return audio.getnframes() / audio.getframerate()


# ------------------------------------------------------------------ clips

def fetch_clips(count: int) -> list:
    """LibriSpeech clips as 16 kHz WAV files beside their transcripts, fetched once."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    index = CLIPS / "index.json"
    if index.exists():
        clips = json.loads(index.read_text())
        if len(clips) >= count:
            return clips[:count]
    clips, offset = [], 0
    while len(clips) < count:
        with urllib.request.urlopen(ROWS.format(offset=offset, length=min(100, count - len(clips))), timeout=60) as r:
            rows = json.load(r)["rows"]
        if not rows:
            break
        for row in rows:
            data = row["row"]
            source = data["audio"][0]["src"] if isinstance(data["audio"], list) else data["audio"]["src"]
            name = f"clip-{len(clips):03d}.wav"
            raw = CLIPS / (name + ".src")
            with urllib.request.urlopen(source, timeout=60) as r, open(raw, "wb") as out:
                out.write(r.read())
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", "16000",
                            str(CLIPS / name)], check=True)
            raw.unlink()
            clips.append({"file": name, "text": data["text"]})
        offset += len(rows)
    index.write_text(json.dumps(clips, indent=1))
    return clips


# ------------------------------------------------------------------ Oragon

def oragon_client():
    from oragon import Engine, Oragon

    return Oragon(engine=Engine.EMBEDDED)


def oragon_transcribe(client, path: pathlib.Path) -> str:
    return client.audio.transcribe(str(path)).text


class FirstWord:
    """When the first word of streamed audio is heard: played from the first
    piece on, a loud sample plays when playback reaches it, or when its piece
    arrives if that is later. Silence before it is not a word."""

    LOUD = 0.02 * 32768

    def __init__(self, rate: int, started: float):
        self.rate, self.started, self.first, self.samples, self.heard = rate, started, None, 0, None
        self.carry = b""  # a read can end inside a sample

    def piece(self, at: float, pcm: bytes) -> None:
        if not pcm:
            return
        if self.first is None:
            self.first = at
        data = self.carry + pcm
        whole = len(data) // 2 * 2
        self.carry = data[whole:]
        if self.heard is None:
            values = memoryview(data[:whole]).cast("h")
            loud = next((i for i in range(len(values)) if abs(values[i]) > self.LOUD), None)
            if loud is not None:
                self.heard = max(at, self.first + (self.samples + loud) / self.rate)
        self.samples += whole // 2

    def result(self, took: float) -> dict:
        return {"first_audio_ms": round(1000 * ((self.first or self.started + took) - self.started)),
                "first_word_ms": None if self.heard is None else round(1000 * (self.heard - self.started))}


def oragon_speak(client, text: str, out: pathlib.Path) -> dict:
    started, pcm, rate = time.perf_counter(), bytearray(), 24000
    word = FirstWord(rate, started)
    for piece in client.audio.speak_stream(text):
        if isinstance(piece, bytes):
            word.piece(time.perf_counter(), piece)
            pcm += piece
        else:
            rate = getattr(piece, "sample_rate", rate) or rate
    took = time.perf_counter() - started
    write_wav(out, bytes(pcm), rate)
    return {**word.result(took), "seconds": round(took, 3), "audio_seconds": round(len(pcm) / 2 / rate, 3)}


# ------------------------------------------------------------------ Ollama

def multipart(fields: dict, file_field: str, path: pathlib.Path) -> tuple:
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for key, value in fields.items():
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode())
    body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{path.name}\"\r\n"
               "Content-Type: audio/wav\r\n\r\n".encode())
    body.write(path.read_bytes())
    body.write(f"\r\n--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def ollama_transcribe(base: str, path: pathlib.Path, model: str = OLLAMA_STT) -> str:
    data, kind = multipart({"model": model, "response_format": "json", "language": "en"}, "file", path)
    request = urllib.request.Request(base + "/v1/audio/transcriptions", data=data, headers={"Content-Type": kind})
    with urllib.request.urlopen(request, timeout=600) as r:
        return json.load(r).get("text", "")


def ollama_speak(base: str, text: str, out: pathlib.Path, model: str = OLLAMA_TTS) -> dict:
    request = urllib.request.Request(
        base + "/v1/audio/speech", headers={"Content-Type": "application/json"},
        data=json.dumps({"model": model, "input": text, "response_format": "pcm"}).encode())
    started, pcm = time.perf_counter(), bytearray()
    word = FirstWord(24000, started)   # raw 16-bit mono at 24 kHz, as Ollama documents
    with urllib.request.urlopen(request, timeout=600) as r:
        while True:
            chunk = r.read(4096)
            if not chunk:
                break
            word.piece(time.perf_counter(), chunk)
            pcm += chunk
    took = time.perf_counter() - started
    write_wav(out, bytes(pcm), 24000)
    return {**word.result(took), "seconds": round(took, 3), "audio_seconds": round(len(pcm) / 2 / 24000, 3)}


def start_ollama(ollama: str, cpu: bool = False) -> tuple:
    """Ollama on its own port, and the speech models it could pull: their
    names as served, each a CPU-only copy (`num_gpu 0`) with `cpu`."""
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{OLLAMA_PORT}", "OLLAMA_KEEP_ALIVE": "-1"}
    process = subprocess.Popen([ollama, "serve"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=(os.name == "posix"))
    base = f"http://127.0.0.1:{OLLAMA_PORT}"
    deadline = time.monotonic() + 60
    while True:
        try:
            urllib.request.urlopen(base + "/api/version", timeout=2)
            break
        except OSError:
            if time.monotonic() > deadline:
                vs_llama_cpp.stop(process)
                raise RuntimeError("Ollama did not start within 60 s") from None
            time.sleep(0.25)
    pulled = {}
    for model in (OLLAMA_STT, OLLAMA_TTS):
        # Ollama's speech models run on Apple Silicon only: elsewhere the pull
        # (or the first request) fails, and that is recorded, not hidden.
        if subprocess.run([ollama, "pull", model], env=env, stdout=subprocess.DEVNULL).returncode != 0:
            continue
        if not cpu:
            pulled[model] = model
            continue
        name = model.replace(":", "-") + "-cpu"
        with tempfile.TemporaryDirectory() as folder:
            modelfile = pathlib.Path(folder) / "Modelfile"
            modelfile.write_text(f"FROM {model}\nPARAMETER num_gpu 0\n")
            if subprocess.run([ollama, "create", name, "-f", str(modelfile)], env=env,
                              stdout=subprocess.DEVNULL).returncode == 0:
                pulled[model] = name
    return process, base, pulled


def ollama_processors(ollama: str) -> str:
    """Where Ollama's loaded models run, as `ollama ps` says (`100% CPU`)."""
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{OLLAMA_PORT}"}
    shown = subprocess.run([ollama, "ps"], env=env, capture_output=True, text=True).stdout
    return "; ".join(" ".join(line.split()) for line in shown.splitlines()[1:] if line.strip())


def write_wav(path: pathlib.Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(pcm)


# ------------------------------------------------------------------ runs

def transcription(clips: list, transcribe) -> dict:
    """Word error rate and speed over the clips, after one untimed warm-up."""
    transcribe(CLIPS / clips[0]["file"])
    pairs, audio, wall, rows = [], 0.0, 0.0, []
    for clip in clips:
        path = CLIPS / clip["file"]
        started = time.perf_counter()
        said = transcribe(path)
        took = time.perf_counter() - started
        length = seconds_of(path)
        audio, wall = audio + length, wall + took
        pairs.append(errors(clip["text"], said))
        rows.append({"file": clip["file"], "seconds": round(took, 3), "audio_seconds": round(length, 2), "said": said})
    return {"clips": len(clips), "word_error_rate_percent": wer(pairs), "audio_seconds": round(audio, 1),
            "seconds": round(wall, 1), "audio_seconds_per_second": round(audio / wall, 1), "rows": rows}


def speaking(speak, folder: pathlib.Path) -> dict:
    """Time to first audio and speed over the sentences, after one untimed warm-up."""
    folder.mkdir(parents=True, exist_ok=True)
    speak(SENTENCES[0], folder / "warm-up.wav")
    rows = [dict(speak(text, folder / f"sentence-{i:02d}.wav"), text=text) for i, text in enumerate(SENTENCES)]
    return {"sentences": len(rows),
            "first_audio_ms_p50": statistics.median(r["first_audio_ms"] for r in rows),
            "first_audio_ms_max": max(r["first_audio_ms"] for r in rows),
            "first_word_ms_p50": statistics.median(r["first_word_ms"] for r in rows if r["first_word_ms"] is not None),
            "audio_seconds_per_second": round(sum(r["audio_seconds"] for r in rows) / sum(r["seconds"] for r in rows), 1),
            "rows": rows}


def heard(folder: pathlib.Path, transcribe) -> dict:
    """What a transcriber hears in each spoken sentence, scored against it."""
    pairs = [errors(text, transcribe(folder / f"sentence-{i:02d}.wav")) for i, text in enumerate(SENTENCES)]
    return {"word_error_rate_percent": wer(pairs)}


def chart_spec(results: dict) -> dict:
    """The voice chart's panels (for quality_chart.py) from one or more voice
    results, one row per machine: `results` maps a row name to a result."""
    def row(pick):
        return {where: {name: pick(result.get(name) or {}) for name in ("oragon", "ollama")}
                for where, result in results.items()}

    def get(*keys):
        def pick(data):
            for key in keys:
                if not isinstance(data, dict) or key not in data:
                    return None
                data = data[key]
            return data
        return pick

    def scale(rows) -> int:
        top = max((v for r in rows.values() for v in r.values() if v is not None), default=1)
        return int(top * 1.25) + 1

    panels = []
    for band, title, subtitle, unit, keys in (
            ("stt", "Speech to text: word errors", "LibriSpeech clips, lower is better", "%",
             ("speech_to_text", "word_error_rate_percent")),
            ("stt", "Speech to text: speed", "audio seconds a second, higher is better", "x",
             ("speech_to_text", "audio_seconds_per_second")),
            ("tts", "Text to speech: first word heard", "streamed, lower is better", " ms",
             ("text_to_speech", "first_word_ms_p50")),
            ("tts", "Text to speech: speed", "audio seconds a second, higher is better", "x",
             ("text_to_speech", "audio_seconds_per_second")),
            ("heard", "Text to speech, heard by Oragon's transcriber", "word errors, lower is better", "%",
             ("text_to_speech", "heard_by_oragon", "word_error_rate_percent")),
            ("heard", "Text to speech, heard by Ollama's transcriber", "word errors, lower is better", "%",
             ("text_to_speech", "heard_by_ollama", "word_error_rate_percent"))):
        rows = row(get(*keys))
        if unit == " ms":
            rows = {where: {k: (round(v) if v is not None else None) for k, v in r.items()} for where, r in rows.items()}
        panels.append({"title": title, "subtitle": subtitle, "unit": unit, "band": band,
                       "series": ["oragon", "ollama"], "of": scale(rows), "rows": rows})
    first = next(iter(results.values()))
    return {"title": "Voice: Oragon and Ollama on the same machine",
            "machine": ", ".join(results), "measured": str(first["machine"].get("measured_at", ""))[:10],
            "reading": "Each panel says whether lower or higher is better.",
            "method": "Method: benchmarks/voice.py in this repository; Ollama's models: "
                      f"{OLLAMA_STT} (speech to text), {OLLAMA_TTS} (text to speech).",
            "panels": panels}


def attempt(available: bool, run) -> dict:
    """A measurement, or why the runtime could not take it (Ollama's speech
    models outside Apple Silicon, for one)."""
    if not available:
        return {"available": False, "reason": "the model could not be installed on this machine"}
    try:
        return run()
    except (OSError, ValueError, urllib.error.URLError) as problem:
        return {"available": False, "reason": str(problem)[:200]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clips", type=int, default=73, help="LibriSpeech clips to transcribe (default 73, all)")
    parser.add_argument("--ollama", default="ollama")
    parser.add_argument("--cpu", action="store_true", help="Ollama's models with num_gpu 0 (Oragon's speech is on the CPU)")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "voice.local.json")
    parser.add_argument("--chart", nargs="+", metavar="NAME=RESULT",
                        help="write the chart's data for quality_chart.py from these results to --out, and run nothing")
    args = parser.parse_args()
    if args.chart:
        results = {name: json.loads(pathlib.Path(path).read_text())
                   for name, path in (item.split("=", 1) for item in args.chart)}
        args.out.write_text(json.dumps(chart_spec(results), indent=1) + "\n")
        return 0
    clips = fetch_clips(args.clips)
    spoken = HERE / "results" / "voice-spoken.local"
    result = {"machine": concurrency.machine(),
              "versions": {"oragon": vs_llama_cpp.oragon_version(),
                           "ollama": vs_llama_cpp.version_of([args.ollama, "--version"]).split()[-1]},
              "models": {"ollama_speech_to_text": OLLAMA_STT, "ollama_text_to_speech": OLLAMA_TTS},
              "clips": "LibriSpeech (CC BY 4.0), hf-internal-testing/librispeech_asr_dummy, clean validation",
              "compute": "Ollama asked for the CPU (num_gpu 0)" if args.cpu else "each its own choice",
              "oragon": {}, "ollama": {}}

    print("Oragon: speech to text, text to speech", file=sys.stderr)
    client = oragon_client()
    try:
        result["oragon"]["speech_to_text"] = transcription(clips, lambda p: oragon_transcribe(client, p))
        result["oragon"]["text_to_speech"] = speaking(lambda t, o: oragon_speak(client, t, o), spoken / "oragon")
        result["oragon"]["text_to_speech"]["heard_by_oragon"] = heard(spoken / "oragon",
                                                                      lambda p: oragon_transcribe(client, p))
    finally:
        client.close()

    print("Ollama: speech to text, text to speech", file=sys.stderr)
    process, base, pulled = start_ollama(args.ollama, args.cpu)
    stt, tts = pulled.get(OLLAMA_STT, OLLAMA_STT), pulled.get(OLLAMA_TTS, OLLAMA_TTS)
    try:
        result["ollama"]["speech_to_text"] = attempt(
            OLLAMA_STT in pulled, lambda: transcription(clips, lambda p: ollama_transcribe(base, p, stt)))
        result["ollama"]["processor"] = {"speech_to_text": ollama_processors(args.ollama)}
        result["ollama"]["text_to_speech"] = attempt(
            OLLAMA_TTS in pulled, lambda: speaking(lambda t, o: ollama_speak(base, t, o, tts), spoken / "ollama"))
        result["ollama"]["processor"]["text_to_speech"] = ollama_processors(args.ollama)
        if "available" not in result["ollama"]["speech_to_text"]:
            for name in ("oragon", "ollama"):
                if "available" not in result[name]["text_to_speech"]:
                    result[name]["text_to_speech"]["heard_by_ollama"] = heard(
                        spoken / name, lambda p: ollama_transcribe(base, p, stt))
    finally:
        vs_llama_cpp.stop(process)

    if "available" not in result["ollama"]["text_to_speech"]:
        print("Oragon: what Ollama said", file=sys.stderr)
        client = oragon_client()
        try:
            result["ollama"]["text_to_speech"]["heard_by_oragon"] = heard(spoken / "ollama",
                                                                          lambda p: oragon_transcribe(client, p))
        finally:
            client.close()

    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for name in ("oragon", "ollama"):
        print(f"{name}: " + json.dumps({part: {k: v for k, v in data.items() if k != "rows"}
                                        for part, data in result[name].items()}), file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
