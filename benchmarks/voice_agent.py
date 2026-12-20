"""A voice agent, full duplex: how soon it answers, and how soon it goes quiet
when the caller talks over it. Through the SDK's `client.voice.open`, as an
app drives a call.

    pip install oragon
    python benchmarks/voice_agent.py                    # 20 turns, 20 interruptions
    python benchmarks/voice_agent.py --turns 30 --barge 30 --cpu

The caller is the engine's own voice (another speaker than the agent's): each
question is said by `client.audio.speak` once, then sent as microphone audio
at real-time pace in 20 ms pieces, followed by silence, as a microphone would
send it. The client plays what it is sent at once, says how far it has
played every 100 ms (`call.mark`), and stops playing on `flush`. Device
latency is not included. Echo is `"none"`: the caller's audio holds only the
caller.

- **Turns.** From the caller's last loud sample to the first audio of the
  reply arriving, and to its first loud sample playing (what a person
  hears). The engine's own figures (`metrics`: end of turn, first token,
  first audio, voice to voice) are kept beside them.
- **Talking over the agent.** The agent says a long line (`call.say`); 1 to
  4 seconds in, the caller asks a question over it. From the caller's first
  loud sample to the agent going quiet (`agent_paused`, which the client
  acts on at once), the engine's own `barge_silence_ms`, and from the caller
  stopping to the first audio of the answer.

Ollama has no voice call: no live speech, no full-duplex API and no
barge-in (its documentation lists transcription and speech endpoints only),
so it has no row here. `benchmarks/voice.py` compares the parts both have.
"""

import argparse
import json
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concurrency  # noqa: E402  (the machine record)
import vs_llama_cpp  # noqa: E402  (the version)

RATE = 24_000
CHUNK_MS = 20
MARK_MS = 100
LOUD = 0.02 * 32768

QUESTIONS = [
    "What is the capital of France?",
    "How many legs does a spider have?",
    "Can you tell me a fun fact about the moon?",
    "What should I cook for dinner tonight?",
    "How do I say good morning in Spanish?",
    "What is two plus two?",
    "Why is the sky blue?",
    "Give me one tip for sleeping better.",
    "What is the tallest mountain in the world?",
    "How long does it take to boil an egg?",
]

LINE = (
    "Here is the plan for today, step by step. First we will check the weather and pack "
    "a light jacket. Then we will take the train into the city. After lunch we can visit "
    "the museum and walk along the river. Then we head home before dark."
)


def samples(pcm: bytes) -> memoryview:
    return memoryview(pcm).cast("h")


def first_loud(pcm: bytes) -> int:
    """The first loud sample, or len."""
    s = samples(pcm)
    return next((i for i in range(len(s)) if abs(s[i]) > LOUD), len(s))


def last_loud(pcm: bytes) -> int:
    """One past the last loud sample, or 0."""
    s = samples(pcm)
    return next((i + 1 for i in range(len(s) - 1, -1, -1) if abs(s[i]) > LOUD), 0)


class Player:
    """The loudspeaker: plays each reply from its first audio on, in real time."""

    def __init__(self):
        self.reply, self.received, self.started = None, 0, None

    def audio(self, at: float, event) -> None:
        if event.reply != self.reply:
            self.reply, self.received, self.started = event.reply, 0, at
        self.received += len(event.pcm or b"") // 2

    def played(self, now: float) -> int:
        return 0 if self.started is None else min(self.received, int((now - self.started) * RATE))

    def flush(self, now: float) -> None:
        self.received = self.played(now)


class Mic:
    """The microphone: one 20 ms piece at its real time, playout marks every
    100 ms, and the events that arrived meanwhile, stamped on arrival."""

    def __init__(self, call, player: Player):
        self.call, self.player = call, player
        self.clock = self.last_mark = self.sent_at = time.perf_counter()
        self.piece = RATE * CHUNK_MS // 1000

    def tick(self, pcm: bytes = b"") -> list:
        pcm = pcm.ljust(self.piece * 2, b"\0")
        self.clock += CHUNK_MS / 1000
        while time.perf_counter() < self.clock:
            time.sleep(0.001)
        self.call.send(pcm)
        now = self.sent_at = time.perf_counter()
        if self.player.reply is not None and now - self.last_mark >= MARK_MS / 1000:
            self.call.mark(self.player.reply, self.player.played(now))
            self.last_mark = now
        return [(time.perf_counter(), event) for event in self.call.poll()]

    def say(self, pcm: bytes, handle) -> tuple:
        """Send `pcm` at real time; when its first and last loud samples went out."""
        first, last, onset, stopped = first_loud(pcm), last_loud(pcm), None, None
        step = self.piece * 2
        for at in range(0, len(pcm), step):
            handle(self.tick(pcm[at:at + step]))
            n = at // 2 + self.piece
            if onset is None and n > first:
                onset = self.sent_at - (n - first) / RATE
            if stopped is None and n >= last:
                stopped = self.sent_at - (n - last) / RATE
        return onset, stopped


def percentiles(values: list) -> dict:
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0}

    def at(p):
        k = (len(values) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(values) - 1)
        return round(values[lo] + (values[hi] - values[lo]) * (k - lo))

    return {"n": len(values), "p50_ms": at(0.5), "p95_ms": at(0.95)}


class Answer:
    """One question's answer, as its events arrive: when its first audio came
    and when its first loud sample played, the engine's figures, and whether
    it is over."""

    def __init__(self, player: Player):
        self.player, self.stopped = player, None
        self.first = self.voice = self.metrics = self.reply = None
        self.done = False

    def handle(self, arrived: list) -> None:
        for at, event in arrived:
            if event.type == "audio_out":
                self.player.audio(at, event)
                pcm = event.pcm or b""
                if self.first is None and self.stopped is not None and at > self.stopped:
                    self.first, self.reply = at, event.reply
                if self.voice is None and event.reply == self.reply:
                    loud = first_loud(pcm)
                    if loud < len(pcm) // 2:
                        self.voice = self.player.started + (self.player.received - len(pcm) // 2 + loud) / RATE
            elif event.type == "flush" and event.reply == self.player.reply:
                self.player.flush(at)
            elif event.type == "metrics":
                self.metrics = event
            elif event.type == "reply_done" and event.reply == self.reply:
                self.done = True


class Interruption:
    """The caller talking over a line: when the agent went quiet, the engine's
    own figure, and when the answer to the new question began."""

    def __init__(self, player: Player):
        self.player, self.onset, self.stopped = player, None, None
        self.line = self.line_at = self.paused = self.barge = self.answer = None
        self.done = False

    def handle(self, arrived: list) -> None:
        for at, event in arrived:
            if event.type == "audio_out":
                self.player.audio(at, event)
                if self.line is None:
                    self.line, self.line_at = event.reply, at
                elif event.reply != self.line and self.stopped is not None and self.answer is None:
                    self.answer = at
            elif event.type == "agent_paused" and self.line is not None and self.paused is None:
                # The caller is the only voice on the line: the first pause
                # after the line started is theirs (the onset is known once
                # their audio has gone out).
                self.paused = at
            elif event.type == "flush" and event.reply == self.player.reply:
                self.player.flush(at)
            elif event.type == "metrics" and event.barge_silence_ms is not None:
                self.barge = event.barge_silence_ms
            elif event.type == "reply_done" and event.reply not in (None, self.line) and self.answer:
                self.done = True


def ms(later, earlier):
    return None if later is None or earlier is None else round((later - earlier) * 1000)


def turns(client, questions: list, count: int, turn: str) -> list:
    results = []
    with client.voice.open(instructions="Answer in one short sentence.", echo="none", turn=turn,
                           sample_rate=RATE) as call:
        player = Player()
        mic = Mic(call, player)
        for i in range(count):
            question, pcm = questions[i % len(questions)]
            answer = Answer(player)
            _, answer.stopped = mic.say(pcm, answer.handle)
            deadline = time.perf_counter() + 30
            while not answer.done and time.perf_counter() < deadline:
                answer.handle(mic.tick())
            for _ in range(1_000 // CHUNK_MS):  # the end of the reply plays, then quiet
                answer.handle(mic.tick())
            m = answer.metrics
            results.append({
                "question": question,
                "first_audio_ms": ms(answer.first, answer.stopped),
                "first_voice_ms": ms(answer.voice, answer.stopped),
                "engine": None if m is None else {k: getattr(m, k) for k in ("eou_ms", "ttft_ms", "tts_first_ms",
                                                                             "v2v_ms")},
            })
            print(f"turn {i + 1}: {results[-1]['first_audio_ms']} ms to the first audio", file=sys.stderr)
    return results


def barge(client, questions: list, count: int, turn: str, seed: int) -> list:
    rng = random.Random(seed)
    results = []
    for i in range(count):
        question, pcm = questions[i % len(questions)]
        with client.voice.open(instructions="Answer in one short sentence.", echo="none", turn=turn,
                               sample_rate=RATE) as call:
            player = Player()
            mic = Mic(call, player)
            call.say(LINE)
            cut = Interruption(player)
            talk_after = rng.uniform(1.0, 4.0)  # seconds of the line heard first
            deadline = time.perf_counter() + 30
            while (cut.line_at is None or time.perf_counter() - cut.line_at < talk_after) \
                    and time.perf_counter() < deadline:
                cut.handle(mic.tick())
            cut.onset, cut.stopped = mic.say(pcm, cut.handle)
            deadline = time.perf_counter() + 30
            while not cut.done and time.perf_counter() < deadline:
                cut.handle(mic.tick())
            results.append({"question": question, "quiet_ms": ms(cut.paused, cut.onset),
                            "engine_barge_silence_ms": cut.barge, "answer_ms": ms(cut.answer, cut.stopped)})
            print(f"interruption {i + 1}: quiet after {results[-1]['quiet_ms']} ms, answered "
                  f"{results[-1]['answer_ms']} ms after the caller stopped", file=sys.stderr)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--barge", type=int, default=20)
    parser.add_argument("--turn", default="smart", choices=["smart", "silence"])
    parser.add_argument("--cpu", action="store_true", help="the chat model on the CPU too (speech always is)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "voice-agent.local.json")
    args = parser.parse_args()

    from oragon import Engine, LocalModel, Oragon

    client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_0_5B, cpu=args.cpu)
    try:
        questions = [(q, client.audio.speak(q, voice="am_michael").audio) for q in QUESTIONS]
        result = {"machine": concurrency.machine(), "versions": {"oragon": vs_llama_cpp.oragon_version()},
                  "chat_model": "qwen2.5-0.5b", "compute": "cpu" if args.cpu else "chat on the GPU, speech on the CPU",
                  "turn": args.turn}
        if args.turns:
            rows = turns(client, questions, args.turns, args.turn)
            result["turns"] = {"first_audio": percentiles([r["first_audio_ms"] for r in rows]),
                               "first_voice": percentiles([r["first_voice_ms"] for r in rows]),
                               "engine_v2v": percentiles([(r["engine"] or {}).get("v2v_ms") for r in rows]),
                               "rows": rows}
        if args.barge:
            rows = barge(client, questions, args.barge, args.turn, args.seed)
            result["barge"] = {"quiet": percentiles([r["quiet_ms"] for r in rows]),
                               "engine_barge_silence": percentiles([r["engine_barge_silence_ms"] for r in rows]),
                               "answer": percentiles([r["answer_ms"] for r in rows]), "rows": rows}
    finally:
        client.close()
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: {m: v for m, v in d.items() if m != "rows"} for k, d in result.items()
                      if k in ("turns", "barge")}), file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
