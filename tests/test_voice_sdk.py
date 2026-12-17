"""`client.voice` against a stand-in engine that speaks the voice JSONL: the
SDK moves audio, maps events and runs the caller's tools, and decides
nothing. Runs anywhere: no engine, no model, no audio device."""

import asyncio
import base64
import concurrent.futures
import json
import queue
import sys
import threading
import time
import types

import pytest

from oragon import (
    AsyncVoiceCall,
    EngineDiedError,
    PaidPlanRequiredError,
    TtsAllowanceError,
    TtsUnavailableError,
    VoiceAllowanceError,
    VoiceCall,
    VoiceCallLimitError,
    VoiceDialError,
    VoiceEvent,
    VoiceTrialEndedError,
    VoiceUnavailableError,
    user,
)
from oragon.local import audio as audio_module
from oragon.local import download as download_module
from oragon.local import engine as engine_module
from oragon.local.errors import LocalEngineError, MalformedRequestError, error_for
from oragon.voice import LocalAudio
from oragon.voice import _call as call_module

RATE = 24000


class _Engine:
    """What a voice call needs of an engine: its features, a routed inbox,
    and answers to each message type. Every message goes through JSON, as on
    the wire. `answers[type]` is a list of events sent back for each message
    of that type; a list of lists answers successive messages in turn."""

    _tcp = None
    _socket_path = None
    _license_key = None

    def __init__(self, answers=None, features=("voice_agent",)):
        self.answers = {"voice_open": [{"type": "voice_ready", "settings": {"turn": "smart"},
                                        "voice": "af_heart", "rate_out": RATE}],
                        **(answers or {})}
        self._features = frozenset(features)
        self.sent = []
        self.inbox = None
        self.call_id = None
        self.released = 0
        self.gone = False

    def start(self):
        pass

    def features(self):
        return self._features

    def _waiting_on(self, request_id):
        engine = self
        engine.inbox = queue.Queue()

        class Claim:
            def __enter__(self):
                return engine.inbox

            def __exit__(self, *_exc):
                engine.released += 1

        return Claim()

    def _deadline(self):
        return None

    def _next_event(self, inbox, _deadline=None):
        return inbox.get(timeout=10)

    def _died(self):
        return error_for("engine_died", "the engine stopped")

    def control(self, payload):
        self.sent.append(payload)
        return {"type": "ok"}

    def _send(self, message):
        if self.gone:
            raise EngineDiedError(body="lost the connection", code="engine_died")
        message = json.loads(json.dumps(message))
        self.sent.append(message)
        if message["type"] == "voice_open":
            self.call_id = message["id"]
        replies = self.answers.get(message["type"], [])
        if replies and isinstance(replies[0], list):
            replies = replies.pop(0)
        for event in replies:
            self.emit(**event)

    def emit(self, **event):
        self.inbox.put({**event, "id": self.call_id})

    def of(self, kind):
        return [m for m in self.sent if m["type"] == kind]


def _client(engine):
    return call_module.LocalVoiceClient(engine)


_REAL_TURN_FETCH = call_module._fetch_turn_model


@pytest.fixture(autouse=True)
def turn_fetches(monkeypatch):
    """No test reaches the download service for the end-of-turn model; the
    engines a call asked to fetch it for are recorded here."""
    asked = []
    monkeypatch.setattr(call_module, "_fetch_turn_model", asked.append)
    return asked


def _until(condition, within=5.0):
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _b64(data):
    return base64.b64encode(data).decode()


def _closing():
    return {"voice_close": [{"type": "voice_closed", "voice_seconds": 12.5}]}


# --- opening -----------------------------------------------------------------


def test_open_sends_only_what_was_set_and_reads_what_the_engine_runs_with():
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        assert isinstance(call, VoiceCall)
        assert call.settings == {"turn": "smart"} and call.voice == "af_heart" and call.sample_rate == RATE
    [opened] = engine.of("voice_open")
    assert opened == {"type": "voice_open", "id": opened["id"], "echo": "engine", "rate_in": RATE, "rate_out": RATE}
    assert call.closed and call.voice_seconds == 12.5


def test_every_setting_is_passed_through():
    def find_table(people: int, time: str) -> str:
        """Find a free table."""
        return "8pm"

    definition = {"type": "function", "function": {"name": "cancel", "parameters": {"type": "object"}}}
    engine = _Engine(_closing())
    with _client(engine).open(instructions="You book tables.", history=[user("hi"), {"role": "assistant",
                              "content": "Hello"}], tools=[find_table, definition], voice="am_michael",
                              speed=1.1, turn="silence", interruptions=False, echo="none", sample_rate=16000):
        pass
    [opened] = engine.of("voice_open")
    assert opened["instructions"] == "You book tables."
    assert opened["history"] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello"}]
    assert [t["function"]["name"] for t in opened["tools"]] == ["find_table", "cancel"]
    assert opened["tools"][0]["function"]["parameters"]["required"] == ["people", "time"]
    assert (opened["voice"], opened["speed"], opened["turn"], opened["interruptions"]) == (
        "am_michael", 1.1, "silence", "off")
    assert (opened["echo"], opened["rate_in"], opened["rate_out"]) == ("none", 16000, 16000)


def test_tools_by_name_use_that_name():
    engine = _Engine(_closing())
    with _client(engine).open(tools={"lookup": lambda order: order}):
        pass
    assert engine.of("voice_open")[0]["tools"][0]["function"]["name"] == "lookup"


@pytest.mark.parametrize("tools", ["find_table", [42], {"a": {"type": "function"}}])
def test_tools_that_are_not_functions_or_definitions_are_refused_before_sending(tools):
    engine = _Engine()
    with pytest.raises(TypeError):
        _client(engine).open(tools=tools)
    assert engine.sent == []


def test_an_engine_without_voice_calls_fails_closed():
    engine = _Engine(features=("speech", "tts"))
    with pytest.raises(VoiceUnavailableError):
        _client(engine).open()
    assert engine.sent == [], "nothing is sent to an engine that cannot do it"


def test_a_client_with_no_engine_here_says_voice_is_local_only():
    with pytest.raises(VoiceUnavailableError):
        call_module._NoVoice().open()


@pytest.mark.parametrize("code,cls,retryable", [
    ("voice_unavailable", VoiceUnavailableError, False),
    ("voice_trial_ended", VoiceTrialEndedError, False),
    ("voice_allowance_used", VoiceAllowanceError, False),
    ("voice_call_limit", VoiceCallLimitError, True),
    ("voice_door_unavailable", PaidPlanRequiredError, False),
    ("no_tts_model", TtsUnavailableError, False),
    ("tts_allowance_used", TtsAllowanceError, False),
])
def test_each_refusal_is_its_own_type(code, cls, retryable):
    error = error_for(code, "said by the engine")
    assert type(error) is cls and error.retryable is retryable and error.error_code == code
    engine = _Engine({"voice_open": [{"type": "error", "code": code, "message": "said by the engine"}]})
    engine._tcp = "10.0.0.2:7000"  # nothing is fetched for an engine on another machine
    with pytest.raises(cls):
        _client(engine).open()
    assert engine.released == 1, "a refused call holds nothing"
    assert engine.of("voice_abort") == [], "a refused open has nothing to abort"


def test_a_missing_voice_model_is_fetched_once_and_the_call_opened_again(monkeypatch):
    fetched = []
    monkeypatch.setattr(call_module, "_tts_model", lambda engine: "kokoro-82m")
    monkeypatch.setattr(download_module, "maybe_download_speech", lambda name: fetched.append(name) or "/models/x")
    engine = _Engine({"voice_open": [
        [{"type": "error", "code": "no_tts_model", "message": "no voice"}],
        [{"type": "voice_ready", "voice": "af_heart", "rate_out": RATE}],
    ], **_closing()})
    with _client(engine).open() as call:
        assert call.voice == "af_heart"
    assert fetched == ["kokoro-82m"]
    assert len(engine.of("voice_open")) == 2


def test_smart_turns_fetch_the_end_of_turn_model_before_the_call(turn_fetches):
    engine = _Engine(_closing())
    with _client(engine).open():
        pass
    with _client(engine).open(turn="smart"):
        pass
    assert turn_fetches == [engine, engine], "smart turns, the default, ask for the model first"
    for turn in ("silence", "manual"):
        with _client(engine).open(turn=turn):
            pass
    assert len(turn_fetches) == 2, "turns that end on a pause or on commit() need no model"


def test_the_end_of_turn_model_is_fetched_on_this_machine_only(monkeypatch):
    fetched = []
    monkeypatch.setattr(download_module, "default_model", lambda kind, fallback: fallback)
    monkeypatch.setattr(download_module, "installed_name", lambda name: name)
    monkeypatch.setattr(download_module, "maybe_download_speech", lambda name: fetched.append(name) or "/models/x")
    _REAL_TURN_FETCH(_Engine())
    assert fetched == ["smart-turn-v3"]
    remote = _Engine()
    remote._tcp = "10.0.0.2:7000"
    _REAL_TURN_FETCH(remote)
    assert fetched == ["smart-turn-v3"], "an engine on another machine has its operator's models"


def test_an_end_of_turn_model_that_cannot_be_fetched_never_fails_the_call(monkeypatch):
    def offline(name):
        raise OSError("no network")

    monkeypatch.setattr(download_module, "default_model", lambda kind, fallback: fallback)
    monkeypatch.setattr(download_module, "installed_name", lambda name: name)
    monkeypatch.setattr(download_module, "maybe_download_speech", offline)
    _REAL_TURN_FETCH(_Engine())  # no raise: turns end on a pause instead


def test_a_model_kept_under_an_older_name_is_found_without_the_network(monkeypatch, tmp_path):
    installed = {"speech-english-v2": tmp_path / "speech-english-v2"}
    saved = {"oragon-speech-english-v2": types.SimpleNamespace(aliases=("speech-english-v2",))}
    monkeypatch.setattr(download_module, "_is_model_name", lambda model: True)
    monkeypatch.setattr(download_module, "_installed_dir", installed.get)
    monkeypatch.setattr(download_module, "_last_read", lambda: types.SimpleNamespace(oragon=saved))
    monkeypatch.setattr(download_module, "full_catalogue", lambda: pytest.fail("no network at engine start"))
    assert download_module.installed_under_older_name("oragon-speech-english-v2") == tmp_path / "speech-english-v2"
    assert download_module.installed_under_older_name("kokoro-82m") is None, "not installed, nothing to name"
    installed["oragon-speech-english-v2"] = tmp_path / "oragon-speech-english-v2"
    assert download_module.installed_under_older_name("oragon-speech-english-v2") is None, "the engine finds it itself"


def test_the_engine_is_told_of_models_kept_under_older_names_only(monkeypatch, tmp_path):
    older = {"oragon-speech-english-v2": tmp_path / "speech-english-v2"}
    monkeypatch.setattr(download_module, "installed_under_older_name", older.get)
    assert engine_module.LocalEngine._renamed_model_args(object()) == ["--speech-model", str(tmp_path / "speech-english-v2")]
    older.clear()
    assert engine_module.LocalEngine._renamed_model_args(object()) == []


@pytest.mark.parametrize("kind,words", [
    ("speech", "speech model"), ("tts", "voice model"), ("turn", "end-of-turn model"),
    ("tidy", "tidy model"), (None, "speech model"),
])
def test_downloads_name_a_model_by_its_kind(monkeypatch, kind, words):
    listed = None if kind is None else ("m", types.SimpleNamespace(kind=kind, aliases=()))
    monkeypatch.setattr(download_module, "_listed", lambda model: listed)
    assert download_module._what("m") == words


def test_a_model_that_cannot_be_fetched_leaves_the_refusal_standing(monkeypatch):
    monkeypatch.setattr(call_module, "_tts_model", lambda engine: "kokoro-82m")
    monkeypatch.setattr(download_module, "maybe_download_speech", lambda name: None)
    engine = _Engine({"voice_open": [{"type": "error", "code": "no_tts_model", "message": "no voice"}]})
    with pytest.raises(TtsUnavailableError):
        _client(engine).open()


def test_a_check_in_the_engine_asks_for_is_made_and_the_call_opened_again(monkeypatch):
    import oragon._checkin as checkin_module

    asked = []
    monkeypatch.setattr(checkin_module, "check_in", lambda *a, **k: asked.append(k.get("reason")) or True)
    monkeypatch.setattr(audio_module, "_resolve_binary", lambda: "serve")
    engine = _Engine({"voice_open": [
        [{"type": "error", "code": "checkin_required", "message": "check in"}],
        [{"type": "voice_ready", "rate_out": RATE}],
    ], **_closing()})
    with _client(engine).open():
        pass
    assert asked == ["speech"]


def test_an_answer_that_is_not_ready_aborts_the_open():
    engine = _Engine({"voice_open": [{"type": "something_else"}]})
    with pytest.raises(LocalEngineError):
        _client(engine).open()
    assert len(engine.of("voice_abort")) == 1 and engine.released == 1


# --- sending -----------------------------------------------------------------


def test_audio_goes_as_numbered_pairs_of_microphone_and_played():
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        call.send(b"\x01\x00\x02\x00", b"\x03\x00\x04\x00")
        call.send(bytearray(b"\x05\x00"))
        with pytest.raises(ValueError):
            call.send(b"\x00\x00", b"\x00\x00\x00\x00")
    first, second = engine.of("voice_audio")
    assert (first["seq"], first["mic"], first["played"]) == (0, _b64(b"\x01\x00\x02\x00"), _b64(b"\x03\x00\x04\x00"))
    assert (second["seq"], second["mic"], second["played"]) == (1, _b64(b"\x05\x00"), "")
    assert first["id"] == second["id"] == engine.call_id


def test_marks_lines_interrupts_and_results_are_sent_as_the_engine_reads_them():
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        call.mark(2, 4800)
        call.say("Welcome to Mama's Kitchen.", interruptible=False)
        call.interrupt()
        call.tool_result("c1", {"ok": True})
        call.tool_result("c2", "done")
        with pytest.raises(MalformedRequestError):
            call.say("  ")
    strip = [{k: v for k, v in m.items() if k != "id"} for m in engine.sent[1:-1]]
    assert strip == [
        {"type": "playout_mark", "reply": 2, "played_samples": 4800},
        {"type": "voice_say", "text": "Welcome to Mama's Kitchen.", "interruptible": False},
        {"type": "voice_interrupt"},
        {"type": "tool_result", "call_id": "c1", "result": '{"ok": true}'},
        {"type": "tool_result", "call_id": "c2", "result": "done"},
    ]


def test_commit_ends_the_turn_and_the_engine_says_so():
    engine = _Engine({"voice_commit": [{"type": "turn_end", "utterance": 0, "text": "a table for two",
                                         "by": "manual"}], **_closing()})
    with _client(engine).open(turn="manual") as call:
        call.commit()
        event = next(call.events(timeout=5))
    assert engine.of("voice_open")[0]["turn"] == "manual"
    assert engine.of("voice_commit") == [{"type": "voice_commit", "id": engine.call_id}], "nothing else is sent"
    assert (event.type, event.by, event.text) == ("turn_end", "manual", "a table for two")


def test_nothing_is_sent_on_a_closed_call():
    engine = _Engine(_closing())
    call = _client(engine).open()
    call.close()
    for send in (lambda: call.send(b"\x00\x00"), call.interrupt, call.commit, lambda: call.say("hi"),
                 lambda: call.mark(0, 0), lambda: call.tool_result("c", "x")):
        with pytest.raises(LocalEngineError):
            send()


# --- events ------------------------------------------------------------------


def test_every_engine_event_is_a_voice_event():
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        engine.emit(type="user_started", utterance=0)
        engine.emit(type="user_partial", utterance=0, text="I'd like")
        engine.emit(type="user_eager", utterance=0, text="I'd like a table")
        engine.emit(type="user_resumed", utterance=0)
        engine.emit(type="user_final", utterance=0, text="I'd like a table for two")
        engine.emit(type="turn_end", utterance=0, text="I'd like a table for two", by="silence")
        engine.emit(type="reply_started", reply=0)
        engine.emit(type="audio_out", reply=0, seq=0, sample_offset=0, rate=RATE, pcm=_b64(b"\x01\x00\x02\x00"))
        engine.emit(type="reply_text", reply=0, text="Sure.")
        engine.emit(type="flush", reply=0, mode="pause")
        engine.emit(type="agent_paused", reply=0)
        engine.emit(type="agent_resumed", reply=0)
        engine.emit(type="interrupt", reply=0, reason="words")
        engine.emit(type="history_truncated", reply=0, heard_text="Sure.")
        engine.emit(type="reply_done", reply=0, interrupted=True)
        engine.emit(type="metrics", eou_ms=210, ttft_ms=95.5, tts_first_ms=140, v2v_ms=640, barge_silence_ms=180)
        engine.emit(type="voice_notice", code="voice_minutes_low", message="5 voice minutes left", seconds_left=300)
        call.close()
        events = list(call.events())
    by_type = {e.type: e for e in events}
    assert [e.type for e in events][-1] == "voice_closed"
    assert by_type["user_final"].text == "I'd like a table for two" and by_type["user_final"].utterance == 0
    assert by_type["turn_end"].by == "silence"
    audio = by_type["audio_out"]
    assert (audio.pcm, audio.rate, audio.sample_offset, audio.reply, audio.seq) == (b"\x01\x00\x02\x00", RATE, 0, 0, 0)
    assert by_type["flush"].mode == "pause" and by_type["interrupt"].reason == "words"
    assert by_type["history_truncated"].heard_text == "Sure." and by_type["reply_done"].interrupted is True
    metrics = by_type["metrics"]
    assert (metrics.eou_ms, metrics.ttft_ms, metrics.tts_first_ms, metrics.v2v_ms, metrics.barge_silence_ms) == (
        210, 95.5, 140, 640, 180)
    assert by_type["voice_closed"].voice_seconds == 12.5
    notice = by_type["voice_notice"]
    assert (notice.code, notice.message, notice.seconds_left) == ("voice_minutes_low", "5 voice minutes left", 300)
    assert "pcm=<4 bytes>" in repr(audio)


def test_fields_of_the_wrong_type_are_none_and_new_events_still_arrive():
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        engine.emit(type="user_final", utterance="zero", text=7)
        engine.emit(type="audio_out", reply=True, rate="fast", pcm="not base64!")
        engine.emit(type="something_new", reply=3)
        _until(lambda: call._events.qsize() >= 3)
        final, audio, new = call.poll()
    assert final.utterance is None and final.text is None
    assert audio.reply is None and audio.rate is None and audio.pcm is None
    assert new.type == "something_new" and new.reply == 3


def test_an_error_mid_call_is_raised_where_it_is_read_and_the_call_carries_on():
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        engine.emit(type="user_final", utterance=0, text="one")
        engine.emit(type="error", code="tts_allowance_used", message="the minutes are used")
        engine.emit(type="user_final", utterance=1, text="two")
        _until(lambda: call._events.qsize() >= 3)
        assert [e.text for e in call.poll()] == ["one"]
        with pytest.raises(TtsAllowanceError):
            call.poll()
        assert [e.text for e in call.poll()] == ["two"]
        engine.emit(type="error", code="voice_unavailable", message="gone")
        with pytest.raises(VoiceUnavailableError):
            next(call.events(timeout=5))


def test_an_engine_that_dies_mid_call_ends_it_with_the_reason():
    engine = _Engine()
    call = _client(engine).open()
    engine.inbox.put(None)
    with pytest.raises(EngineDiedError):
        list(call.events(timeout=5))
    assert list(call.events(timeout=1)) == []
    assert call.closed and engine.released == 1


def test_events_nobody_reads_are_bounded(monkeypatch):
    monkeypatch.setattr(call_module, "_EVENT_BACKLOG", 8)
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        for n in range(50):
            engine.emit(type="user_partial", utterance=n, text=str(n))
        call.close()
        kept = list(call.events())
    assert len(kept) <= 8 and kept[-1].type == "voice_closed"
    assert [e.utterance for e in kept[:-1]] == list(range(50 - len(kept) + 1, 50))


# --- tools -------------------------------------------------------------------


def _tool_results(engine, count):
    _until(lambda: len(engine.of("tool_result")) >= count)
    return {m["call_id"]: m["result"] for m in engine.of("tool_result")}


def test_a_tool_call_runs_the_function_and_returns_its_result():
    seen = []

    def find_table(people: int, time: str = "now") -> dict:
        seen.append(threading.current_thread().name)
        return {"table": 4, "people": people, "time": time}

    def broken() -> str:
        raise RuntimeError("the booking system is down")

    engine = _Engine(_closing())
    with _client(engine).open(tools=[find_table, broken]) as call:
        engine.emit(type="tool_call", call_id="c1", name="find_table", args={"people": 2, "extra": 1})
        engine.emit(type="tool_call", call_id="c2", name="find_table", args='{"people": 3, "time": "8pm"}')
        engine.emit(type="tool_call", call_id="c3", name="broken", args={})
        engine.emit(type="tool_call", call_id="c4", name="find_table", args={})
        results = _tool_results(engine, 4)
        events = []
        while len(events) < 4:
            events += call.poll()
    assert json.loads(results["c1"]) == {"table": 4, "people": 2, "time": "now"}
    assert json.loads(results["c2"]) == {"table": 4, "people": 3, "time": "8pm"}
    assert json.loads(results["c3"]) == {"error": "RuntimeError: the booking system is down"}
    assert "people" in json.loads(results["c4"])["error"]
    assert all(name.startswith("oragon-voice-tool") for name in seen), "tools run off the reading thread"
    assert [e.name for e in events if e.type == "tool_call"] == ["find_table", "find_table", "broken", "find_table"]
    assert events[1].args == {"people": 3, "time": "8pm"}


def test_on_tool_answers_tools_given_as_definitions_and_async_functions_work():
    async def lookup(order: str) -> str:
        await asyncio.sleep(0)
        return f"order {order} ships today"

    definition = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
    engine = _Engine(_closing())
    with _client(engine).open(tools=[lookup, definition], on_tool=lambda name, args: f"{name}: sunny in {args['city']}"):
        engine.emit(type="tool_call", call_id="w", name="weather", args={"city": "Lagos"})
        engine.emit(type="tool_call", call_id="o", name="lookup", args={"order": "A7"})
        results = _tool_results(engine, 2)
    assert results == {"w": "weather: sunny in Lagos", "o": "order A7 ships today"}


def test_a_tool_nobody_answers_is_left_to_the_caller():
    definition = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
    engine = _Engine(_closing())
    with _client(engine).open(tools=[definition]) as call:
        engine.emit(type="tool_call", call_id="w", name="weather", args={})
        event = next(call.events(timeout=5))
        call.tool_result(event.call_id, "sunny")
    assert [m["result"] for m in engine.of("tool_result")] == ["sunny"]


# --- ending ------------------------------------------------------------------


def test_close_waits_for_the_engine_to_say_the_call_is_over():
    engine = _Engine(_closing())
    call = _client(engine).open()
    call.close()
    assert call.closed and call.voice_seconds == 12.5 and engine.released == 1
    call.close()  # safe twice
    assert len(engine.of("voice_close")) == 1 and engine.of("voice_abort") == []


def test_a_close_the_engine_never_finishes_is_thrown_away():
    engine = _Engine()
    call = _client(engine).open()
    call.close(timeout=0.2)
    assert len(engine.of("voice_abort")) == 1
    _until(lambda: engine.released == 1)
    assert call.closed and list(call.events(timeout=1)) == []


def test_abort_ends_the_call_at_once_and_a_reader_waiting_on_it():
    engine = _Engine()
    call = _client(engine).open()
    read = []
    reader = threading.Thread(target=lambda: read.extend(call.events()))
    reader.start()
    call.abort()
    reader.join(5)
    assert not reader.is_alive() and read == []
    call.abort()
    assert len(engine.of("voice_abort")) == 1 and engine.of("voice_close") == []


def test_leaving_on_an_error_aborts_and_leaving_normally_closes():
    engine = _Engine(_closing())
    with pytest.raises(RuntimeError):
        with _client(engine).open():
            raise RuntimeError("the app failed")
    assert [m["type"] for m in engine.sent] == ["voice_open", "voice_abort"]


def test_close_after_the_connection_is_gone_still_ends_the_call():
    engine = _Engine()
    call = _client(engine).open()
    engine.gone = True
    call.close(timeout=2)
    assert call.closed


# --- asyncio -----------------------------------------------------------------


def test_the_async_call_takes_the_same_settings_and_runs_async_tools_on_the_loop():
    engine = _Engine(_closing())
    executor = concurrent.futures.ThreadPoolExecutor(4)
    client = call_module.AsyncLocalVoiceClient(call_module.LocalVoiceClient(engine), executor)
    loops = []

    async def lookup(order: str) -> str:
        loops.append(asyncio.get_running_loop())
        return "shipped"

    async def talk():
        async with client.open(instructions="You track orders.", tools=[lookup], turn="silence") as call:
            assert isinstance(call, AsyncVoiceCall) and call.voice == "af_heart" and call.sample_rate == RATE
            await call.send(b"\x00\x00" * 240, b"\x00\x00" * 240)
            await call.say("Hello.")
            await call.interrupt()
            await call.commit()
            await call.mark(0, 240)
            engine.emit(type="tool_call", call_id="c", name="lookup", args={"order": "A7"})
            engine.emit(type="user_final", utterance=0, text="where is my order")
            seen = []
            async for event in call:
                seen.append(event)
                if event.type == "user_final":
                    break
            while not engine.of("tool_result"):
                await asyncio.sleep(0.01)
            await call.close()
        return asyncio.get_running_loop(), seen, call

    loop, seen, call = asyncio.run(talk())
    executor.shutdown()
    assert [e.type for e in seen] == ["tool_call", "user_final"]
    assert loops == [loop], "an async tool runs on the caller's own loop"
    assert engine.of("voice_open")[0]["turn"] == "silence"
    assert [m["result"] for m in engine.of("tool_result")] == ["shipped"]
    assert [m["type"] for m in engine.sent] == ["voice_open", "voice_audio", "voice_say", "voice_interrupt",
                                                 "voice_commit", "playout_mark", "tool_result", "voice_close"]
    assert call.closed and call.voice_seconds == 12.5


# --- placing phone calls -----------------------------------------------------


class _Dialer(_Engine):
    """An engine that places phone calls: `voice_dial` is answered by one
    event, read back as the real engine's `control` does."""

    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def control(self, payload):
        payload = json.loads(json.dumps(payload))
        self.sent.append(payload)
        event = {**self.answer, "id": "d1"}
        if event.get("type") == "error":
            raise error_for(event.get("code"), event.get("message", ""))
        return event


def test_dial_sends_only_what_was_set_and_returns_the_carriers_id():
    engine = _Dialer({"type": "voice_dialed", "call_sid": "CA42", "status": "queued"})
    sid = _client(engine).dial("+15550100", "+15550199", greeting="Hello, this is the clinic.",
                               interruptions=False, dtmf_interrupt="*", dtmf_text=True, speed=1.1,
                               tools=[{"type": "function", "function": {"name": "book"}}],
                               webhook="https://hooks.example.com/calls")
    assert sid == "CA42"
    assert engine.sent == [{
        "type": "voice_dial", "to": "+15550100", "from": "+15550199", "greeting": "Hello, this is the clinic.",
        "interruptions": "off", "dtmf_interrupt": "*", "dtmf_text": "on", "speed": 1.1,
        "tools": [{"type": "function", "function": {"name": "book"}}], "webhook": "https://hooks.example.com/calls",
    }]
    _client(engine).dial("+15550100", "+15550199")
    assert engine.sent[-1] == {"type": "voice_dial", "to": "+15550100", "from": "+15550199"}


@pytest.mark.parametrize("code,cls", [
    ("dial_failed", VoiceDialError),
    ("voice_door_unavailable", PaidPlanRequiredError),
    ("malformed_request", MalformedRequestError),
])
def test_a_call_that_cannot_be_placed_raises_its_own_type(code, cls):
    engine = _Dialer({"type": "error", "code": code, "message": "The 'To' number is not valid."})
    with pytest.raises(cls) as raised:
        _client(engine).dial("+1", "+15550199")
    assert raised.value.code == cls.code and not raised.value.retryable


def test_a_phone_calls_tools_are_definitions_its_webhook_runs():
    engine = _Dialer({"type": "voice_dialed", "call_sid": "CA1"})
    with pytest.raises(TypeError):
        _client(engine).dial("+15550100", "+15550199", tools=[lambda: "no"])
    assert not engine.sent, "nothing was sent"


def test_the_async_client_dials_off_the_event_loop():
    engine = _Dialer({"type": "voice_dialed", "call_sid": "CA7", "status": "queued"})
    executor = concurrent.futures.ThreadPoolExecutor(2)
    client = call_module.AsyncLocalVoiceClient(call_module.LocalVoiceClient(engine), executor)
    sid = asyncio.run(client.dial("+15550100", "+15550199", turn="silence"))
    executor.shutdown()
    assert sid == "CA7"
    assert engine.sent == [{"type": "voice_dial", "to": "+15550100", "from": "+15550199", "turn": "silence"}]


# --- LocalAudio ----------------------------------------------------------------


class _FakeStream:
    """sounddevice's RawStream, minus the device: the test plays the audio
    callback by hand."""

    made = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = self.closed = False
        _FakeStream.made.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True

    def tick(self, mic: bytes, engine=None):
        """One 10 ms piece. With `engine`, returns once its audio was sent,
        as the next piece of a real device comes 10 ms later."""
        sent = len(engine.of("voice_audio")) if engine else 0
        out = bytearray(len(mic))
        self.kwargs["callback"](mic, out, len(mic) // 2, None, None)
        if engine:
            _until(lambda: len(engine.of("voice_audio")) > sent)
        return bytes(out)


@pytest.fixture
def sounddevice(monkeypatch):
    _FakeStream.made = []
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(RawStream=_FakeStream))
    return _FakeStream


FRAME = RATE // 100  # one 10 ms piece, in samples


def _samples(*values):
    return b"".join(int(v).to_bytes(2, "little", signed=True) for v in values)


def test_local_audio_is_one_stream_at_the_calls_rate_in_10_ms_pieces(sounddevice):
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with LocalAudio(call, device=3):
            [stream] = sounddevice.made
            assert stream.started
            assert {k: stream.kwargs[k] for k in ("samplerate", "blocksize", "channels", "dtype", "device")} == {
                "samplerate": RATE, "blocksize": FRAME, "channels": 1, "dtype": "int16", "device": 3}
        assert stream.closed and not stream.started


def test_local_audio_sends_the_microphone_with_exactly_what_it_played(sounddevice):
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with LocalAudio(call) as local:
            [stream] = sounddevice.made
            reply = _samples(*range(1, FRAME + 101))  # one piece and 100 samples more
            engine.emit(type="audio_out", reply=0, seq=0, sample_offset=0, rate=RATE, pcm=_b64(reply))
            _until(lambda: local._played._pieces)
            mic = [_samples(*([7] * FRAME)), _samples(*([8] * FRAME))]
            played = [stream.tick(mic[0], engine), stream.tick(mic[1], engine)]
    assert played[0] == reply[:FRAME * 2]
    assert played[1] == reply[FRAME * 2:] + bytes(FRAME * 2 - 200), "then silence"
    sent = engine.of("voice_audio")
    for at in range(2):
        assert base64.b64decode(sent[at]["mic"]) == mic[at]
        assert base64.b64decode(sent[at]["played"]) == played[at], "the played channel is what was played"
    marks = [(m["reply"], m["played_samples"]) for m in engine.of("playout_mark")]
    assert marks[0] == (0, FRAME), "the first piece of a reply is marked"
    assert marks[-1] == (0, FRAME + 100), "and where it ran out"


def test_local_audio_marks_every_100_ms_of_playing(sounddevice):
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with LocalAudio(call) as local:
            [stream] = sounddevice.made
            reply = _samples(*([1] * FRAME * 30))  # 300 ms
            engine.emit(type="audio_out", reply=4, sample_offset=0, rate=RATE, pcm=_b64(reply))
            _until(lambda: local._played._pieces)
            for _ in range(25):
                stream.tick(bytes(FRAME * 2), engine)
    marks = [m["played_samples"] for m in engine.of("playout_mark")]
    assert marks == [FRAME, FRAME * 11, FRAME * 21]
    assert all(m["reply"] == 4 for m in engine.of("playout_mark"))


def test_a_flush_drops_what_is_waiting_and_is_marked_at_once(sounddevice):
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with LocalAudio(call) as local:
            [stream] = sounddevice.made
            engine.emit(type="audio_out", reply=1, sample_offset=0, rate=RATE, pcm=_b64(_samples(*([5] * FRAME * 5))))
            _until(lambda: local._played._pieces)
            stream.tick(bytes(FRAME * 2))
            _until(lambda: len(engine.of("playout_mark")) == 1)
            engine.emit(type="flush", reply=1, mode="drop")
            _until(lambda: len(engine.of("playout_mark")) == 2)
            assert stream.tick(bytes(FRAME * 2)) == bytes(FRAME * 2), "nothing more of it plays"
    assert [m["played_samples"] for m in engine.of("playout_mark")] == [FRAME, FRAME]


def test_resent_audio_is_marked_from_its_own_offset(sounddevice):
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with LocalAudio(call) as local:
            [stream] = sounddevice.made
            engine.emit(type="audio_out", reply=2, sample_offset=4800, rate=RATE, pcm=_b64(bytes(FRAME * 2)))
            _until(lambda: local._played._pieces)
            stream.tick(bytes(FRAME * 2))
            _until(lambda: engine.of("playout_mark"))
    assert engine.of("playout_mark")[0]["played_samples"] == 4800 + FRAME


def test_audio_at_another_rate_is_not_played(sounddevice):
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with LocalAudio(call) as local:
            engine.emit(type="audio_out", reply=0, sample_offset=0, rate=16000, pcm=_b64(bytes(320)))
            engine.emit(type="user_started", utterance=0)
            next(call.events(timeout=5))
            next(call.events(timeout=5))
            assert not local._played._pieces


def test_local_audio_without_sounddevice_names_the_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    engine = _Engine(_closing())
    with _client(engine).open() as call:
        with pytest.raises(ImportError, match=r'pip install "oragon\[voice\]"'):
            LocalAudio(call).start()
        assert call._listeners == [], "nothing is left listening"


def test_local_audio_takes_an_async_call_once_it_is_open(sounddevice):
    engine = _Engine(_closing())
    executor = concurrent.futures.ThreadPoolExecutor(2)
    client = call_module.AsyncLocalVoiceClient(call_module.LocalVoiceClient(engine), executor)

    async def talk():
        pending = client.open()
        with pytest.raises(LocalEngineError):
            LocalAudio(pending)
        async with pending as call:
            with LocalAudio(call):
                sounddevice.made[0].tick(bytes(FRAME * 2))
                _until(lambda: engine.of("voice_audio"))

    asyncio.run(talk())
    executor.shutdown()


def test_local_audio_refuses_a_call_with_two_rates(sounddevice):
    engine = _Engine({"voice_open": [{"type": "voice_ready", "rate_out": 24000}], **_closing()})
    with _client(engine).open(sample_rate=16000) as call:
        with pytest.raises(ValueError, match="sample_rate=24000"):
            LocalAudio(call).start()
    assert sounddevice.made == []


def test_a_voice_event_is_importable_from_the_package():
    assert VoiceEvent("user_final", text="hi").text == "hi"


# --- which engine holds the calls ----------------------------------------------


def test_a_client_that_names_no_model_gives_calls_an_engine_with_chat_and_speech(monkeypatch):
    from oragon import AsyncOragon, Oragon
    from oragon.local import engine as engine_module

    monkeypatch.setattr(engine_module, "_resolve_model", lambda model: pytest.fail(f"resolved a chat model: {model}"))
    monkeypatch.setattr(engine_module.config, "model", None)
    client = Oragon(engine="embedded")
    voice = client._voice_engine
    assert voice is not client._local_engine and voice is not client._speech_engine
    assert voice._speech and not voice._speech_only and voice._defer_default_model and voice._model is None
    assert client.voice._engine is voice
    client.close()  # nothing started
    async_client = AsyncOragon(engine="embedded")
    assert isinstance(async_client.voice, call_module.AsyncLocalVoiceClient)
    asyncio.run(async_client.aclose())


def test_naming_a_model_keeps_calls_on_the_one_engine(monkeypatch, tmp_path):
    from oragon import Oragon
    from oragon.local import engine as engine_module

    monkeypatch.setattr(engine_module, "_resolve_model", lambda model: str(tmp_path / f"{model}.gguf"))
    client = Oragon(engine="embedded", model="qwen2.5-0.5b")
    assert client._voice_engine is client._local_engine is client._speech_engine
    assert client.voice._engine is client._local_engine
