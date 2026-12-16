"""Text to speech: `client.audio.speak()` on any server with `/v1/audio/speech`.

Every test talks to `fake_openai_server.FakeServer`, so what is checked is
the SDK's half: what it asks the server for, how the audio comes back (whole
samples, the right rate, WAV saved as WAV), the typed errors, and that the
engine clients keep the same call shape. No model, no engine.
"""

from __future__ import annotations

import asyncio
import json
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import SPEECH_SAMPLES, FakeServer, wav_bytes  # noqa: E402

from oragon import AsyncOragon, Oragon, Speech, SpeechOutUnavailableError  # noqa: E402
from oragon.local.audio import AsyncLocalAudioClient, LocalAudioClient  # noqa: E402
from oragon.local.errors import (  # noqa: E402
    _BY_CODE,
    AudioError,
    EngineBusyError,
    FeatureUnsupportedError,
    MalformedRequestError,
    ModelNotFoundError,
    error_for,
)
from oragon.remote.audio import _WavReader  # noqa: E402
from oragon.runtimes import FEATURES, _profiles, identify  # noqa: E402


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def kokoro():
    fake = FakeServer(flavor="kokoro", models=["tts-1", "tts-1-hd", "kokoro"], speech=True)
    yield fake
    fake.close()


@pytest.fixture
def generic():
    fake = FakeServer(models=["llama-3", "whisper-small", "my-tts"], speech=True, speech_rate=22050)
    yield fake
    fake.close()


def _speech_requests(fake):
    return [r["body"] for r in fake.requests if r["path"].endswith("/audio/speech")]


def test_kokoro_fastapi_is_recognised_and_speaks():
    assert "speech_out" in FEATURES
    fake = FakeServer(flavor="kokoro", models=["tts-1", "kokoro"])
    try:
        server = identify(fake.root)
        assert server.runtime == "kokoro-fastapi"
        assert server.profile.supports("speech_out") is True
        assert server.profile.supports("chat") is False
        assert 8880 in server.profile.ports and server.profile.speech_format == "pcm"
    finally:
        fake.close()


def test_profiles_say_who_speaks():
    known = _profiles.profiles()
    assert known["openai"].supports("speech_out") is True
    assert known["localai"].supports("speech_out") is True
    assert known["generic"].supports("speech_out") is None
    assert known["ollama"].supports("speech_out") is None
    assert known["openai"].speech_format == "pcm" and known["generic"].speech_format == "wav"


def test_speak_returns_pcm_at_24_khz_from_a_pcm_server(kokoro):
    client = Oragon(base_url=kokoro.root)
    speech = client.audio.speak("Hello there", voice="af_heart", speed=1.2)
    assert isinstance(speech, Speech)
    assert speech.audio == SPEECH_SAMPLES
    assert (speech.sample_rate, speech.format, speech.voice) == (24000, "pcm", "af_heart")
    assert speech.duration == pytest.approx(8 / 24000)
    sent = _speech_requests(kokoro)[-1]
    # The Kokoro model is picked from the list, before the OpenAI-style names.
    assert sent == {"model": "kokoro", "input": "Hello there", "response_format": "pcm",
                    "voice": "af_heart", "speed": 1.2}


def test_the_server_picks_its_own_voice_when_none_is_given(kokoro):
    speech = Oragon(base_url=kokoro.root).audio.speak("Hi", model="tts-1")
    sent = _speech_requests(kokoro)[-1]
    assert "voice" not in sent and "speed" not in sent and sent["model"] == "tts-1"
    assert speech.voice is None


def test_a_server_not_known_to_send_pcm_is_asked_for_wav_and_its_header_read(generic):
    speech = Oragon(base_url=generic.root).audio.speak("Hi")
    sent = _speech_requests(generic)[-1]
    assert sent["response_format"] == "wav" and sent["model"] == "my-tts"
    # Samples only, at the rate the WAV header gives: nothing resampled.
    assert speech.audio == SPEECH_SAMPLES
    assert (speech.sample_rate, speech.format) == (22050, "pcm")


def test_streaming_hands_over_whole_samples_then_the_speech(generic, kokoro):
    for fake in (generic, kokoro):
        pieces = list(Oragon(base_url=fake.root).audio.speak_stream("Hello"))
        assert isinstance(pieces[-1], Speech)
        chunks = pieces[:-1]
        assert chunks and all(isinstance(c, bytes) and len(c) % 2 == 0 for c in chunks)
        assert b"".join(chunks) == SPEECH_SAMPLES == pieces[-1].audio


def test_other_formats_are_the_servers_file_as_it_is(kokoro):
    client = Oragon(base_url=kokoro.root)
    mp3 = client.audio.speak("Hi", format="mp3")
    assert mp3.audio == b"ID3-not-really-mp3" and mp3.sample_rate is None and mp3.duration is None
    wav = client.audio.speak("Hi", format="wav")
    assert wav.format == "wav" and wav.sample_rate == 24000 and wav.audio[:4] == b"RIFF"
    assert _speech_requests(kokoro)[-1]["response_format"] == "wav"
    with pytest.raises(ValueError):
        mp3.to_wav()


def test_save_writes_pcm_as_a_wav_file(kokoro, tmp_path):
    speech = Oragon(base_url=kokoro.root).audio.speak("Hi")
    path = speech.save(tmp_path / "hi.wav")
    with wave.open(str(path), "rb") as reader:
        assert (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) == (1, 2, 24000)
        assert reader.readframes(reader.getnframes()) == SPEECH_SAMPLES
    assert speech.to_wav() == path.read_bytes()


def test_voices_where_the_server_lists_them(kokoro, generic):
    assert Oragon(base_url=kokoro.root).audio.voices() == ["af_heart", "am_adam"]
    with pytest.raises(FeatureUnsupportedError) as caught:
        Oragon(base_url=generic.root).audio.voices()
    assert "does not list its voices" in str(caught.value)


def test_no_speech_model_in_the_list_is_a_clear_error():
    fake = FakeServer(models=["llama-3", "whisper-small"], speech=True)
    try:
        with pytest.raises(ModelNotFoundError) as caught:
            Oragon(base_url=fake.root).audio.speak("Hi")
        assert "no text-to-speech model" in str(caught.value) and "model=" in str(caught.value)
        assert _speech_requests(fake) == []
    finally:
        fake.close()


def test_a_listed_model_without_the_route_is_unsupported_not_missing():
    fake = FakeServer(models=["my-tts"])  # no /v1/audio/speech
    try:
        with pytest.raises(FeatureUnsupportedError) as caught:
            Oragon(base_url=fake.root).audio.speak("Hi")
        assert "text-to-speech route" in str(caught.value)
    finally:
        fake.close()


def test_a_profile_without_speech_out_refuses_before_sending(tmp_path, monkeypatch, generic):
    folder = tmp_path / "profiles"
    folder.mkdir()
    (folder / "generic.json").write_text(json.dumps({"id": "generic", "name": "Silent", "features": {"speech_out": False}}))
    monkeypatch.setenv("ORAGON_RUNTIME_PROFILES", str(folder))
    _profiles._reset_for_tests()
    client = Oragon(base_url=generic.root)
    with pytest.raises(FeatureUnsupportedError):
        client.audio.speak("Hi")
    with pytest.raises(FeatureUnsupportedError):
        client.audio.speak_stream("Hi")  # refused at the call, not at the first piece
    assert _speech_requests(generic) == []


def test_empty_text_is_refused_before_sending(kokoro):
    with pytest.raises(MalformedRequestError):
        Oragon(base_url=kokoro.root).audio.speak("   ")
    assert _speech_requests(kokoro) == []


def test_a_busy_server_is_retried(kokoro):
    kokoro.fail(503, {"error": "busy"}, {"Retry-After": "0"})
    speech = Oragon(base_url=kokoro.root).audio.speak("Hi")
    assert speech.audio == SPEECH_SAMPLES and len(_speech_requests(kokoro)) == 2


def test_a_busy_server_that_stays_busy_is_a_typed_error(kokoro):
    for _ in range(4):
        kokoro.fail(503, {"error": "busy"}, {"Retry-After": "0"})
    with pytest.raises(EngineBusyError):
        Oragon(base_url=kokoro.root).audio.speak("Hi")


def test_async_speaks_off_the_event_loop(kokoro):
    async def run():
        client = AsyncOragon(base_url=kokoro.root)
        speech = await client.audio.speak("Hi")
        stream = await client.audio.speak_stream("Hi")
        pieces = [piece async for piece in stream]
        voices = await client.audio.voices()
        return speech, pieces, voices

    speech, pieces, voices = asyncio.run(run())
    assert speech.audio == SPEECH_SAMPLES
    assert isinstance(pieces[-1], Speech) and b"".join(pieces[:-1]) == SPEECH_SAMPLES
    assert voices == ["af_heart", "am_adam"]


class _EngineBeforeSpeech:
    """An engine from before text to speech: its greeting has no `tts`."""

    _tcp = None

    def features(self):
        return frozenset({"speech"})


def test_an_engine_older_than_text_to_speech_gives_a_typed_error():
    # The engine's own text to speech is tests/test_tts_sdk.py; an engine
    # that predates it fails closed with this error, before sending anything.
    assert _BY_CODE["tts_unavailable"] is SpeechOutUnavailableError
    assert isinstance(error_for("tts_unavailable", "x"), SpeechOutUnavailableError)
    assert issubclass(SpeechOutUnavailableError, FeatureUnsupportedError)
    audio = LocalAudioClient(engine=_EngineBeforeSpeech())  # type: ignore[arg-type]
    for call in (lambda: audio.speak("Hi", voice="af_heart", speed=1.0),
                 lambda: audio.speak_stream("Hi"), audio.voices):
        with pytest.raises(SpeechOutUnavailableError) as caught:
            call()
        message = str(caught.value)
        assert "older than" in message and "base_url=" in message
        assert caught.value.retryable is False

    async def run():
        wrapped = AsyncLocalAudioClient(audio, executor=None)  # type: ignore[arg-type]
        with pytest.raises(SpeechOutUnavailableError):
            await wrapped.speak("Hi")
        with pytest.raises(SpeechOutUnavailableError):
            await wrapped.speak_stream("Hi")

    asyncio.run(run())


def test_the_same_signature_on_every_backend():
    import inspect

    from oragon.remote.audio import RemoteAudioClient

    for name in ("speak", "speak_stream"):
        remote = inspect.signature(getattr(RemoteAudioClient, name))
        local = inspect.signature(getattr(LocalAudioClient, name))
        aio = inspect.signature(getattr(AsyncLocalAudioClient, name))
        assert list(remote.parameters) == list(local.parameters) == list(aio.parameters)
        assert remote.parameters["format"].default == local.parameters["format"].default == "pcm"


def test_wav_reader_takes_the_header_in_any_pieces():
    data = wav_bytes(SPEECH_SAMPLES, 16000)
    for size in (1, 3, 7, 44, 100):
        reader = _WavReader()
        out = b"".join(reader.feed(data[at:at + size]) for at in range(0, len(data), size))
        assert out == SPEECH_SAMPLES and reader.sample_rate == 16000
    assert _WavReader.rate_of(data[:44]) == 16000
    # Stereo is no 16-bit mono PCM: refused for "pcm", its rate still read for "wav".
    stereo = bytearray(data)
    stereo[22:24] = (2).to_bytes(2, "little")
    with pytest.raises(AudioError):
        _WavReader().feed(bytes(stereo))
    assert _WavReader.rate_of(bytes(stereo)) == 16000
    assert _WavReader.rate_of(b"not a wav file") is None
