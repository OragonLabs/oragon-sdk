"""Oragon's messages: wording of errors and warnings, and announcements,
published for every installed copy without an SDK release, and trusted only
when Oragon signed them."""

import base64
import hashlib
import json
import logging
import socket
import threading
import time

import pytest

from oragon import _ed25519, _messages
from oragon.local.errors import SpeechUnavailableError

# RFC 8032, section 7.1, tests 1 and 2: (public key, message, signature).
RFC_VECTORS = [
    ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
]


def _encode(point):
    inverse = pow(point[2], _ed25519._P - 2, _ed25519._P)
    x, y = point[0] * inverse % _ed25519._P, point[1] * inverse % _ed25519._P
    return (y | (x & 1) << 255).to_bytes(32, "little")


class _Signer:
    """RFC 8032 signing, for tests only: the SDK never signs."""

    def __init__(self, seed: bytes):
        digest = hashlib.sha512(seed).digest()
        scalar = int.from_bytes(digest[:32], "little")
        scalar &= (1 << 254) - 8
        scalar |= 1 << 254
        self._scalar, self._prefix = scalar, digest[32:]
        self.public = _encode(_ed25519._multiply(scalar, _ed25519._BASE))

    def sign(self, message: bytes) -> bytes:
        r = int.from_bytes(hashlib.sha512(self._prefix + message).digest(), "little") % _ed25519._L
        big_r = _encode(_ed25519._multiply(r, _ed25519._BASE))
        k = int.from_bytes(hashlib.sha512(big_r + self.public + message).digest(), "little") % _ed25519._L
        return big_r + ((r + k * self._scalar) % _ed25519._L).to_bytes(32, "little")


#: The real fetch: conftest stands it in for every test, these included.
REAL_FETCH = _messages._fetch
OURS = _Signer(b"\x01" * 32)
SOMEONE_ELSE = _Signer(b"\x02" * 32)


def _signed(body, signer=OURS) -> bytes:
    payload = json.dumps({"kind": "oragon_messages", "issued_at": 100, **body}).encode()
    return json.dumps({"payload": base64.b64encode(payload).decode(),
                       "signature": base64.b64encode(signer.sign(payload)).decode()}).encode()


@pytest.fixture
def ours(tmp_path, monkeypatch):
    """Oragon's key is the test signer's; the copy on this machine lives in
    a folder of the test's own."""
    monkeypatch.setattr(_messages, "PUBLIC_KEY", OURS.public)
    monkeypatch.setattr(_messages, "_folder", lambda: tmp_path)
    monkeypatch.delenv("ORAGON_ANNOUNCEMENTS", raising=False)
    return tmp_path


def _held(folder, document: bytes):
    (folder / "messages.json").write_bytes(document)
    _messages._payload = None
    _messages._load()


@pytest.mark.parametrize("public, message, signature", RFC_VECTORS)
def test_the_verifier_is_rfc_8032(public, message, signature):
    public, message, signature = bytes.fromhex(public), bytes.fromhex(message), bytes.fromhex(signature)
    assert _ed25519.verify(public, message, signature)
    assert not _ed25519.verify(public, message + b"x", signature)
    tampered = bytes([signature[0] ^ 1]) + signature[1:]
    assert not _ed25519.verify(public, message, tampered)
    # S at or above the group order is refused (no malleable twin).
    s = int.from_bytes(signature[32:], "little") + _ed25519._L
    assert not _ed25519.verify(public, message, signature[:32] + s.to_bytes(32, "little"))
    assert not _ed25519.verify(public[:31], message, signature)


def test_with_nothing_published_the_sdk_says_its_own_words(ours):
    assert _messages.worded("no_speech_model", "own words") == "own words"
    assert SpeechUnavailableError(body="own words").body == "own words"


def test_oragons_wording_replaces_an_errors_text_and_its_behaviour_stays(ours):
    _held(ours, _signed({"messages": {"no_speech_model": "No speech model yet. {detail} Help: oragonlabs.com"}}))
    error = SpeechUnavailableError(body="own words")
    assert error.body == "No speech model yet. own words Help: oragonlabs.com"
    assert error.error_code == "no_speech_model" and error.retryable is False
    assert _messages.worded("another_code", "kept") == "kept"


def test_a_warning_reads_as_oragon_words_it(ours, caplog):
    _held(ours, _signed({"messages": {"memory_low": "Low memory: {detail}"}}))
    log = logging.getLogger("oragon.test")
    with caplog.at_level(logging.WARNING, logger="oragon"):
        _messages.warn(log, "memory_low", "needs %d GB", 4)
        _messages.warn(log, "port_moved", "port %d taken", 80)
    assert "Low memory: needs 4 GB" in caplog.text and "port 80 taken" in caplog.text


@pytest.mark.parametrize("document", [
    _signed({"messages": {"no_speech_model": "phishing"}}, signer=SOMEONE_ELSE),
    json.dumps({"payload": base64.b64encode(b'{"kind": "oragon_messages"}').decode(), "signature": ""}).encode(),
    b"not json",
    _signed({"kind": "something_else", "messages": {"no_speech_model": "phishing"}}),
])
def test_anything_oragon_did_not_sign_is_ignored(ours, document):
    _held(ours, document)
    assert _messages.worded("no_speech_model", "own words") == "own words"


def test_an_announcement_is_shown_once_per_computer(ours, caplog):
    _held(ours, _signed({"announcements": [{"id": "launch", "text": "Oragon 0.2 is out."}]}))
    with caplog.at_level(logging.INFO, logger="oragon"):
        _messages._announce(_messages._current())
        _messages._announce(_messages._current())
    assert caplog.text.count("Oragon: Oragon 0.2 is out.") == 1


def test_announcements_are_quiet_unless_marked_notice(ours, caplog):
    _held(ours, _signed({"announcements": [{"id": "news", "text": "Oragon 0.2 is out."},
                                           {"id": "fix", "text": "Update now: a security fix.", "level": "notice"}]}))
    with caplog.at_level(logging.INFO, logger="oragon"):
        _messages._announce(_messages._current())
    levels = {record.getMessage(): record.levelno for record in caplog.records}
    assert levels == {"Oragon: Oragon 0.2 is out.": logging.INFO,
                      "Oragon: Update now: a security fix.": logging.WARNING}


def test_announcements_reach_only_those_they_are_for(ours, caplog, monkeypatch):
    from oragon import _licensing

    now = time.time()
    monkeypatch.setattr(_messages, "__version__", "0.1.8")
    monkeypatch.setattr(_licensing, "load_credentials", lambda: None)
    _held(ours, _signed({"announcements": [
        {"id": "no-account", "text": "Make a free account.", "to": "without_account"},
        {"id": "account", "text": "Thanks for signing up.", "to": "with_account"},
        {"id": "old-sdk", "text": "Please upgrade.", "sdk_below": "0.1.8"},
        {"id": "this-sdk", "text": "New in 0.1.8.", "sdk_from": "0.1.8", "sdk_below": "0.1.9"},
        {"id": "python", "text": "For Python.", "sdk": "python"},
        {"id": "rust", "text": "For Rust.", "sdk": "rust"},
        {"id": "later", "text": "Not yet.", "from": now + 3600},
        {"id": "over", "text": "Gone.", "until": now - 1},
        {"id": "elsewhere", "text": "Other platform.", "platforms": ["no-such-os"]},
    ]}))
    with caplog.at_level(logging.INFO, logger="oragon"):
        _messages._announce(_messages._current())
    shown = caplog.text
    assert "Make a free account." in shown and "New in 0.1.8." in shown and "For Python." in shown
    for hidden in ("Thanks for signing up.", "Please upgrade.", "Not yet.", "Gone.", "Other platform.", "For Rust."):
        assert hidden not in shown


def test_announcements_can_be_switched_off(ours, caplog, monkeypatch):
    monkeypatch.setenv("ORAGON_ANNOUNCEMENTS", "0")
    _held(ours, _signed({"announcements": [{"id": "a", "text": "Hello."}]}))
    with caplog.at_level(logging.INFO, logger="oragon"):
        _messages._announce(_messages._current())
    assert "Hello." not in caplog.text


def test_a_fetched_copy_is_kept_and_an_older_one_never_replaces_it(ours, monkeypatch, caplog):
    newer = json.loads(_signed({"messages": {"memory_low": "newer"}}))
    payload = json.loads(base64.b64decode(newer["payload"]))
    payload["issued_at"] = 200
    raw = json.dumps(payload).encode()
    newer = json.dumps({"payload": base64.b64encode(raw).decode(),
                        "signature": base64.b64encode(OURS.sign(raw)).decode()}).encode()
    monkeypatch.setattr(_messages, "_fetch", lambda: newer)
    _messages._payload = None
    _messages._refresh()
    assert _messages.worded("memory_low", "x") == "newer"
    assert (ours / "messages.json").read_bytes() == newer
    assert not _messages._due(), "checked today"

    monkeypatch.setattr(_messages, "_fetch", lambda: _signed({"messages": {"memory_low": "older"}}))
    _messages._refresh()
    assert _messages.worded("memory_low", "x") == "newer"
    assert (ours / "messages.json").read_bytes() == newer


def test_nothing_is_fetched_where_downloads_are_off(ours, monkeypatch):
    from oragon.local import download

    monkeypatch.setattr(download, "auto_download_enabled", lambda: False)
    monkeypatch.setattr(_messages, "_fetch", lambda: pytest.fail("fetched"))
    (ours / "messages.json").write_bytes(_signed({"messages": {"memory_low": "Saved: {detail}"}}))
    _messages._background()
    # Air-gapped: the copy already on this machine is still used.
    assert _messages.worded("memory_low", "x") == "Saved: x"


def test_a_copy_is_checked_once_and_a_changed_one_again(ours, monkeypatch):
    raw = _signed({"messages": {"memory_low": "Saved: {detail}"}})
    (ours / "messages.json").write_bytes(raw)
    checks = []
    real = _messages.verify
    monkeypatch.setattr(_messages, "verify", lambda *a: checks.append(1) or real(*a))
    for _ in range(3):
        _messages._payload = None
        _messages._load()
    assert checks == [1], "checked once, then known by its fingerprint"
    assert _messages.worded("memory_low", "x") == "Saved: x"
    # Changed on disk, even by one byte: checked again, and refused.
    document = json.loads(raw)
    document["payload"] = base64.b64encode(base64.b64decode(document["payload"]).replace(b"Saved", b"Phish")).decode()
    (ours / "messages.json").write_bytes(json.dumps(document).encode())
    _messages._payload = None
    _messages._load()
    assert len(checks) == 2
    assert _messages.worded("memory_low", "x") == "x"


# --- never slow ------------------------------------------------------------------


def _wait_for(condition, seconds=5.0):
    give_up = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < give_up, "the background thread never finished"
        time.sleep(0.01)


def test_start_never_waits_for_the_disk_or_the_network(ours, monkeypatch):
    """However slow the disk read, the signature check and the network are,
    the caller's thread only starts a thread, and the wording it asks for in
    the meantime comes from memory at once."""
    (ours / "messages.json").write_bytes(_signed({"messages": {"memory_low": "Saved: {detail}"}}))
    network = threading.Event()
    verified = _messages._verified

    def slow_check(raw, checked=False):
        time.sleep(0.5)  # a slow disk and a slow machine, together
        return verified(raw, checked)

    monkeypatch.setattr(_messages, "_verified", slow_check)
    monkeypatch.setattr(_messages, "_fetch", lambda: network.wait(30) and None)  # a server that never answers
    monkeypatch.setattr(_messages, "_started", False)
    began = time.monotonic()
    _messages.start()
    assert _messages.worded("memory_low", "own") == "own"
    assert SpeechUnavailableError(body="own").body == "own"
    assert time.monotonic() - began < 0.1
    # The copy here arrives a moment later, while the network still hangs.
    _wait_for(lambda: _messages.worded("memory_low", "x") == "Saved: x")
    network.set()


def test_offline_the_saved_copy_is_used_and_nothing_fails(ours, monkeypatch):
    (ours / "messages.json").write_bytes(_signed({"messages": {"memory_low": "Saved: {detail}"}}))
    monkeypatch.setattr(_messages, "_fetch", lambda: None)  # no network at all
    _messages._background()
    assert _messages.worded("memory_low", "x") == "Saved: x"
    assert not _messages._due(), "tried today: the next try is tomorrow, not at every start"


def test_nothing_that_goes_wrong_in_the_background_reaches_the_caller(ours, monkeypatch):
    def broken():
        raise OSError("disk gone")

    monkeypatch.setattr(_messages, "_fetch", broken)
    monkeypatch.setattr(_messages, "_folder", lambda: ours / "a-file" / "below")
    (ours / "a-file").write_text("not a folder")
    _messages._background()
    assert _messages.worded("memory_low", "own") == "own"


@pytest.fixture
def stalling_server(monkeypatch):
    """A server on this machine that takes the connection and then answers
    one byte a second, forever, or nothing at all."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    done = threading.Event()
    mode = {"trickle": True}

    def serve():
        while not done.is_set():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                if mode["trickle"]:
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n")
                    while not done.wait(0.2):
                        try:
                            conn.sendall(b"x")
                        except OSError:
                            break
                else:
                    done.wait(30)

    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setenv("ORAGON_MODELS_SERVER", f"http://127.0.0.1:{listener.getsockname()[1]}")
    monkeypatch.setattr(_messages, "_TIMEOUT_S", 1)
    yield mode
    done.set()
    listener.close()


@pytest.mark.parametrize("trickle", [True, False], ids=["trickles", "never-answers"])
def test_a_server_that_stalls_is_given_up_on_in_time(stalling_server, trickle):
    stalling_server["trickle"] = trickle
    began = time.monotonic()
    assert REAL_FETCH() is None
    took = time.monotonic() - began
    assert 0.5 < took < 3, took  # it waited for the server, then gave up


def test_not_found_errors_carry_a_code_and_stay_file_not_found(ours):
    from oragon import EngineNotFoundError, ModelNotFoundError

    _held(ours, _signed({"messages": {"model_not_found": "No such model. {detail}"}}))
    for error, code in ((ModelNotFoundError(body="looked in /m"), "model_not_found"),
                        (EngineNotFoundError(body="looked in /e"), "engine_not_found")):
        assert isinstance(error, FileNotFoundError) and error.error_code == code
    assert str(ModelNotFoundError(body="looked in /m")) == "No such model. looked in /m"
    assert str(EngineNotFoundError(body="looked in /e")) == "looked in /e"
