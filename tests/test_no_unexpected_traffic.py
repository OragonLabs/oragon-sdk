"""Nothing leaves the machine that docs/your-data.md does not list.

Every outbound connection and name lookup that is not to this machine is
refused and recorded, then the SDK is given every chance to go online:

- with the air-gap switch (`ORAGON_AUTO_DOWNLOAD=0`), nothing it would do
  on its own reaches the network: no engine or model download, no model
  list, no update check, no messages read;
- with a server of your own (`base_url=`), it talks to that server and to
  nothing else.

No engine and no network are needed: it runs in the public repository too.
"""

import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai_server import FakeServer  # noqa: E402

from oragon import Oragon, _messages, user  # noqa: E402
from oragon.config import config  # noqa: E402
from oragon.local import download, engine  # noqa: E402

#: The real messages fetch: the suite's conftest stands it in for every test.
REAL_FETCH = _messages._fetch

_THIS_MACHINE = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture
def outbound(monkeypatch):
    """Refuse and record every connection and lookup beyond this machine."""
    tried = []
    real_connect, real_lookup = socket.socket.connect, socket.getaddrinfo

    def connect(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in _THIS_MACHINE:
            tried.append(f"connect {host}")
            raise OSError("an outbound connection, refused by the test")
        return real_connect(sock, address)

    def lookup(host, *args, **kwargs):
        if host is not None and host not in _THIS_MACHINE:
            tried.append(f"lookup {host}")
            raise socket.gaierror("a name lookup, refused by the test")
        return real_lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    return tried


def test_with_the_air_gap_switch_the_sdk_goes_nowhere_on_its_own(outbound, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "auto_download", "0")
    monkeypatch.delenv("ORAGON_SPEECH_MODEL", raising=False)
    # A machine with Oragon's speech model installed and nothing read yet.
    (tmp_path / "oragon-speech-english-v2").mkdir()
    monkeypatch.setattr(download, "model_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(download, "_catalogue", None)
    monkeypatch.setattr(download, "_catalogue_failed_at", float("-inf"))
    monkeypatch.setattr(download, "_REFRESHED", set())
    monkeypatch.setattr(_messages, "_folder", lambda: tmp_path)
    monkeypatch.setattr(_messages, "_fetch", REAL_FETCH)

    assert engine._fetch_engine() is None, "no engine download"
    assert download.maybe_download("qwen2.5-0.5b") is None, "no model download"
    download.oragon_models()
    download.catalogue()
    assert download.refresh_speech_model("oragon-speech-english-v2") is None, "no update check"
    _messages._background()

    assert outbound == []


def test_with_your_own_server_only_that_server_is_contacted(outbound):
    server = FakeServer(flavor="ollama", models=["qwen2.5:1.5b"])
    try:
        server.reply("blue")
        client = Oragon(base_url=server.root)
        reply = client.chat.generate(messages=[user("Name one color.")])
        assert reply.choices[0].message.content == "blue"
    finally:
        server.close()
    assert outbound == []
