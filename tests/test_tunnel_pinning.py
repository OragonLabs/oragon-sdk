"""The tunnel helper is a pinned, checked download, never whatever is around.

It runs as the user with a network connection, so what runs must be exactly
the release that was checked: no "latest", no unchecked bytes made
executable, and no `cloudflared` picked up from PATH unless the user asked.
No network here: the download is a local stand-in.
"""

import hashlib
import io
import sys
import tarfile

import pytest

from oragon.local import tunnel


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tgz(member: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("cloudflared")
        info.size = len(member)
        archive.addfile(info, io.BytesIO(member))
    return buffer.getvalue()


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("ORAGON_CLOUDFLARED", raising=False)
    monkeypatch.delenv("ORAGON_TUNNEL", raising=False)
    return tmp_path


@pytest.fixture()
def serve(monkeypatch):
    """Answer the release URL with the given bytes; record what was asked."""
    asked = []

    def install(asset: str, payload: bytes):
        import urllib.request

        def fake_urlopen(url, timeout=None):
            asked.append(url)
            return io.BytesIO(payload)

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        monkeypatch.setattr(tunnel, "_asset", lambda: asset)
        return asked

    return install


def test_the_release_is_pinned_and_every_asset_has_a_checksum():
    assert "latest" not in tunnel._RELEASES
    assert tunnel._VERSION in tunnel._RELEASES
    for asset, (archive, inner) in tunnel._PINNED.items():
        assert len(archive) == 64 and int(archive, 16) >= 0, asset
        # A macOS archive is checked twice: the archive, then the program in it.
        assert (inner is not None) == asset.endswith(".tgz"), asset


def test_path_is_not_used_unless_asked(home, serve, monkeypatch):
    monkeypatch.setattr(tunnel.shutil, "which", lambda name: "/usr/bin/cloudflared")
    program = b"#!/bin/sh\nexit 0\n"
    monkeypatch.setitem(tunnel._PINNED, "cloudflared-linux-amd64", (_digest(program), None))
    asked = serve("cloudflared-linux-amd64", program)

    found = tunnel.ensure_cloudflared()

    assert str(found) != "/usr/bin/cloudflared"
    assert asked and asked[0].endswith(f"/download/{tunnel._VERSION}/cloudflared-linux-amd64")
    assert found.read_bytes() == program


def test_path_is_used_when_asked(home, monkeypatch):
    monkeypatch.setattr(tunnel.shutil, "which", lambda name: "/usr/bin/cloudflared")
    monkeypatch.setenv("ORAGON_CLOUDFLARED", "path")
    assert str(tunnel.ensure_cloudflared()) == "/usr/bin/cloudflared"


def test_a_named_helper_must_exist(home, monkeypatch):
    monkeypatch.setenv("ORAGON_CLOUDFLARED", str(home / "missing"))
    with pytest.raises(tunnel.TunnelError, match="not a file"):
        tunnel.ensure_cloudflared()


def test_a_download_that_does_not_match_is_never_made_runnable(home, serve, monkeypatch):
    monkeypatch.setitem(tunnel._PINNED, "cloudflared-linux-amd64", ("0" * 64, None))
    serve("cloudflared-linux-amd64", b"#!/bin/sh\necho tampered\n")

    with pytest.raises(tunnel.TunnelError, match="checksum"):
        tunnel.ensure_cloudflared()
    leftovers = list((home / "data").rglob("cloudflared*"))
    assert leftovers == []


@pytest.mark.skipif(sys.platform == "win32", reason="checks the unix execute bit")
def test_an_archive_is_checked_then_its_program_is_checked(home, serve, monkeypatch):
    program = b"#!/bin/sh\nexit 0\n"
    archive = _tgz(program)
    monkeypatch.setitem(
        tunnel._PINNED, "cloudflared-darwin-arm64.tgz", (_digest(archive), _digest(program))
    )
    serve("cloudflared-darwin-arm64.tgz", archive)

    found = tunnel.ensure_cloudflared()

    assert found.read_bytes() == program
    assert found.stat().st_mode & 0o100


def test_an_archive_whose_program_differs_is_refused(home, serve, monkeypatch):
    archive = _tgz(b"#!/bin/sh\necho tampered\n")
    monkeypatch.setitem(
        tunnel._PINNED, "cloudflared-darwin-arm64.tgz", (_digest(archive), "0" * 64)
    )
    serve("cloudflared-darwin-arm64.tgz", archive)

    with pytest.raises(tunnel.TunnelError, match="checksum"):
        tunnel.ensure_cloudflared()


def test_a_cached_helper_that_was_replaced_is_fetched_again(home, serve, monkeypatch):
    program = b"#!/bin/sh\nexit 0\n"
    monkeypatch.setitem(tunnel._PINNED, "cloudflared-linux-amd64", (_digest(program), None))
    asked = serve("cloudflared-linux-amd64", program)
    first = tunnel.ensure_cloudflared()
    first.write_bytes(b"#!/bin/sh\necho replaced\n")

    again = tunnel.ensure_cloudflared()

    assert again.read_bytes() == program
    assert len(asked) == 2


# --- the administrator's switch ---------------------------------------------


@pytest.mark.parametrize("value", ["0", "off", "False", "no"])
def test_the_switch_refuses_a_tunnel_before_anything_is_fetched(home, serve, monkeypatch, value):
    """ORAGON_TUNNEL=0, set for a fleet: no helper is fetched, none already on
    the machine is used, and a helper handed straight to open_tunnel is not
    started either."""
    monkeypatch.setenv("ORAGON_TUNNEL", value)
    monkeypatch.setenv("ORAGON_CLOUDFLARED", "path")
    asked = serve("cloudflared-linux-amd64", b"never fetched")
    with pytest.raises(tunnel.TunnelError, match="switched off"):
        tunnel.ensure_cloudflared()
    with pytest.raises(tunnel.TunnelError, match="switched off"):
        tunnel.open_tunnel(home / "cloudflared", 8080)
    assert asked == []
    assert not tunnel.tunnels_allowed()


@pytest.mark.parametrize("command", [["serve", "--tunnel"], ["try", "--tunnel"]])
def test_oragon_stops_with_the_reason_before_looking_for_an_engine(home, monkeypatch, caplog, command):
    from oragon import __main__ as cli
    from oragon import _messages

    monkeypatch.setenv("ORAGON_TUNNEL", "0")
    monkeypatch.setattr(_messages, "start", lambda: None)
    monkeypatch.setattr(sys, "argv", ["oragon", *command])
    with caplog.at_level("ERROR"):
        assert cli.main() == 1
    assert "switched off" in caplog.text and "engine" not in caplog.text
