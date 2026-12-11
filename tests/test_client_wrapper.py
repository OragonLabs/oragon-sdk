import httpx
import pathlib
import sys

current_dir = pathlib.Path(__file__)
previous_dir = current_dir.parent.parent

sys.path.append(str(previous_dir))
from oragon._core.client_wrapper import SyncClientWrapper, BaseClientWrapper, AsyncClientWrapper

def test_base_client_wrapper_init():
    api_key = "test_api_key"
    base_url = "https://exampleserver.com"
    timeout = 10.0

    client_wrapper = BaseClientWrapper(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )

    assert client_wrapper._api_key == api_key
    assert client_wrapper._base_url == base_url
    assert client_wrapper._timeout == timeout

def test_base_client_wrapper_get_headers():
    api_key = "test_api_key"
    base_url = "https://exampleserver.com"

    client_wrapper = BaseClientWrapper(
        api_key=api_key,
        base_url=base_url,
    )

    headers = client_wrapper.get_headers()

    from oragon import __version__

    assert headers["X-Client-Language"] == "Python"
    assert headers["X-Client-SDK-Name"] == "oragon"
    # Tracks the package version rather than a literal, so a release bump
    # cannot silently leave the header behind.
    assert headers["X-Client-SDK-Version"] == __version__
    # The server authenticates with `api-key`; a bearer Authorization header
    # is the scheme this SDK moved away from and must not quietly return.
    assert headers["api-key"] == api_key
    assert "Authorization" not in headers

def test_base_client_wrapper_get_api_key():
    api_key_str = "test_api_key_str"

    def api_key_func():
        return "test_api_key_func"

    client_wrapper_str = BaseClientWrapper(
        api_key=api_key_str,
        base_url="https://exampleserver.com",
    )
    client_wrapper_func = BaseClientWrapper(
        api_key=api_key_func,
        base_url="https://exampleserver.com",
    )

    assert client_wrapper_str._get_api_key() == api_key_str
    assert client_wrapper_func._get_api_key() == api_key_func()

def test_sync_client_wrapper_init():
    api_key = "test_api_key"
    base_url = "https://exampleserver.com"
    timeout = 10.0
    httpx_client = httpx.Client()

    client_wrapper = SyncClientWrapper(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        httpx_client=httpx_client,
    )

    assert client_wrapper._api_key == api_key
    assert client_wrapper._base_url == base_url
    assert client_wrapper._timeout == timeout
    assert client_wrapper.httpx_client.httpx_client == httpx_client

def test_async_client_wrapper_init():
    api_key = "test_api_key"
    base_url = "https://exampleserver.com"
    timeout = 10.0
    httpx_client = httpx.AsyncClient()

    client_wrapper = AsyncClientWrapper(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        httpx_client=httpx_client,
    )

    assert client_wrapper._api_key == api_key
    assert client_wrapper._base_url == base_url
    assert client_wrapper._timeout == timeout
    assert client_wrapper.httpx_client.httpx_client == httpx_client
