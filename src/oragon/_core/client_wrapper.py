import typing
import httpx
from .._version import __version__
from .http_client import AsyncHttpClient, HttpClient

class BaseClientWrapper:
    def __init__(
        self,
        *,
        # authorization: typing.Optional[str] = None,
        api_key: typing.Union[str, typing.Callable[[], str]],
        base_url: str,
        timeout: typing.Optional[float] = None,
    ):
        # self._authorization = authorization
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout

    def get_headers(self) -> typing.Dict[str, str]:
        headers: typing.Dict[str, str] = {
            "X-Client-Language": "Python",
            "X-Client-SDK-Name": "oragon",
            # From the package, not a literal, so it cannot drift: this
            # header is how the server knows which SDK it talks to.
            "X-Client-SDK-Version": __version__,
        }
        # The server authenticates with `api-key`, not a bearer Authorization
        # header.
        headers["api-key"] = self._get_api_key()
        return headers

    def _get_api_key(self) -> str:
        if isinstance(self._api_key, str):
            return self._api_key
        else:
            return self._api_key()

    def get_base_url(self) -> str:
        return self._base_url #or "http://default-base-url"

    def get_timeout(self) -> typing.Optional[float]:
        return self._timeout


class SyncClientWrapper(BaseClientWrapper):
    def __init__(
        self,
        *,
        # authorization: typing.Optional[str] = None,
        api_key: typing.Union[str, typing.Callable[[], str]],
        base_url: str,
        timeout: typing.Optional[float] = None,
        httpx_client: httpx.Client,
    ):
        super().__init__(
            # authorization=authorization,
            api_key=api_key, base_url=base_url, timeout=timeout
        )
        self.httpx_client = HttpClient(httpx_client=httpx_client)

class AsyncClientWrapper(BaseClientWrapper):
    def __init__(
        self,
        *,
        # authorization: typing.Optional[str] = None,
        api_key: typing.Union[str, typing.Callable[[], str]],
        base_url: str,
        timeout: typing.Optional[float] = None,
        httpx_client: httpx.AsyncClient,
    ):
        super().__init__(
            # authorization=authorization,
            api_key=api_key, base_url=base_url, timeout=timeout
        )
        self.httpx_client = AsyncHttpClient(httpx_client=httpx_client)
