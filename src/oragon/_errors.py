import requests
from requests.exceptions import HTTPError


class LLMError(Exception):
    def __init__(
        self,
        message=None,
    ):
        super().__init__(message)


class CustomResponse(requests.models.Response):
    """A response that reports only its status code when it fails.

    `raise_for_status` on a real response quotes the reason phrase and url
    back into the message, and both can carry request data. This one is given
    nothing but the status code, so the error it raises has nothing to leak
    -- which is the whole reason the adapter copies the status across instead
    of calling the real response's own method.
    """

    def raise_for_status(self):
        """Raises :class:`HTTPError`, if one occurred."""

        http_error_msg = ""

        if 400 <= self.status_code < 500:
            http_error_msg = f"{self.status_code} Client Error"

        elif 500 <= self.status_code < 600:
            http_error_msg = f"{self.status_code} Server Error"

        if http_error_msg:
            raise HTTPError(http_error_msg, response=self)


class OragonChatError(LLMError):
    pass


class ModelNotFound(LLMError):
    """The model name is not one this server can serve"""


class APIError(LLMError):
    """There is an internal error in the Oragon API"""


class AuthenticationError(LLMError):
    """The Oragon API key is invalid"""


class RateLimitError(LLMError):
    """The QPS of requests to the API is too high"""


class UserError(LLMError):
    """The user has made an invalid request"""


class APIUnprocessableContentError(LLMError):
    """Invalid request format. Consider upgrading oragon library version"""


class UnavailableResourceError(LLMError):
    """Model is still downloading"""


class ServerTimeoutError(LLMError):
    """The server did not answer in time"""
