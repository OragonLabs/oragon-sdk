from .._core.api_error import ApiError
from ..types.error_response import ErrorResponse


class UnauthorizedError(ApiError):
    def __init__(self, body: ErrorResponse):
        super().__init__(status_code=401, body=body)
