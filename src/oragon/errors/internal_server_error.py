from .._core.api_error import ApiError
from ..types.error_response import ErrorResponse


class InternalServerError(ApiError):
    def __init__(self, body: ErrorResponse):
        super().__init__(status_code=500, body=body)
