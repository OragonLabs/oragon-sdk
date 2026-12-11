from .._core.api_error import ApiError
from ..types.error_response import ErrorResponse

class ForbiddenError(ApiError):
    def __init__(self, body: ErrorResponse):
        super().__init__(status_code=403, body=body)
