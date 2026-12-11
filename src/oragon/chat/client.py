import functools
import httpx
import time
import typing
import uuid
import urllib.parse

from .. import _decide, _observability
from ..schema.chatresponse import ChatCompletionResponse
from ..types.model import Model
from ..types.settings import Settings
from ..schema.message import MessageRequest
from .._core.client_wrapper import AsyncClientWrapper, SyncClientWrapper
from .._core.api_error import ApiError
from .._core.request_options import RequestOptions
from ..errors.bad_request_error import BadRequestError
from ..errors.forbidden_error import ForbiddenError
from ..errors.internal_server_error import InternalServerError
from ..errors.not_found_error import NotFoundError
from ..errors.unauthorized_error import UnauthorizedError
from ..errors.unprocessable_entity_error import UnprocessableEntityError

# this is used as the default value for optional parameters
OMIT = typing.cast(typing.Any, ...)

def _record_hosted(
    session: str,
    model: typing.Any,
    started: float,
    response: typing.Optional[ChatCompletionResponse],
    error_code: typing.Optional[str] = None,
) -> None:
    """One hosted request into the local observability store.

    Local-only, like every row: the store never leaves the machine, the
    hosted API is just another engine kind in it.
    """
    usage = response.usage if response is not None else None
    finish = None
    if response is not None and response.choices:
        finish = response.choices[0].finish_reason
    _observability.record_request(
        request_id=response.id if response is not None else f"hosted-{uuid.uuid4().hex}",
        engine="hosted",
        model=str(model),
        prompt_tokens=usage.get("prompt_tokens") if usage else None,
        completion_tokens=usage.get("completion_tokens") if usage else None,
        ttft_ms=None,
        total_ms=(time.monotonic() - started) * 1000.0,
        finish="error" if error_code else (finish or "stop"),
        error_code=error_code,
        session=session,
    )


def _resolve_model(model: typing.Optional[Model], default: typing.Optional[Model]) -> Model:
    """The model a request names, else the one the client was built with."""
    resolved = model or default
    if not resolved:
        raise ApiError(
            body='no model named: pass Oragon(model=...) or generate(model=...)'
        )
    return resolved


class ChatClient:
    def __init__(self, client_wrapper: SyncClientWrapper, model: typing.Optional[Model] = None):
        self._client_wrapper = client_wrapper
        self._model = model
        self._session = uuid.uuid4().hex

    def generate(
        self,
        *,
        model: typing.Optional[Model] = None,
        messages: typing.Sequence[MessageRequest],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        response_schema: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Optional[Settings] = OMIT,
        tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]] = OMIT,
        tool_choice: typing.Optional[str] = OMIT,
        request_options: typing.Optional[RequestOptions] = None,
    ) -> ChatCompletionResponse:
        """Generate a completion on the hosted API.

        `model` defaults to the one the client was constructed with.
        `request_options` overrides transport behaviour for this one call:
        `timeout_in_seconds`, `max_retries`, `additional_headers`,
        `additional_body_parameters`.
        """
        response_format = _validate_arguments(
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            response_schema=response_schema,
        )
        model = _resolve_model(model, self._model)
        _request: typing.Dict[str, typing.Any] = {"model": model, "messages": [message.to_json() for message in messages]}
        if response_format is not OMIT:
            _request["response_format"] = response_format
        if context is not OMIT:
            _request["context"] = context
        if settings is not OMIT:
            # `Settings` is a model, and httpx serialises the body with plain
            # json.dumps; handing it over whole raises TypeError before the
            # request is sent. Unset fields are dropped rather than sent as
            # null: an explicit null is a value the server would have to
            # decide about, where an absent field plainly means "your default".
            _request["settings"] = (
                settings.dict(exclude_none=True)
                if hasattr(settings, "dict")
                else settings
            )

        options: RequestOptions = request_options or {}
        _request.update(options.get("additional_body_parameters") or {})
        headers = {
            **self._client_wrapper.get_headers(),
            **(options.get("additional_headers") or {}),
        }
        timeout = options.get("timeout_in_seconds", self._client_wrapper.get_timeout())

        started = time.monotonic()
        _response = self._client_wrapper.httpx_client.request(
            "POST",
            urllib.parse.urljoin(f"{self._client_wrapper.get_base_url()}/", "v1/completion/"),
            json=_request,
            headers=headers,
            timeout=timeout,
            max_retries=options.get("max_retries", 5),
        )

        if 200 <= _response.status_code < 300:
            parsed = ChatCompletionResponse.from_json(_response.json())
            _record_hosted(self._session, model, started, parsed)
            return parsed
        _record_hosted(
            self._session, model, started, None, error_code=str(_response.status_code)
        )
        _raise_for_status(_response)

    def act(
        self,
        *,
        model: typing.Optional[Model] = None,
        messages: typing.Union[str, typing.Sequence[typing.Any]],
        tools: typing.Sequence[typing.Callable[..., typing.Any]],
        settings: typing.Optional[Settings] = OMIT,
        context: typing.Optional[str] = OMIT,
        max_rounds: int = 8,
        on_tool: typing.Optional[typing.Callable[[str, dict, str], None]] = None,
        on_round: typing.Optional[
            typing.Callable[[str, typing.List[str]], None]
        ] = None,
    ) -> ChatCompletionResponse:
        """Let the model call plain Python functions until it has an answer.

        See `LocalChatClient.act`. The hosted API does not support tools
        yet, so today this raises the same clear error as
        `generate(tools=...)`; the local engines run it fully.
        """
        from .._act import run_act

        generate = functools.partial(
            self.generate, model=model, settings=settings, context=context
        )
        return run_act(
            generate, messages=messages, tools=tools,
            max_rounds=max_rounds, on_tool=on_tool, on_round=on_round,
        )

def _validate_arguments(
    *,
    tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]],
    tool_choice: typing.Optional[str],
    response_format: typing.Optional[typing.Dict[str, typing.Any]],
    response_schema: typing.Optional[typing.Dict[str, typing.Any]],
) -> typing.Optional[typing.Dict[str, typing.Any]]:
    """What the hosted path refuses and rewrites, for both clients at once.

    Returns the `response_format` to send, which `response_schema` may have
    rewritten. Shared for the same reason `_raise_for_status` is: a check that
    exists on one client and not the other is a difference a caller discovers
    by adding `await`.
    """
    if tools is not OMIT and tools:
        # Accepting and dropping tools would return prose where the caller
        # expects tool_calls, a silent failure. Refuse until the hosted
        # API supports them; the local engines already do.
        raise ApiError(
            body="tools are not supported by the hosted API yet; "
            "use engine='embedded' or engine='shared'"
        )
    if tool_choice is not OMIT and tool_choice:
        # The same silent failure the check above refuses: accepted and
        # dropped, `tool_choice="none"` would look obeyed by a model that was
        # never handed a tool to decline, and `"required"` would look ignored.
        # It cannot mean anything without `tools` in any case, so it refuses
        # alongside them rather than pretending to have been applied.
        raise ApiError(
            body="tool_choice is not supported by the hosted API yet; "
            "use engine='embedded' or engine='shared'"
        )
    if response_schema is not OMIT and response_schema is not None:
        if response_format is not OMIT and response_format is not None:
            raise ApiError(body="pass response_format or response_schema, not both")
        response_format = {"type": "json_schema", "schema": response_schema}
    if response_format is not OMIT and response_format is not None:
        # Validate the SDK-defined shapes early so a malformed choice format
        # fails here with a clear error. The formats themselves are
        # implemented by the server (or, locally, by the engine), so they are
        # forwarded verbatim.
        _decide.parse_choice_format(response_format)
    return response_format


def _raise_for_status(_response: httpx.Response) -> typing.NoReturn:
    """One status-code-to-exception mapping for the sync and async clients,
    so the two cannot drift apart."""
    if _response.status_code == 400:
        raise BadRequestError(_response.json())
    elif _response.status_code == 401:
        raise UnauthorizedError(_response.json())
    elif _response.status_code == 403:
        raise ForbiddenError(_response.json())
    elif _response.status_code == 404:
        raise NotFoundError(_response.json())
    elif _response.status_code == 422:
        raise UnprocessableEntityError(_response.json())
    elif _response.status_code == 500:
        raise InternalServerError(_response.json())
    else:
        raise ApiError(status_code=_response.status_code, body=_response.text)


class AsyncChatClient:
    """`ChatClient`, awaitable. Same arguments, same returns, same errors.

    Natively async over `httpx.AsyncClient`. Response formats are the
    server's business (the SDK validates the shape and forwards it), so
    every call here is a single round trip and the loop is never blocked.
    """

    def __init__(self, client_wrapper: AsyncClientWrapper, model: typing.Optional[Model] = None):
        self._client_wrapper = client_wrapper
        self._model = model
        self._session = uuid.uuid4().hex

    async def generate(
        self,
        *,
        model: typing.Optional[Model] = None,
        messages: typing.Sequence[MessageRequest],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        response_schema: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Optional[Settings] = OMIT,
        tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]] = OMIT,
        tool_choice: typing.Optional[str] = OMIT,
        request_options: typing.Optional[RequestOptions] = None,
    ) -> ChatCompletionResponse:
        response_format = _validate_arguments(
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            response_schema=response_schema,
        )
        return await self._request(
            model=_resolve_model(model, self._model),
            messages=messages,
            response_format=response_format,
            context=context,
            settings=settings,
            request_options=request_options,
        )

    async def act(
        self,
        *,
        model: typing.Optional[Model] = None,
        messages: typing.Union[str, typing.Sequence[typing.Any]],
        tools: typing.Sequence[typing.Callable[..., typing.Any]],
        settings: typing.Optional[Settings] = OMIT,
        context: typing.Optional[str] = OMIT,
        max_rounds: int = 8,
        on_tool: typing.Optional[typing.Callable[[str, dict, str], None]] = None,
        on_round: typing.Optional[
            typing.Callable[[str, typing.List[str]], None]
        ] = None,
    ) -> ChatCompletionResponse:
        """See `ChatClient.act`; this is that loop, awaitable. Async tool
        functions are awaited, sync ones run in the executor; a round's
        calls overlap either way."""
        from .._act import run_act_async

        generate = functools.partial(
            self.generate, model=model, settings=settings, context=context
        )
        return await run_act_async(
            generate, messages=messages, tools=tools,
            max_rounds=max_rounds, on_tool=on_tool, on_round=on_round,
        )

    async def _request(
        self,
        *,
        model: Model,
        messages: typing.Sequence[MessageRequest],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Optional[Settings] = OMIT,
        request_options: typing.Optional[RequestOptions] = None,
    ) -> ChatCompletionResponse:
        _request: typing.Dict[str, typing.Any] = {
            "model": model,
            "messages": [message.to_json() for message in messages],
        }
        if response_format is not OMIT:
            _request["response_format"] = response_format
        if context is not OMIT:
            _request["context"] = context
        if settings is not OMIT:
            # `Settings` is a model, and httpx serialises the body with plain
            # json.dumps; handing it over whole raises TypeError before the
            # request is sent. Unset fields are dropped rather than sent as
            # null: an explicit null is a value the server would have to
            # decide about, where an absent field plainly means "your default".
            _request["settings"] = (
                settings.dict(exclude_none=True)
                if hasattr(settings, "dict")
                else settings
            )

        options: RequestOptions = request_options or {}
        _request.update(options.get("additional_body_parameters") or {})
        headers = {
            **self._client_wrapper.get_headers(),
            **(options.get("additional_headers") or {}),
        }
        timeout = options.get("timeout_in_seconds", self._client_wrapper.get_timeout())

        started = time.monotonic()
        _response = await self._client_wrapper.httpx_client.request(
            "POST",
            urllib.parse.urljoin(f"{self._client_wrapper.get_base_url()}/", "v1/completion/"),
            json=_request,
            headers=headers,
            timeout=timeout,
            max_retries=options.get("max_retries", 5),
        )
        if 200 <= _response.status_code < 300:
            parsed = ChatCompletionResponse.from_json(_response.json())
            _record_hosted(self._session, model, started, parsed)
            return parsed
        _record_hosted(
            self._session, model, started, None, error_code=str(_response.status_code)
        )
        _raise_for_status(_response)
