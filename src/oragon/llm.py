"""Optional LangChain adapter: an `LLM` class that talks to an Oragon server.

Install with `pip install 'oragon[langchain]'`. This is the smallest possible
experiment for a chain already written against a hosted provider (swap the
LLM class, keep the chain), not the SDK's main surface. That is
`oragon.Oragon`.
"""

try:
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models.llms import LLM
    from langchain_core.outputs import GenerationChunk
    from langchain_core.pydantic_v1 import Extra
    from langchain_core.utils import get_pydantic_field_names
except ImportError as _exc:
    raise ImportError(
        "oragon.llm is the optional LangChain adapter and needs langchain-core; "
        "install it with: pip install 'oragon[langchain]'"
    ) from _exc

import json
import time
from typing import Any, Dict, Iterator, List, Optional

import requests

from ._errors import CustomResponse, OragonChatError
from ._logging import logger as _root_logger
from .config import config

log = _root_logger.getChild("langchain")

#: How a server marks the end of a generation. A stream can split it across
#: two chunks, so detection looks at a small window, not at one chunk.
_END_OF_TEXT = "</s>"

#: Appended to whatever the caller asked to stop on, so a model that keeps
#: writing a new turn is cut off at the turn boundary rather than mid-sentence.
_TURN_BREAK = "\n###"


class OragonChat(LLM):
    """Oragon to server Open Source Language Models."""

    base_url: str = config.server_base_url
    """
    Base url where the Oragon server is listening.
    """

    # Sent as a bearer token and never logged: every log call below names the
    # error, not the request.
    api_key: str = config.api_key or ""
    """
    API key for authentication with the Oragon server.
    """

    model_name: str
    """
    Name of the model the Oragon server should generate with.
    """

    request_timeout: Optional[int] = None
    """
    Timeout for server requests
    """

    streaming: bool = False
    """
    Allows receiving each predicted token in real-time instead of
    waiting for the completion to finish. To enable this, set to true.
    """

    top_k: int = 40
    """
    Limit the next token selection to the K most probable tokens.
    Default: 40.
    """

    top_p: float = 0.95
    """
    Limit the next token selection to a subset of tokens with a cumulative
    probability above a threshold P. Default: 0.95.
    """

    repeat_penalty: float = 1.1
    """
    Control the repetition of token sequences in the generated text.
    Default: 1.1
    """

    max_new_tokens: int = 750
    """
    The maximum number of new tokens to generate in the response.
    This value limits the length of the generated response.
    Default: 750.
    """

    return_full_text: bool = True
    """
    Whether to return the full generated text or only the new tokens.
    If set to True, the model will return the full text including the prompt and the generated response.
    If set to False, the model will return only the new tokens generated in the response.
    Default: True.
    """

    class Config:
        """Configuration for this pydantic object."""

        extra = Extra.forbid

    @property
    def _llm_type(self) -> str:
        """Return the type of the language model."""
        return "Oragon"

    @property
    def _param_fieldnames(self) -> List[str]:
        """Return the list of fieldnames that will be passed as configurable
        generation options to the Oragon server."""

        ignore_keys = {
            "base_url",
            "api_key",
            "cache",
            "callback_manager",
            "callbacks",
            "metadata",
            "name",
            "request_timeout",
            "streaming",
            "tags",
            "verbose",
        }
        return [
            k for k in get_pydantic_field_names(self.__class__) if k not in ignore_keys
        ]

    @property
    def _default_params(self) -> Dict[str, Any]:
        """Return the default parameters for the Oragon server request."""
        return {name: getattr(self, name) for name in self._param_fieldnames}

    def _get_parameters(
        self, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        """Return the parameters for the Oragon server request."""
        params = self._default_params

        # Only update keys that are already present in the default config.
        # This way, we don't accidentally post unknown/unhandled key/values
        # in the request to the engine.
        for k, v in kwargs.items():
            if k in params:
                params[k] = v

        if stop:
            params["stop"] = stop

        if self.streaming:
            params["stream"] = True

        return params

    def _headers(self) -> Dict[str, str]:
        """The one header set, so the two request paths cannot drift apart."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call the Oragon server and return the generated text."""
        if isinstance(stop, list):
            stop = [*stop, _TURN_BREAK]

        if not self.streaming:
            return self._produce(prompt, stop=stop, run_manager=run_manager, **kwargs)

        # Accumulate into a list and join once: reading the whole buffer back
        # on every token is quadratic in the length of the answer. The
        # end-of-text marker can straddle a chunk boundary, so detection looks
        # at the tail of what came before plus the new chunk: O(1) a token.
        parts: List[str] = []
        try:
            for chunk in self._stream(
                prompt, stop=stop, run_manager=run_manager, **kwargs
            ):
                tail = parts[-1][-(len(_END_OF_TEXT) - 1) :] if parts else ""
                parts.append(chunk.text)
                if _END_OF_TEXT in tail + chunk.text:
                    break
        except OragonChatError:
            raise
        except Exception as ex:
            log.error("during text generation: %s", ex)
            raise OragonChatError(
                "Text generation failed before the answer was complete. "
                "Please try again."
            ) from ex
        # Whatever arrived, even if the marker never did: a server that just
        # stops has still produced an answer, and returning "" would throw it
        # away.
        return "".join(parts)

    def _produce(
        self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> str:
        """Generate text from the Oragon server."""
        params = self._get_parameters(stop=stop, **kwargs)
        payload = {"inputs": prompt, "parameters": {**params}}
        max_retries = 5
        retry_delay = 0.5  # Initial delay in seconds

        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.base_url,
                    headers=self._headers(),
                    json=payload,
                    stream=False,
                    timeout=self.request_timeout,
                )
                # Status only: the real response never reaches the error, so a
                # failure cannot quote back the body or the headers.
                custom_response = CustomResponse()
                custom_response.status_code = response.status_code
                custom_response.raise_for_status()

                response.encoding = "utf-8"
                return self._trim_stop(self._generated_text(response.json()), stop)

            except requests.exceptions.HTTPError as http_err:
                # From the exception, not from `response`: this handler also
                # covers an error raised before `response` was ever bound.
                status = getattr(http_err.response, "status_code", None)
                too_many_requests = status == 429
                last_attempt = attempt == max_retries - 1
                if too_many_requests and not last_attempt:
                    log.info("rate limited, retrying in %.1fs", retry_delay)
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                    continue
                if too_many_requests:
                    log.error("too many requests: %s", http_err)
                    raise OragonChatError(
                        f"{status} Max retries exceeded. Please try again later."
                    ) from http_err
                log.error("http error: %s", http_err)
                raise OragonChatError(
                    "HTTP error occurred. Please check your API key and try again."
                ) from http_err
            except requests.exceptions.ConnectionError as conn_err:
                # No response exists on a connection failure, so there is no
                # status code to quote.
                log.error("connection error: %s", conn_err)
                raise OragonChatError(
                    "Could not connect to the Oragon server. Please check your "
                    "network connection."
                ) from conn_err
            except requests.exceptions.RequestException as req_err:
                log.error("request error: %s", req_err)
                raise OragonChatError(
                    "An error occurred while processing your request. "
                    "Please try again."
                ) from req_err

        # Unreachable: the loop either returns or raises on its last attempt.
        # Spelled out anyway, so the function can never answer None.
        raise OragonChatError("Max retries exceeded. Please try again later.")

    @staticmethod
    def _generated_text(body: Any) -> str:
        """The generated text in a server response, or a typed error.

        The body is JSON this SDK did not write, so valid JSON of the wrong
        shape has to fail as clearly as invalid JSON does.
        """
        try:
            text = body[0]["generated_text"]
        except (TypeError, KeyError, IndexError) as err:
            raise OragonChatError(
                "The Oragon server returned a response this adapter could not "
                "read. Please check that base_url points at an Oragon server."
            ) from err
        if not isinstance(text, str):
            raise OragonChatError(
                "The Oragon server returned no generated text. Please try again."
            )
        return text

    @staticmethod
    def _trim_stop(text: str, stop: Optional[List[str]]) -> str:
        """Drop a trailing stop sequence the server echoed back.

        Removes the sequence itself. `str.rstrip` would not do: it takes a
        *set of characters*, so it would also remove any tail built from
        those letters.
        """
        if not stop:
            return text
        stripped = text.rstrip()
        for sequence in stop:
            if sequence and stripped.endswith(sequence):
                return stripped[: -len(sequence)]
        return text

    def _stream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        """Yields results objects as they are generated in real time.

        It also calls the callback manager's on_llm_new_token event for
        each token, as LangChain LLM implementations are expected to.

        Args:
            prompt: The prompts to pass into the model.
            stop: Optional list of stop words to use when generating.
            run_manager:
            **kwargs: Any additional options to pass as part of the
            generation request.

        Returns:
            A generator representing the stream of tokens being generated.

        Yields:
            Dictionary-like objects each containing a token

        Example:
        .. code-block:: python

            from oragon.llm import OragonChat
            llm = OragonChat(model_name="my-model", streaming=True)
            for chunk in llm.stream("Ask 'Hi, how are you?' like a pirate:'",
                    stop=["'","\n"]):
                print(chunk, end='', flush=True)

        """
        params = self._get_parameters(stop=stop, **kwargs)
        params.setdefault("stream", True)

        payload = {"inputs": prompt, "parameters": {**params}}

        try:
            response = requests.post(
                self.base_url,
                headers=self._headers(),
                json=payload,
                stream=True,
                timeout=self.request_timeout,
            )
        except requests.exceptions.ConnectionError as conn_err:
            raise OragonChatError(
                "Could not connect to the Oragon server. Please make sure "
                f"that a server is running at {self.base_url}."
            ) from conn_err

        custom_response = CustomResponse()
        custom_response.status_code = response.status_code
        custom_response.raise_for_status()
        response.encoding = "utf-8"

        for raw_chunk in response.iter_lines(decode_unicode=True):
            content = self._get_chunk_content(raw_chunk)
            if content is not None:
                chunk = GenerationChunk(text=content)
                yield chunk
                if run_manager:
                    # The callback contract is a token *string*, with the
                    # chunk alongside it, so handlers that concatenate what
                    # they are given keep working.
                    run_manager.on_llm_new_token(token=chunk.text, chunk=chunk)

    @staticmethod
    def _get_chunk_content(chunk: str) -> Optional[str]:
        """When streaming is turned on, Oragon server returns lines like:

        'data: {"index": 1, "token": {"id": 315, "text": " I"}, "generated_text": null}'

        Here, we convert this to a dict and return the value of the token's
        text field. Lines that carry no usable text (keep-alives, blank
        separators, a body that parsed but is not shaped like this) return
        None, and the caller skips them.
        """
        if not chunk:
            return None
        try:
            if chunk.startswith("data:"):
                # Slice the prefix: `lstrip("data: ")` strips *characters*, so
                # it would also remove leading letters of the payload.
                body = json.loads(chunk[len("data:") :])
                text = body["token"]["text"]
            else:
                text = json.loads(chunk)[0]["generated_text"]
        except (ValueError, TypeError, KeyError, IndexError):
            log.debug("skipping an unreadable stream line")
            return None
        return text if isinstance(text, str) else None
