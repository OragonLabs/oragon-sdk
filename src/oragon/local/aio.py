"""Async counterpart of `LocalChatClient`: the same surface, awaitable.

The engine process is driven over pipes by blocking reads, and `LocalEngine`
is thread-safe by design, so async support is delegation, not a second
transport: every call runs the sync client in a worker thread and the event
loop stays free. Concurrent tasks genuinely overlap, because the engine
batches concurrent requests server-side.

**Which threads those are matters.** The event loop's default pool
(`run_in_executor(None, ...)`) has `min(32, cpu_count + 4)` workers and is
shared with every other library in the application. On a ten-core machine
that is fourteen workers, *below* the engine's own admission capacity of four
lanes plus a sixty-four deep queue, so a single async client could not fill
the queue it was talking to. This module therefore owns a pool, sized from
the lane count.

**Streaming takes one thread per stream, not one hop per token.** One pump
thread drains a stream into an `asyncio.Queue` for its lifetime, so concurrent
streams do not contend token by token for a shared pool. A stream in flight
is work in flight.

Kept as its own module so an application that never goes async imports none
of this.
"""

import asyncio
import concurrent.futures
import contextlib
import functools
import typing

from ..types.local_models import LocalModels
from ..types.settings import Settings
from .client import LocalChatClient
from .engine import LocalEngine

# this is used as the default value for optional parameters
OMIT = typing.cast(typing.Any, ...)


#: Worker threads per client when the lane count is unknown. Chosen to clear
#: the engine's own admission capacity (lanes plus the queue behind them),
#: because a client that cannot fill the queue it is talking to makes the
#: engine look slower than it is.
DEFAULT_WORKERS = 72


def _pool(workers: typing.Optional[int]) -> "concurrent.futures.ThreadPoolExecutor":
    """This client's own threads, never the loop's shared default pool."""
    return concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, workers or DEFAULT_WORKERS),
        thread_name_prefix="oragon-aio",
    )


async def _in_thread(
    call: typing.Callable[[], typing.Any],
    executor: typing.Optional["concurrent.futures.Executor"] = None,
) -> typing.Any:
    # asyncio.to_thread in spirit; spelled with run_in_executor because this
    # package still supports Python 3.9, and because that is the only spelling
    # that takes an executor of our own.
    return await asyncio.get_event_loop().run_in_executor(executor, call)


async def _aiter(
    iterator: typing.Iterator[typing.Any],
    executor: typing.Optional["concurrent.futures.Executor"] = None,
) -> typing.AsyncIterator[typing.Any]:
    """Drive a blocking iterator from one pump thread for its whole lifetime.

    Every `next()` is a blocking read on the engine's pipe. Running each one
    as its own executor hop would send every token through a shared pool, and
    concurrent streams would queue against each other token by token. A
    single thread per stream pushes into an `asyncio.Queue` instead, and the
    loop is still never blocked.

    Two details are load-bearing. A consumer that stops early (`break`, a
    cancelled task, an exception downstream) must not leave the pump pulling
    tokens nobody will read, so it watches a stop flag that the generator sets
    on the way out. And a failure inside the iterator has to surface on the
    awaiting side rather than vanish in a worker thread, so the exception
    itself travels through the queue and is raised here.
    """
    loop = asyncio.get_event_loop()
    queue: "asyncio.Queue[typing.Any]" = asyncio.Queue()
    done = object()
    stop = False

    def pump() -> None:
        try:
            for item in iterator:
                if stop:
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        except BaseException as failure:  # noqa: BLE001 - re-raised on the loop
            loop.call_soon_threadsafe(queue.put_nowait, failure)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, done)

    pumping = loop.run_in_executor(executor, pump)
    try:
        while True:
            item = await queue.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        # Tell the pump to stop pulling, then let it notice. It is blocked in a
        # read at most one token long, so this does not wait on generation.
        stop = True
        if not pumping.done():
            # Closing the underlying generator unblocks that read: without it a
            # consumer that broke out of the loop would hold a worker until the
            # engine finished an answer nobody wanted.
            closer = getattr(iterator, "close", None)
            if callable(closer):
                with contextlib.suppress(Exception):
                    closer()


class AsyncLocalChatClient:
    """`LocalChatClient.generate`, awaitable. Same arguments, same returns,
    except `stream=True`, which yields an async iterator."""

    def __init__(
        self,
        sync_client: LocalChatClient,
        executor: typing.Optional["concurrent.futures.Executor"] = None,
    ):
        self._sync = sync_client
        self._executor = executor

    @property
    def engine(self) -> LocalEngine:
        return self._sync.engine

    async def generate(
        self,
        *,
        model: typing.Optional[LocalModels] = None,
        messages: typing.Sequence[typing.Any],
        response_format: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        response_schema: typing.Optional[typing.Dict[str, typing.Any]] = OMIT,
        context: typing.Optional[str] = OMIT,
        settings: typing.Optional[Settings] = OMIT,
        stream: bool = False,
        tools: typing.Optional[typing.Sequence[typing.Dict[str, typing.Any]]] = OMIT,
        tool_choice: typing.Optional[str] = OMIT,
        overflow: str = "error",
        session: typing.Optional[str] = None,
    ) -> typing.Any:
        """See `LocalChatClient.generate`; this is that call, off the loop.

        With `stream=True` the awaited result is an async iterator of text
        chunks whose final item is the assembled response object:

            stream = await client.chat.generate(..., stream=True)
            async for chunk in stream: ...

        Streaming a JSON format narrows that to the document itself, and the
        final item is the parsed value, as in the sync client.
        """
        call = functools.partial(
            self._sync.generate,
            model=model,
            messages=messages,
            response_format=response_format,
            response_schema=response_schema,
            context=context,
            settings=settings,
            stream=stream,
            tools=tools,
            tool_choice=tool_choice,
            overflow=overflow,
            session=session,
        )
        if stream:
            # generate() validates eagerly and returns the generator without
            # touching the engine, so this first hop is quick; the blocking
            # per-token reads all happen on _aiter's pump thread.
            return _aiter(await _in_thread(call, self._executor), self._executor)
        return await _in_thread(call, self._executor)

    async def act(
        self,
        *,
        model: typing.Optional[LocalModels] = None,
        messages: typing.Union[str, typing.Sequence[typing.Any]],
        tools: typing.Sequence[typing.Callable[..., typing.Any]],
        settings: typing.Optional[Settings] = OMIT,
        context: typing.Optional[str] = OMIT,
        max_rounds: int = 8,
        overflow: str = "error",
        session: typing.Optional[str] = None,
        on_tool: typing.Optional[typing.Callable[[str, dict, str], None]] = None,
        on_round: typing.Optional[
            typing.Callable[[str, typing.List[str]], None]
        ] = None,
    ) -> typing.Any:
        """See `LocalChatClient.act`; this is that loop, awaitable.

        Generation rounds run off the loop like `generate`; tool functions
        may be sync or async: async ones are awaited on the loop itself,
        sync ones run in the executor, and a round's calls overlap.
        """
        from .._act import run_act_async

        async def generate(**kwargs: typing.Any) -> typing.Any:
            return await self.generate(
                model=model, settings=settings, context=context,
                overflow=overflow, session=session, **kwargs,
            )

        return await run_act_async(
            generate, messages=messages, tools=tools,
            max_rounds=max_rounds, on_tool=on_tool, on_round=on_round,
        )


__all__ = ["AsyncLocalChatClient", "DEFAULT_WORKERS"]
