"""The `.act()` loop: plain Python functions as tools, rounds run for you.

`generate(tools=...)` is the primitive: the caller executes the calls and
loops. `act()` is the loop, packaged: pass functions, get the final
answer. The tool schemas are read off the functions themselves (signature,
type hints, docstring), so the definition of a tool is just... a function.

Loop contract, matching the agent patterns callers build on:

- Pass `messages` as a list and the loop extends *that list* in place:
  after `act()` returns, the caller holds the full transcript (assistant
  tool requests, tool results, the final answer), so a clarifying question from the model
  can be answered by appending the user's reply and calling `act()` again
  with the same list. A string prompt keeps no transcript.
- Independent tool calls in one round execute in parallel (threads for
  sync tools, the event loop for async ones); results are appended in the
  model's call order, so the transcript is deterministic either way.
- `on_round` fires when the model requests tools, with any narration it
  produced alongside the calls; `on_tool` fires per executed call. Both
  exist for progress display and debugging, and neither can affect the
  loop.

Shared by the sync and async, local and hosted chat clients; the client
supplies its own `generate` and this module supplies everything around it.
Kept internal: the public surface is the `act()` method on the clients.
"""

import asyncio
import concurrent.futures
import inspect
import json
import time
import typing

from ._core.api_error import ApiError
from ._logging import logger as _root_logger
from . import _observability

log = _root_logger.getChild("act")

# Annotation -> JSON-schema type. Anything absent (custom classes, unions)
# is left untyped in the schema; the model still sees the parameter name
# and the docstring, which is usually what actually steers it.
_JSON_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

_MAX_ROUNDS_DEFAULT = 8
# Tool calls are typically I/O-bound (APIs, files, databases); a small pool
# per round keeps a many-call round fast without letting one round fork wide.
_MAX_PARALLEL_TOOLS = 8

#: (name, parsed_arguments, result_json) after each executed call.
OnTool = typing.Callable[[str, dict, str], None]
#: (narration_text, requested_call_names) when a round asks for tools.
OnRound = typing.Callable[[str, typing.List[str]], None]

#: One executed call: name, parsed arguments, result JSON, ok, duration ms.
_Outcome = typing.Tuple[str, typing.Dict[str, typing.Any], str, bool, float]


def _annotation_schema(annotation: typing.Any) -> typing.Dict[str, typing.Any]:
    if annotation is inspect.Parameter.empty:
        return {}
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        values = list(typing.get_args(annotation))
        schema: typing.Dict[str, typing.Any] = {"enum": values}
        if all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        return schema
    if origin is typing.Union:
        # Optional[T] describes T; the "not passed" half is the required
        # list's business, not the type's.
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _annotation_schema(args[0])
        return {}
    if origin in (list, typing.List):
        (item,) = typing.get_args(annotation) or (inspect.Parameter.empty,)
        item_schema = _annotation_schema(item)
        return {"type": "array", **({"items": item_schema} if item_schema else {})}
    if origin in (dict, typing.Dict):
        return {"type": "object"}
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    return {}


def tool_schema(fn: typing.Callable[..., typing.Any]) -> typing.Dict[str, typing.Any]:
    """The OpenAI-shaped tool definition a plain function implies.

    Name from `__name__`, description from the docstring's first paragraph,
    parameters from the signature: type hints become JSON-schema types, and
    a parameter without a default is required.
    """
    signature = inspect.signature(fn)
    properties: typing.Dict[str, typing.Any] = {}
    required: typing.List[str] = []
    for name, parameter in signature.parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        properties[name] = _annotation_schema(parameter.annotation)
        if parameter.default is parameter.empty:
            required.append(name)
    description = " ".join(
        (inspect.getdoc(fn) or "").split("\n\n", 1)[0].split()
    )
    parameters: typing.Dict[str, typing.Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": description,
            "parameters": parameters,
        },
    }


def _normalize_tools(
    tools: typing.Sequence[typing.Any],
) -> typing.Tuple[
    typing.List[typing.Dict[str, typing.Any]],
    typing.Dict[str, typing.Callable[..., typing.Any]],
]:
    """Tool schemas plus a registry name -> callable, from the caller's
    functions and MCP servers. Only what the caller passed is offered: a
    server contributes the tools it lists (narrowed by its `allowed_tools`),
    nothing else is ever added."""
    from .mcp import MCPServer, _safe_name

    if not tools:
        raise ApiError(body="act() needs at least one tool function")
    # Each source: a function, or one server with its listed tools.
    sources: typing.List[typing.Any] = []
    for item in tools:
        if isinstance(item, MCPServer):
            sources.append((item, item._act_tools()))
        elif callable(item):
            sources.append(item)
        else:
            raise ApiError(
                body="act() tools are plain Python functions or MCPServer objects; for "
                "hand-written definitions use generate(tools=...) and run the calls yourself"
            )

    # How many servers offer each name, and which names functions take. A
    # server's tool is renamed `<server>__<tool>` only when its name is
    # shared with another source; functions always keep their names.
    function_names = {fn.__name__ for fn in sources if not isinstance(fn, tuple)}
    offered: typing.Dict[str, int] = {}
    for source in sources:
        if isinstance(source, tuple):
            for name in {_safe_name(n, "tool") for n, _, _ in source[1]}:
                offered[name] = offered.get(name, 0) + 1

    schemas, registry = [], {}

    def add(name: str, schema: typing.Dict[str, typing.Any], fn: typing.Any, hint: str = "") -> None:
        if name in registry:
            raise ApiError(body=f"act() got two tools named {name!r}{hint}")
        registry[name] = fn
        schemas.append(schema)

    for source in sources:
        if not isinstance(source, tuple):
            schema = tool_schema(source)
            add(schema["function"]["name"], schema, source)
            continue
        server, listed = source
        for tool, description, parameters in listed:
            name = _safe_name(tool, "tool")
            if offered.get(name, 0) > 1 or name in function_names:
                name = f"{_safe_name(server.name)}__{name}"[:64]
            schema = {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": parameters},
            }
            add(name, schema, server._act_callable(tool, name),
                "; give the MCP servers different names with name=")
    return schemas, registry


def _normalize_messages(messages: typing.Any) -> typing.List[typing.Any]:
    """The working history. A caller's *list* is used as-is (extended in
    place), so the transcript survives the call; anything else is copied."""
    if isinstance(messages, str):
        from .utils.message_utils import user

        return [user(messages)]
    if isinstance(messages, list):
        return messages
    return list(messages)


def _parse_arguments(
    arguments_json: str,
) -> typing.Tuple[typing.Optional[typing.Dict[str, typing.Any]], typing.Optional[str]]:
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
    except ValueError:
        return None, "arguments were not valid JSON"
    if not isinstance(arguments, dict):
        return None, "arguments must be a JSON object"
    return arguments, None


def _fit_arguments(
    fn: typing.Callable[..., typing.Any], arguments: typing.Dict[str, typing.Any]
) -> typing.Tuple[typing.Dict[str, typing.Any], typing.Optional[str]]:
    """The arguments `fn` can actually take, or a problem the model can fix.

    Small models invent parameters (`list_files(folder="notes")` for a
    tool that takes none), and a bare TypeError back is something they
    rarely recover from. A name the function does not declare is one it
    cannot use, so it is dropped and the call goes ahead; a missing
    required one is answered with the tool's real parameter list, which
    gives the retry something to copy."""
    parameters = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return arguments, None
    unknown = [name for name in arguments if name not in parameters]
    if unknown:
        log.debug("tool %s: ignoring arguments it does not take: %s", fn.__name__, unknown)
        arguments = {k: v for k, v in arguments.items() if k in parameters}
    missing = [
        name
        for name, p in parameters.items()
        if p.default is p.empty
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and name not in arguments
    ]
    if missing:
        takes = ", ".join(n for n, p in parameters.items() if p.kind is not p.VAR_POSITIONAL)
        return arguments, (
            f"{fn.__name__} is missing required argument(s) {', '.join(missing)}; "
            f"it takes: {takes}"
        )
    return arguments, None


def _prepare_call(
    fn: typing.Callable[..., typing.Any], call: typing.Any
) -> typing.Tuple[typing.Dict[str, typing.Any], typing.Optional[str]]:
    """Parsed and fitted arguments for one call, or the error to hand back."""
    arguments, problem = _parse_arguments(call.function.arguments)
    if arguments is None:
        return {}, problem
    return _fit_arguments(fn, arguments)


def _result_json(result: typing.Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result)
    except TypeError:
        return json.dumps(str(result))


def _already_run(
    seen: typing.Dict[typing.Tuple[str, str], _Outcome], call: typing.Any
) -> typing.Optional[_Outcome]:
    """The outcome of this exact call earlier in the exchange, if there is one.

    A small model offered a tool will sometimes ask for the same call again
    with the result already in front of it, sometimes several times before
    it answers. Running the function again is not merely wasteful: the sixth
    call of `send_email` sends a sixth email. So a repeat is answered from what the first call returned,
    and the caller's function is not entered twice.
    """
    try:
        name = call.function.name
        key = (name, json.dumps(json.loads(call.function.arguments or "{}"), sort_keys=True))
    except (AttributeError, ValueError, TypeError):
        return None
    return seen.get(key)


def _remember(
    seen: typing.Dict[typing.Tuple[str, str], _Outcome],
    call: typing.Any,
    outcome: _Outcome,
) -> None:
    try:
        key = (call.function.name,
               json.dumps(json.loads(call.function.arguments or "{}"), sort_keys=True))
    except (AttributeError, ValueError, TypeError):
        return
    seen.setdefault(key, outcome)


def _run_one(
    registry: typing.Dict[str, typing.Callable[..., typing.Any]], call: typing.Any
) -> _Outcome:
    """Execute one call synchronously. A tool that raises does not end the
    loop: the error is handed back to the model as the result, which either
    recovers (wrong arguments, retry) or explains."""
    name = call.function.name
    started = time.monotonic()

    def done(result: str, ok: bool, arguments: typing.Dict[str, typing.Any]) -> _Outcome:
        return name, arguments, result, ok, (time.monotonic() - started) * 1000.0

    fn = registry.get(name)
    if fn is None:
        return done(json.dumps({"error": f"no tool named {name!r}"}), False, {})
    arguments, problem = _prepare_call(fn, call)
    if problem is not None:
        return done(json.dumps({"error": problem}), False, arguments)
    try:
        result = fn(**arguments)
    except Exception as exc:  # noqa: BLE001 - the model gets the error, typed
        return done(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), False, arguments)
    return done(_result_json(result), True, arguments)


def _execute_round(
    registry: typing.Dict[str, typing.Callable[..., typing.Any]],
    calls: typing.Sequence[typing.Any],
    seen: typing.Optional[typing.Dict[typing.Tuple[str, str], _Outcome]] = None,
) -> typing.List[_Outcome]:
    """Every call of one round, in parallel, results in the model's order.

    A call already made in this exchange is answered from the first result
    rather than run again, so a model that repeats itself cannot repeat the
    tool's effects.
    """
    seen = {} if seen is None else seen
    fresh = [call for call in calls if _already_run(seen, call) is None]

    if len(fresh) == 1:
        _remember(seen, fresh[0], _run_one(registry, fresh[0]))
    elif fresh:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(fresh), _MAX_PARALLEL_TOOLS)
        ) as pool:
            for call, outcome in zip(fresh, pool.map(lambda c: _run_one(registry, c), fresh)):
                _remember(seen, call, outcome)

    return [_already_run(seen, call) or _run_one(registry, call) for call in calls]


async def _run_one_async(
    registry: typing.Dict[str, typing.Callable[..., typing.Any]], call: typing.Any
) -> _Outcome:
    """`_run_one` for the async loop: async tools await on the loop, sync
    tools run in the default executor; either way, calls overlap."""
    name = call.function.name
    fn = registry.get(name)
    if fn is None or not inspect.iscoroutinefunction(fn):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_one, registry, call)

    started = time.monotonic()

    def done(result: str, ok: bool, arguments: typing.Dict[str, typing.Any]) -> _Outcome:
        return name, arguments, result, ok, (time.monotonic() - started) * 1000.0

    arguments, problem = _prepare_call(fn, call)
    if problem is not None:
        return done(json.dumps({"error": problem}), False, arguments)
    try:
        result = await fn(**arguments)
    except Exception as exc:  # noqa: BLE001
        return done(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), False, arguments)
    return done(_result_json(result), True, arguments)


def _notify_round(
    on_round: typing.Optional[OnRound], message: typing.Any, calls: typing.Sequence[typing.Any]
) -> None:
    if on_round is None:
        return
    # Narration: whatever the model said alongside its tool requests. The
    # local engine strips the call markup out of `content`, so this is
    # exactly the "thinking out loud" text, or empty.
    on_round(getattr(message, "content", None) or "", [c.function.name for c in calls])


def _append_outcomes(
    history: typing.List[typing.Any],
    calls: typing.Sequence[typing.Any],
    outcomes: typing.Sequence[_Outcome],
    on_tool: typing.Optional[OnTool],
) -> typing.List[typing.Tuple[str, float, bool]]:
    from .utils.message_utils import tool as tool_message

    executed = []
    for call, (name, arguments, result, ok, duration_ms) in zip(calls, outcomes):
        if on_tool is not None:
            on_tool(name, arguments, result)
        history.append(tool_message(call.id, result))
        executed.append((name, duration_ms, ok))
    return executed


def _answered(history: typing.List[typing.Any], response: typing.Any) -> typing.Any:
    """Close the turn: the final answer joins the transcript too, so a
    clarifying question is in context when the caller appends the reply."""
    history.append(response.choices[0].message)
    return response


def _record_round(
    response: typing.Any, rounds: int, executed: typing.List[typing.Tuple[str, float, bool]]
) -> None:
    request_id = getattr(response, "id", None)
    if not request_id:
        return
    for seq, (name, duration_ms, ok) in enumerate(executed):
        _observability.record_tool_call(request_id, seq, name, duration_ms, ok)
    _observability.set_tool_rounds(request_id, rounds)


def run_act(
    generate: typing.Callable[..., typing.Any],
    *,
    messages: typing.Any,
    tools: typing.Sequence[typing.Any],
    max_rounds: int = _MAX_ROUNDS_DEFAULT,
    on_tool: typing.Optional[OnTool] = None,
    on_round: typing.Optional[OnRound] = None,
) -> typing.Any:
    """The loop: generate, run the requested tools, append, repeat.

    Returns the final response. When the round budget runs out, one last
    call is made with tools switched off so the caller always gets an
    answer, never a dangling tool request.
    """
    schemas, registry = _normalize_tools(tools)
    history = _normalize_messages(messages)

    seen: typing.Dict[typing.Tuple[str, str], _Outcome] = {}

    for round_index in range(max_rounds):
        response = generate(messages=list(history), tools=schemas, tool_choice="auto")
        message = response.choices[0].message
        calls = getattr(message, "tool_calls", None)
        if not calls:
            _record_round(response, round_index, [])
            return _answered(history, response)
        _notify_round(on_round, message, calls)
        history.append(message)
        nothing_new = all(_already_run(seen, call) is not None for call in calls)
        outcomes = _execute_round(registry, calls, seen)
        executed = _append_outcomes(history, calls, outcomes, on_tool)
        _record_round(response, round_index + 1, executed)
        if nothing_new:
            # Every call this round had already been made and answered. More
            # rounds would ask the same question of the same facts, so the
            # budget is spent now on the answer instead.
            break

    # Round budget spent: ask for a plain answer over everything gathered.
    return _answered(
        history, generate(messages=list(history), tools=schemas, tool_choice="none")
    )


async def run_act_async(
    generate: typing.Callable[..., typing.Any],
    *,
    messages: typing.Any,
    tools: typing.Sequence[typing.Any],
    max_rounds: int = _MAX_ROUNDS_DEFAULT,
    on_tool: typing.Optional[OnTool] = None,
    on_round: typing.Optional[OnRound] = None,
) -> typing.Any:
    """`run_act`, awaitable. Async tool functions are awaited; sync ones
    run in the executor; a round's calls overlap either way."""
    schemas, registry = _normalize_tools(tools)
    history = _normalize_messages(messages)

    seen: typing.Dict[typing.Tuple[str, str], _Outcome] = {}

    for round_index in range(max_rounds):
        response = await generate(messages=list(history), tools=schemas, tool_choice="auto")
        message = response.choices[0].message
        calls = getattr(message, "tool_calls", None)
        if not calls:
            _record_round(response, round_index, [])
            return _answered(history, response)
        _notify_round(on_round, message, calls)
        history.append(message)
        nothing_new = all(_already_run(seen, call) is not None for call in calls)
        fresh = [call for call in calls if _already_run(seen, call) is None]
        for call, outcome in zip(
            fresh, await asyncio.gather(*(_run_one_async(registry, c) for c in fresh))
        ):
            _remember(seen, call, outcome)
        outcomes = [
            _already_run(seen, call) or await _run_one_async(registry, call)
            for call in calls
        ]
        executed = _append_outcomes(history, calls, outcomes, on_tool)
        _record_round(response, round_index + 1, executed)
        if nothing_new:
            break

    return _answered(
        history, await generate(messages=list(history), tools=schemas, tool_choice="none")
    )


__all__ = ["run_act", "run_act_async", "tool_schema"]
