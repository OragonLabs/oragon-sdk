"""The engines a client can run against.

    from oragon import Oragon, Engine, LocalModel

    client = Oragon(engine=Engine.SHARED, model=LocalModel.QWEN3_8B)

Three names, and only three. Unlike a model name, which may be any GGUF on
this machine, this set is closed. `Engine` gives autocomplete at the call site
and `Engines` types the parameter as a `Literal`, so a type checker rejects
`engine="shred"` before it ever runs. The constants are `Final`, which is what
makes `Engine.SHARED` narrow to `"shared"` rather than to `str`: annotate them
any looser and passing one back into an `Engines` parameter would not check.

Plain strings rather than an enum, so `engine="shared"` keeps working for
callers who prefer the literal and so `client.engine` compares as the string
it always was.
"""

import typing


class Engine:
    """Where the model runs."""

    HOSTED: typing.Final = "hosted"
    """Our servers. Needs an API key; nothing is downloaded."""
    EMBEDDED: typing.Final = "embedded"
    """Inside this process, on this machine. The model is this process's alone,
    and goes away with it."""
    SHARED: typing.Final = "shared"
    """One engine per model per machine, which several processes attach to, so
    the weights are loaded once rather than once per caller."""


Engines = typing.Literal["hosted", "embedded", "shared"]
"""The name of an engine: `Engine.HOSTED`, `Engine.EMBEDDED` or `Engine.SHARED`."""

ENGINE_NAMES: typing.Final = (Engine.HOSTED, Engine.EMBEDDED, Engine.SHARED)
"""Every accepted name, in the order error messages list them.

Deliberately excludes the deprecated `"local"`: it is still accepted at the
door (see `_normalize_engine`), but it is not one of the names we offer.
"""

LOCAL_ENGINES: typing.Final = (Engine.EMBEDDED, Engine.SHARED)
"""The engines that run on this machine, and so build a local engine."""
