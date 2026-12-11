"""Finding the engine behind whatever a caller handed us.

Shared by the retrieval and embedding classes, which all accept the same
three things (nothing, a client, or an engine) and must resolve them the
same way, because a caller who learns the rule once should not have to learn
it again per class.
"""

import typing

from .._core.api_error import ApiError
from ..local.engine import current_engine


def looks_like_engine(obj: typing.Any) -> bool:
    """Engine-shaped: has the control round-trip and the feature list.

    Duck-typed rather than `isinstance(LocalEngine)` so tests and wrappers
    can stand in for the real thing.
    """
    return callable(getattr(obj, "control", None)) and callable(
        getattr(obj, "features", None)
    )


def resolve_engine(source: typing.Any, *, what: str) -> typing.Any:
    """The engine behind whatever the caller handed us.

    None → the engine this process most recently constructed (the common
    case: exactly one client exists). A client → its engine. An engine →
    itself. Anything else, or nothing to find, is an error that says what
    to do, never a guess. `what` names the class being constructed, so the
    message points at the call that failed.
    """
    if source is None:
        engine = current_engine()
        if engine is None:
            raise ApiError(
                body="no local engine exists in this process yet. Create the "
                "client first (Oragon(engine='embedded' or 'shared')), or "
                f"pass it: {what}(client)"
            )
        return engine
    if looks_like_engine(source):
        return source
    engine = getattr(getattr(source, "chat", None), "engine", None)
    if looks_like_engine(engine):
        return engine
    raise ApiError(
        body=f"cannot find a local engine in {type(source).__name__!r}; pass "
        "an Oragon client built with engine='embedded' or 'shared'"
    )


def require_feature(engine: typing.Any, feature: str, fix: str) -> None:
    """Fail closed when the engine cannot do what is about to be asked of it.

    The engine declares its capabilities at the handshake; trusting the
    declaration and refusing early turns "the answers got quietly worse" into
    an error at the line that caused it.
    """
    if feature not in engine.features():
        raise ApiError(body=fix)


__all__ = ["looks_like_engine", "require_feature", "resolve_engine"]
