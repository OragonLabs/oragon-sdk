"""Developer logging: what the SDK is doing, for the person debugging it.

This is deliberately not the audit log. The audit log serves a
compliance officer and must stay append-only and tamper-evident; this serves a
developer at 2am and should be verbose, human-readable and disposable.

Off by default, and silent even when off in the standard-library sense: the
`oragon` logger propagates into whatever logging setup the host application
already has, so an app that configures `logging` sees SDK events at the levels
it asked for. `enable_debug()` (or `ORAGON_DEBUG=1`) is the shortcut for
a script with no logging setup at all: it attaches one stderr handler with
timestamps and turns the level up.

Secrets never reach a log record. Call sites log tool names, request ids,
token counts and durations; never message content, API keys, or auth tokens.
"""

import logging
import sys
import typing

logger = logging.getLogger("oragon")
"""Every module in this package logs through children of this logger."""

_handler: typing.Optional[logging.Handler] = None


#: The one console format: every surface that attaches a
#: handler (debug mode, the CLI, scripts) uses this, so logs read the same
#: everywhere.
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def _not_request_events(record: logging.LogRecord) -> bool:
    # One line per request is data for the application's own logging (the
    # `oragon.requests` logger), not console chatter: this handler never
    # shows it. A handler the application attaches does.
    return not record.name.startswith("oragon.requests")


def enable_debug(level: int = logging.DEBUG) -> None:
    """Attach a stderr handler to the `oragon` logger and set its level.

    Idempotent: calling twice adjusts the level rather than stacking handlers,
    so a library and an app can both call it without doubling every line.
    """
    global _handler
    if _handler is None:
        _handler = logging.StreamHandler(sys.stderr)
        _handler.setFormatter(logging.Formatter(LOG_FORMAT))
        _handler.addFilter(_not_request_events)
        logger.addHandler(_handler)
    logger.setLevel(level)


def emit(line: str = "") -> None:
    """Write one line of *command output* to stdout.

    Deliberately not logging, and deliberately not `print`: this is a
    command's result: a report table, a JSON document, a path a shell will
    capture in `$(...)`. It carries no timestamp, level or logger name
    because a caller pipes it into `jq`, reads it in a terminal, or assigns
    it to a variable, and a prefix would corrupt all three.

    Everything the SDK *does* (progress, renewals, warnings, failures)
    goes through `logger` instead. That split is the rule: results on
    stdout through here, events on stderr through the logger, where the
    host application can filter, redirect or silence them.
    """
    sys.stdout.write(f"{line}\n")


def disable_debug() -> None:
    """Detach the handler `enable_debug` attached. Application handlers stay."""
    global _handler
    if _handler is not None:
        logger.removeHandler(_handler)
        _handler = None
    logger.setLevel(logging.NOTSET)


def _auto_enable() -> None:
    """Honour ORAGON_DEBUG at import, so no code change is needed to get
    logs out of a program that is already misbehaving."""
    from .config import config

    raw = (getattr(config, "debug", None) or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        enable_debug()


_auto_enable()

__all__ = ["logger", "emit", "enable_debug", "disable_debug"]
