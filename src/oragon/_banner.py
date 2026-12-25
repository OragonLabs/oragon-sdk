"""The Oragon Labs banner, drawn once in the log when the SDK starts an engine.

ORAGON_BANNER=0 turns it off. NO_COLOR keeps it plain. It goes through the
`oragon` logger like every other event, so it appears wherever the
application's logs go and nowhere else.
"""

import logging
import os
import shutil
import sys
import threading
import typing

#: The mark: two halves of an octagon, interlocked.
LOGO = (
    "   :******:",
    " :#@#****@@#:",
    "*@@:     .*@#...",
    "*@@.         @@*",
    "  :@@*.     :@@*",
    "   :#@@****#@#:",
    "     :******:",
)

#: The name, lowercase as on the website.
WORDMARK = (
    " .@@.   @@.@@   .@@.@@   .@@.@@   .@@.   @@.@@.",
    "@@  @@  @@'    @@  @@@  @@  @@@  @@  @@  @@' '@@",
    "@@  @@  @@     @@  @@@  @@  @@@  @@  @@  @@   @@",
    " '@@'   @@      '@@'@@   '@@'@@   '@@'   @@   @@",
    "                             @@",
    "                         '@@@@'",
)

#: Columns between the mark and the name.
GAP = 3
#: The logo row the name's first row sits beside.
WORDMARK_TOP = 1
#: Narrower terminals than this get one line of text.
FULL_WIDTH = max(map(len, LOGO)) + GAP + max(map(len, WORDMARK))

#: Brand blue, lifted so it reads on a dark terminal; 256-colour fallback.
_BLUE_TRUE = "\x1b[38;2;74;70;240m"
_BLUE_256 = "\x1b[38;5;63m"
_GREY = "\x1b[38;5;250m"
_DIM = "\x1b[2m"
_RESET = "\x1b[0m"

_shown = False
_lock = threading.Lock()
log = logging.getLogger("oragon").getChild("banner")


def render(version: str, width: int, color: bool) -> str:
    """The banner as text, fitted to `width` columns."""
    blue = (_BLUE_TRUE if os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit") else _BLUE_256)
    if not color:
        blue = grey = dim = reset = ""
    else:
        grey, dim, reset = _GREY, _DIM, _RESET
    logo_width = max(map(len, LOGO))
    tagline = f"Oragon Labs  v{version}"
    if width < FULL_WIDTH:
        return f"{grey}{tagline}{reset}"
    lines = []
    for i, mark in enumerate(LOGO):
        row = i - WORDMARK_TOP
        text = f"{grey}{WORDMARK[row]}{reset}" if 0 <= row < len(WORDMARK) else ""
        lines.append(f"{blue}{mark.ljust(logo_width)}{reset}{' ' * GAP}{text}")
    lines += ["", " " * (logo_width + GAP) + f"{dim}{tagline}{reset}"]
    return "\n".join(line.rstrip() for line in lines)


def _terminal_handlers_only() -> bool:
    # Colour only when every handler the record reaches writes to a terminal:
    # escape codes in a log file or a log shipper are noise.
    handlers: typing.List[logging.Handler] = []
    current: typing.Optional[logging.Logger] = log
    while current is not None:
        handlers.extend(current.handlers)
        if not current.propagate:
            break
        current = current.parent
    if not handlers:
        return False
    for handler in handlers:
        stream = getattr(handler, "stream", None)
        isatty = getattr(stream, "isatty", None)
        if not isinstance(handler, logging.StreamHandler) or not callable(isatty) or not isatty():
            return False
    return True


def _enabled() -> bool:
    from .config import config

    return (getattr(config, "banner", None) or "").strip().lower() not in ("0", "false", "no", "off")


def show() -> None:
    """Log the banner, once per process. Costs nothing when INFO is not on."""
    global _shown
    with _lock:
        if _shown:
            return
        _shown = True
    if not _enabled() or not log.isEnabledFor(logging.INFO):
        return
    from ._version import __version__

    terminal = _terminal_handlers_only()
    color = terminal and "NO_COLOR" not in os.environ
    if color and sys.platform == "win32" and not (os.environ.get("WT_SESSION") or os.environ.get("TERM")):
        # The old Windows console prints escape codes as text.
        color = False
    # A log file does not wrap; a terminal does.
    width = shutil.get_terminal_size((FULL_WIDTH, 24)).columns if terminal else FULL_WIDTH
    log.info("\n%s\n", render(__version__, width, color))


__all__: typing.List[str] = []
