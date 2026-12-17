"""What this build is, and what it promises.

Two numbers, because two things change independently: the Python API a caller
writes against, and the wire protocol the SDK speaks to the engine. A user can
upgrade one without the other (the engine may be installed by a package
manager, or already running as a service), so they are versioned separately.

See VERSIONING.md for what each number obliges us to.
"""

import typing

__version__: str = "0.1.10"
"""This package's version. See VERSIONING.md for what a change to it means."""

PROTOCOL_VERSION: int = 1
"""The engine wire protocol this SDK speaks.

Bumped only for a change a peer cannot ignore: a removed event, a renamed
field, a different meaning for an existing one. Adding a new optional field or
a new message type does not bump it, because an older peer ignoring something
new is exactly what the protocol is designed to survive.
"""


def _installed_version() -> typing.Optional[str]:
    """The version recorded at install time, if this is an installed package.

    Preferred over the literal above when they disagree: an editable install
    from a checkout can be ahead of, or behind, whatever the metadata says, and
    the metadata is what a user's dependency resolver acted on.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("oragon")
    except (ImportError, PackageNotFoundError):
        return None


__all__ = ["__version__", "PROTOCOL_VERSION"]
