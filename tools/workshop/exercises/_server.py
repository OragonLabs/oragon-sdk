"""Which server the exercises talk to: the host's address from WORKSHOP_SERVER
(for example http://192.168.1.10:11434/v1), or a server on this laptop."""

import os

from oragon import Oragon


def connect() -> Oragon:
    return Oragon(
        base_url=os.environ.get("WORKSHOP_SERVER") or "auto",
        model=os.environ.get("WORKSHOP_MODEL") or None,
        api_key=os.environ.get("WORKSHOP_KEY") or None,
    )
