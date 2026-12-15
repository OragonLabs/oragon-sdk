"""Model servers the SDK can talk to, and what each can do.

    from oragon.runtimes import discover, probe

    for server in discover():          # every server answering on this machine
        print(server.name, server.base_url, server.models)
        print(probe(server).lacks())   # what it is known not to do

Runtime quirks are data: see `oragon/runtimes/profiles/` and
`docs/runtimes.md` for how to add or fix a runtime.
"""

from ._discover import Server, discover, identify, resolve
from ._probe import Capabilities, probe
from ._profiles import FEATURES, Profile, profile, profiles

__all__ = [
    "Capabilities",
    "FEATURES",
    "Profile",
    "Server",
    "discover",
    "identify",
    "probe",
    "profile",
    "profiles",
    "resolve",
]
