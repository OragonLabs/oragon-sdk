"""Ed25519 signature verification, verify only.

The SDK checks that what Oragon publishes for every installed copy (the
wording of messages, announcements, the model catalogue) was signed by
Oragon. The check is the `cryptography` library's (OpenSSL's Ed25519), not
code of our own: it refuses a malformed key or signature, and an `S` at or
above the group order. It never signs and holds no secret.
"""

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Whether `signature` is `public_key`'s signature of `message`."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
    except (InvalidSignature, ValueError):
        return False
    return True
