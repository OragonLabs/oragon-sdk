"""Any model server that speaks the OpenAI API, behind Oragon's client.

`Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")` talks to
Ollama; `base_url="auto"` finds a running server on this machine. Nothing is
downloaded, no licence is involved and nothing is sent to Oragon: the
requests go to the server you named and nowhere else.
"""

from .client import RemoteChatClient
from ._transport import Transport

__all__ = ["RemoteChatClient", "Transport"]
