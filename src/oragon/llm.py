"""The LangChain adapter, at the import path it has always had.

Install with ``pip install "oragon[langchain]"``. The classes live in
``oragon.integrations.langchain``; see there. Both work against any server
that speaks the OpenAI API (``base_url=``), Oragon's engine included.
"""

from .integrations.langchain import OragonChat, OragonChatModel

__all__ = ["OragonChat", "OragonChatModel"]
