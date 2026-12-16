"""LangChain models backed by the Oragon SDK.

    from langchain_oragon import ChatOragon

    chat = ChatOragon(base_url="auto")          # the server running on this machine
    print(chat.invoke("Name one primary color.").content)

The classes live in ``oragon.integrations.langchain``; this package makes
them installable and listable on their own. ``ChatOragon`` is the name
LangChain's own packages use for a chat model; it is ``OragonChatModel``.
"""

from oragon.integrations.langchain import OragonChat, OragonChatModel, to_openai_messages

ChatOragon = OragonChatModel

__version__ = "0.1.0"

__all__ = ["ChatOragon", "OragonChat", "OragonChatModel", "to_openai_messages"]
