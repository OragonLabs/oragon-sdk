"""The package imports and hands back Oragon's own LangChain classes."""

import pytest

pytest.importorskip("langchain_core")


def test_reexports_the_sdk_classes():
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.language_models.llms import LLM
    from oragon.integrations import langchain as inside

    import langchain_oragon

    assert langchain_oragon.ChatOragon is inside.OragonChatModel
    assert langchain_oragon.OragonChat is inside.OragonChat
    assert issubclass(langchain_oragon.ChatOragon, BaseChatModel)
    assert issubclass(langchain_oragon.OragonChat, LLM)
