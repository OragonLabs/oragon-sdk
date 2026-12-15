"""The package imports and hands back Oragon's own LlamaIndex class."""

import pytest

pytest.importorskip("llama_index.core")


def test_reexports_the_sdk_class():
    from llama_index.core.llms import CustomLLM
    from oragon.integrations import llama_index as inside

    from llama_index.llms.oragon import OragonLLM

    assert OragonLLM is inside.OragonLLM
    assert issubclass(OragonLLM, CustomLLM)
