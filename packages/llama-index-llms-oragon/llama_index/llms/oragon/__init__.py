"""LlamaIndex LLM backed by the Oragon SDK.

    from llama_index.llms.oragon import OragonLLM

    llm = OragonLLM(base_url="auto")      # the server running on this machine
    print(llm.complete("Name one primary color."))

The class lives in ``oragon.integrations.llama_index``; this package makes
it installable under LlamaIndex's own naming.
"""

from oragon.integrations.llama_index import OragonLLM

__all__ = ["OragonLLM"]
