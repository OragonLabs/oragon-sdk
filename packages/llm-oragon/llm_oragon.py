"""Plugin for the ``llm`` command-line tool, backed by the Oragon SDK.

    llm install llm-oragon
    llm models                                   # e.g. ollama/qwen2.5:1.5b
    llm -m ollama/qwen2.5:1.5b "Name three rivers in Nigeria."

The plugin lives in ``oragon.integrations.llm_plugin``; this module makes it
installable with ``llm install``. ``ORAGON_LLM_DISCOVER=0`` turns the
search for local servers off.
"""

from oragon.integrations.llm_plugin import OragonServerModel, models, register_models

__all__ = ["OragonServerModel", "models", "register_models"]
