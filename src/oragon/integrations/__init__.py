"""Use Oragon's client and any OpenAI-compatible server from other frameworks.

Each adapter is its own module and needs its framework installed; nothing
here is imported until you import the adapter.

===============  ==========================================  ==========================
Framework        Gives you                                   Install
===============  ==========================================  ==========================
LangChain        ``OragonChatModel``, ``OragonChat``         ``oragon[langchain]``
Pydantic AI      ``model()``, ``provider()``                 ``oragon[pydantic-ai]``
LlamaIndex       ``OragonLLM``                               ``oragon[llama-index]``
``llm`` CLI      every local server's models, as a plugin    ``oragon[llm]``
Cactus           ``CactusChat``, in this process             ``oragon[cactus]``
===============  ==========================================  ==========================

Each adapter is the module of this package named after its framework's own
import name; the ``llm`` plugin is found by the ``llm`` tool by itself once
both are installed.

Every adapter but Cactus takes ``base_url``: the address of a server that speaks the
OpenAI API (Ollama, LM Studio, LocalAI, Oragon's engine, a cloud API, ...),
or ``"auto"`` to use the first server found running on this machine. With no
``model``, the server's first listed model is used.

LangChain, LlamaIndex and the ``llm`` CLI go through Oragon's client, so
their requests get the same typed errors, checked JSON and tool-call cleanup
as ``Oragon(base_url=...)``, and appear in ``python -m oragon stats``.
Pydantic AI talks to the server through its own OpenAI client, pointed at
the server found.

Cactus is not a server: ``oragon.integrations.cactus`` runs Cactus's
on-device models inside this process, with the same ``generate`` contract.
It turns Cactus's usage counts off unless asked (``telemetry=True``).

Teaching Oragon about another runtime
-------------------------------------

What each runtime supports, and its quirks, is data: one JSON profile per
runtime (see ``oragon/runtimes/profiles/``). A package can add or replace
profiles through the ``oragon.runtimes`` entry-point group. Each entry point
is a callable returning a list of profile dicts::

    # pyproject.toml of your package
    [project.entry-points."oragon.runtimes"]
    myruntime = "my_package.oragon_profiles:profiles"

    # my_package/oragon_profiles.py
    def profiles():
        return [{
            "id": "myruntime",
            "name": "My Runtime",
            "ports": [9000],
            "fingerprint": [{"path": "/my/version", "has_key": "version"}],
            "features": {"json_schema": True, "tool_choice": False},
            "hints": {"get_model": "myruntime fetch {model}"},
        }]

A profile from a plugin replaces a shipped one with the same ``id``. Files
in the folder named by ``$ORAGON_RUNTIME_PROFILES`` win over both, for
trying a change locally. A profile of the wrong shape is skipped with a
warning, never an error.
"""
