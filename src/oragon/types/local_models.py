"""Names of the models available to the local engine.

Two kinds of name live here, and the split is the point. `OragonModel` is for
models Oragon Labs builds and seals itself. `CatalogModel` is upstream open
weights that this SDK pins to an immutable commit, verifies by hash, and
measures: a convenience and a guarantee, never a claim of ownership. Anything not in either is named
directly as `"org/repo"` or `"org/repo:quantization"` and runs on the same
terms.

A catalog name is matched as a filename prefix, so `"qwen2.5-1.5b"` resolves
`qwen2.5-1.5b-instruct-q4_k_m.gguf`. No name here may be a prefix of another,
which is why the 8B entry carries a `-standard` suffix: a bare family-and-size
name would also match any sibling with another suffix, and prefix resolution
would silently pick one of them. Everything past the family and size is
packaging (the `-instruct` tag, the quantization) and stays out of these
constants: it describes the file on disk, not the model you asked for.

`LocalModel` gives autocomplete at the call site; `LocalModels` types the
parameter. Plain strings rather than an enum, so they format, glob and compare
as the paths the engine expects.
"""

import typing


class OragonModel:
    """Models Oragon Labs builds and seals itself.

    Everything in `CatalogModel` below is an open-weight model published by
    someone else, which this SDK pins, verifies and measures on your behalf.
    """


class CatalogModel:
    """Open-weight models this SDK pins, verifies and tests, published by others.

    Every entry is a permissively licensed model published by someone else.
    Naming one here buys three things a raw repository reference does not: a
    quantization chosen against the accuracy suite rather than by default, a
    SHA-256 pinned to an immutable upstream commit, and a name that stays
    stable if upstream reorganises. It buys no exclusivity: the same weights
    are a public download, and anything else published as GGUF runs here too
    by naming it `"org/repo"` or `"org/repo:quantization"`.
    """

    PHI_4_MINI = "phi-4-mini"
    PHI_4_14B = "phi-4-14b"
    """Dense 14B for 16-32 GB machines. Strong reasoning; no tool calling."""
    QWEN2_5_0_5B = "qwen2.5-0.5b"
    QWEN2_5_1_5B = "qwen2.5-1.5b"
    QWEN3_0_6B = "qwen3-0.6b"
    """Tiny and fast; built for tool calls and structured output."""
    QWEN3_1_7B = "qwen3-1.7b"
    """1.7B for any machine: the smallest Qwen3 that chooses tools and fills
    their arguments reliably. Reasons before it answers when asked to."""
    QWEN3_4B = "qwen3-4b"
    """4B for 8 GB machines and up. Reasons before it answers, and calls tools."""
    QWEN3_8B = "qwen3-8b-standard"
    """8B for 12 GB machines and up. The strongest model that fits a laptop."""
    QWEN3_30B_A3B = "qwen3-30b-a3b"
    """Mixture-of-experts: 30B parameters, ~3B active per token. Server-grade."""


#: Kept as the name most code already imports. It points at the *catalog*
#: (upstream weights) because that is what it has always contained;
#: `OragonModel` above is where Oragon's own models are listed.
LocalModel = CatalogModel


LocalModels = typing.Union[
    str,
    typing.Literal[
        "phi-4-mini",
        "phi-4-14b",
        "qwen2.5-0.5b",
        "qwen2.5-1.5b",
        "qwen3-0.6b",
        "qwen3-1.7b",
        "qwen3-4b",
        "qwen3-8b-standard",
        "qwen3-30b-a3b",
    ],
]
"""A model name this parameter accepts. Any of:

- a catalog name: `"qwen2.5-0.5b"` (see `CatalogModel`);
- an upstream repository: `"Qwen/Qwen2.5-0.5B-Instruct-GGUF"`, or
  `"Qwen/Qwen2.5-0.5B-Instruct-GGUF:q8_0"` to choose the quantization;
  without a tag the same q4_k_m the catalog uses at every size;
- any other GGUF name or path already on this machine.
"""


class EmbeddingModel:
    """The embedding models available on this machine.

    An embedding model turns text into a vector, which is how retrieval finds
    a passage that answers the question without repeating its words. They are
    a different kind of model from the ones above (they generate nothing),
    and are named apart so the two can never be passed to each other's
    parameter by accident.

    The engine loads one alongside the model it generates with; both stay
    resident, and an embedding model is small enough that the pairing costs
    tens of megabytes rather than gigabytes.
    """

    EMBED_SMALL = "embed-small"
    """384-dimensional, ~37 MB, English. The default: fast enough that
    embedding a document set is not something you plan around."""
    EMBED_BASE = "embed-base"
    """768-dimensional, ~146 MB, English, and reads up to 8192 tokens at a
    time. Better recall on long or subtly-worded passages."""


EmbeddingModels = typing.Union[
    str,
    typing.Literal["embed-small", "embed-base"],
]
"""A shipped embedding model name, or any other GGUF name or path."""

class SpeechModel:
    """Speech-to-text models: audio in, text out.

    A different kind of model from the ones above (it hears rather than
    generates), named apart so the two can never be passed to each other's
    parameter by accident. The engine keeps one resident beside the model it
    generates with, and loads it on the first transcription.
    """

    ENGLISH_V2 = "oragon-speech-english-v2"
    """Oragon's English model that transcribes while someone speaks, so the
    text comes about as fast after a long take as after a short one.
    Downloaded on first use; a copy installed under its earlier name,
    `speech-english-v2`, is used as it is. A call that names no model uses
    Oragon's default speech model (`oragon models` shows it), and keeps using
    the one a machine took up until you download another."""

    ENGLISH = "speech-english"
    """The first-generation English model, withdrawn: it can no longer be
    downloaded. Kept so code that names it still runs, on a copy already on
    the machine (started with `ORAGON_SPEECH_MODEL`). Use `ENGLISH_V2`."""


SpeechModels = typing.Union[str, typing.Literal["oragon-speech-english-v2", "speech-english-v2", "speech-english"]]
"""A speech model name; `oragon models` lists Oragon's."""

__all__ = [
    "CatalogModel",
    "EmbeddingModel",
    "EmbeddingModels",
    "LocalModel",
    "LocalModels",
    "OragonModel",
    "SpeechModel",
    "SpeechModels",
]
