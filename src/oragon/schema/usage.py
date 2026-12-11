"""Typed token accounting for a completion."""

import typing


class Usage(typing.Dict[str, typing.Any]):
    """Token and timing accounting for one completion.

    A dict with named accessors: `usage["prompt_tokens"]` and
    `usage.prompt_tokens` are the same value, so it prints, serializes and
    compares like the plain dict it always was, while autocomplete knows
    the fields. Fields the serving engine did not report read as None.

    Local engines report more than hosted ones: cache and speculative-
    decoding effectiveness (`cached_tokens`, `accepted_draft_tokens`) and
    per-phase timing (`prefill_ms`, `generation_ms`, `tokens_per_second`).
    """

    @property
    def prompt_tokens(self) -> typing.Optional[int]:
        """Tokens in the rendered prompt."""
        return self.get("prompt_tokens")

    @property
    def completion_tokens(self) -> typing.Optional[int]:
        """Tokens generated."""
        return self.get("completion_tokens")

    @property
    def total_tokens(self) -> typing.Optional[int]:
        """Prompt plus completion."""
        return self.get("total_tokens")

    @property
    def cached_tokens(self) -> typing.Optional[int]:
        """Prompt tokens answered from cache instead of recomputed.

        Watch this climb across the turns of a conversation or agent loop:
        it is the prompt-reuse feature working.
        """
        return self.get("cached_tokens")

    @property
    def served_from(self) -> typing.Optional[str]:
        """Which cache answered this, when one did.

        None means the model wrote this answer. A string names the cache that
        served it instead, so an application that needs a fresh answer can
        tell, rather than having to trust that it got one.
        """
        return self.get("served_from")

    @property
    def accepted_draft_tokens(self) -> typing.Optional[int]:
        """Completion tokens drafted by `draft_model` and accepted.

        0 when speculative decoding is off or never paid for itself.
        """
        return self.get("accepted_draft_tokens")

    @property
    def proposed_draft_tokens(self) -> typing.Optional[int]:
        """Completion tokens `draft_model` proposed, accepted or not.

        The denominator for the acceptance rate. 0 means the draft never
        proposed anything (it was too unsure of this continuation to be worth
        a decode), which is a different situation from proposing and missing,
        and wants a different fix.
        """
        return self.get("proposed_draft_tokens")

    @property
    def prefill_ms(self) -> typing.Optional[float]:
        """Time reading the prompt, in milliseconds."""
        return self.get("prefill_ms")

    @property
    def generation_ms(self) -> typing.Optional[float]:
        """Time generating the reply, in milliseconds."""
        return self.get("generation_ms")

    @property
    def tokens_per_second(self) -> typing.Optional[float]:
        """Generation speed over the reply's tokens."""
        return self.get("tokens_per_second")


__all__ = ["Usage"]
