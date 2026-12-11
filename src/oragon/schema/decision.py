import typing

from .chatresponse import ChatCompletionResponse


class Decision:
    """What `chat.decide()` returns: the parsed label and everything behind it.

    `choice` is one of the labels the caller passed, spelled exactly as the
    caller spelled it, or None when the model's text contained no label at
    all. Check `matched` before trusting `choice`, because None and "the
    model said no such thing" are different failures. `text` is the model's
    verbatim reply and `response` the full completion, so nothing is hidden
    behind the parse.
    """

    __slots__ = ("choice", "reason", "matched", "text", "response")

    def __init__(
        self,
        choice: typing.Optional[str],
        reason: str,
        matched: bool,
        text: str,
        response: ChatCompletionResponse,
    ):
        self.choice = choice
        self.reason = reason
        self.matched = matched
        self.text = text
        self.response = response

    def __repr__(self) -> str:
        return (
            f"Decision(choice={self.choice!r}, matched={self.matched}, "
            f"reason={self.reason!r})"
        )
