"""Put a text under one of your labels, or under none of them.

    from oragon import Oragon, classify

    client = Oragon(base_url="http://localhost:11434/v1", model="qwen2.5:1.5b")
    result = classify(client, "My card was stolen yesterday",
                      ["card_lost", "card_stolen", "billing"])
    result.label        # "card_stolen", or None when no label fits
    result.confidence   # 0.97, when the server reports token probabilities

Works on Oragon's engine and on any server that speaks the OpenAI API.
"""

import copy
import math
import typing
import weakref

from .local.errors import FeatureUnsupportedError, MalformedRequestError
from .schema.decision import Decision

#: The label the model gives when none of yours fits. Reserved: none of your
#: own labels may be spelled this way while `allow_none` is on.
NONE_LABEL = "NONE"

_NONE_DESCRIPTION = "none of the other labels fits the text"

# Servers that refused a request asking for token probabilities. Asked once,
# never again, so a refusal costs one extra round in the life of a client.
_NO_LOGPROBS: "weakref.WeakSet[typing.Any]" = weakref.WeakSet()


class Classification(typing.NamedTuple):
    """What `classify` returns.

    - `label`: one of your labels, spelled as you spelled it, or None when
      the model chose none of them (with `allow_none`) or its answer matched
      no label at all.
    - `confidence`: how likely the model thought its answer was, from 0 to
      1, read from the token probabilities when the server reports them.
      None when it does not.
    - `decision`: the full `Decision` behind it: the model's own words and
      the response, so nothing is hidden behind the label.
    """

    label: typing.Optional[str]
    confidence: typing.Optional[float]
    decision: Decision


class _LogprobTap:
    """The client's connection, asking for token probabilities on chat calls
    and keeping what comes back, by response id."""

    def __init__(self, transport: typing.Any):
        self._inner = transport
        self.records: typing.Dict[str, typing.Any] = {}
        self.last: typing.Any = None

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self._inner, name)

    def post_json(self, path: str, payload: typing.Any, model: typing.Optional[str] = None) -> typing.Any:
        if path == "/chat/completions" and isinstance(payload, dict):
            payload = {**payload, "logprobs": True}
        body = self._inner.post_json(path, payload, model)
        if path == "/chat/completions" and isinstance(body, dict):
            choices = body.get("choices")
            first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            logprobs = first.get("logprobs") if isinstance(first.get("logprobs"), dict) else None
            content = logprobs.get("content") if logprobs is not None else None
            if isinstance(content, list):
                self.last = content
                if isinstance(body.get("id"), str):
                    self.records[body["id"]] = content
        return body


def _tapped(chat: typing.Any) -> typing.Tuple[typing.Any, typing.Optional[_LogprobTap]]:
    """A copy of a server chat client that asks for token probabilities, or
    the client itself where that cannot be asked."""
    from .remote.client import RemoteChatClient

    transport = getattr(chat, "_transport", None)
    if not isinstance(chat, RemoteChatClient) or transport is None or transport in _NO_LOGPROBS:
        return chat, None
    tap = _LogprobTap(transport)
    clone = copy.copy(chat)
    clone._transport = tap
    return clone, tap


def _token_logprobs(decision: Decision, tap: typing.Optional[_LogprobTap]) -> typing.Optional[typing.List[typing.Any]]:
    response = decision.response
    choices = getattr(response, "choices", None) or []
    own = getattr(choices[0], "logprobs", None) if choices else None
    if isinstance(own, dict) and isinstance(own.get("content"), list):
        return own["content"]
    if isinstance(own, list):
        return own
    if tap is None:
        return None
    found = tap.records.get(getattr(response, "id", None) or "")
    return found if found is not None else tap.last


def _confidence(decision: Decision, labels: typing.Sequence[str], tap: typing.Optional[_LogprobTap]) -> typing.Optional[float]:
    """The probability the model gave the label it wrote: the product of the
    probabilities of the tokens that spell it."""
    if not decision.matched or decision.choice is None:
        return None
    tokens = _token_logprobs(decision, tap)
    if not tokens:
        return None
    from ._decide import _needle

    pieces: typing.List[typing.Tuple[int, int, float]] = []
    text = ""
    for item in tokens:
        if not isinstance(item, dict) or not isinstance(item.get("token"), str):
            return None
        logprob = item.get("logprob")
        if not isinstance(logprob, (int, float)) or isinstance(logprob, bool):
            return None
        pieces.append((len(text), len(text) + len(item["token"]), float(logprob)))
        text += item["token"]
    # Past any reasoning the model wrote first.
    begin = text.rfind("</think>")
    begin = begin + len("</think>") if begin >= 0 else 0
    found = _needle(tuple(labels)).search(text, begin)
    if found is None or found.group(1).upper() != decision.choice.upper():
        return None
    total = sum(lp for start, end, lp in pieces if start < found.end() and end > found.start())
    return max(0.0, min(1.0, math.exp(total)))


def classify(
    client: typing.Any,
    text: str,
    labels: typing.Sequence[str],
    *,
    allow_none: bool = True,
    descriptions: typing.Optional[typing.Mapping[str, str]] = None,
    model: typing.Optional[str] = None,
) -> Classification:
    """Put `text` under one of `labels`, or under none of them.

    - `client`: an `Oragon` client, on the engine or built with `base_url=`.
    - `labels`: the labels to choose from, at least two (one is enough with
      `allow_none`).
    - `allow_none`: let the model answer that no label fits, instead of
      forcing the nearest one. The label is then None. `NONE` is kept for
      this, so none of your labels may be spelled that way.
    - `descriptions`: a one-line description per label of when it applies.
      They help a model tell close labels apart ("card lost" versus "card
      stolen").
    - `model`: the model to ask; the client's model when left out.

    The answer is read greedily and kept short, so a classification is fast
    and repeatable.
    """
    names = [str(label) for label in labels]
    if allow_none and any(name.strip().upper() == NONE_LABEL for name in names):
        raise ValueError(
            f"{NONE_LABEL!r} is the label kept for 'none of these' while allow_none is on; "
            "rename your label, or pass allow_none=False"
        )
    if len(names) < (1 if allow_none else 2):
        raise ValueError("classify needs at least two labels (one is enough with allow_none=True)")
    described = {str(key): str(value) for key, value in (descriptions or {}).items()}
    unknown = [key for key in described if key not in names]
    if unknown:
        raise ValueError(f"descriptions name labels that are not in labels: {', '.join(unknown)}")

    choices: typing.Union[typing.List[str], typing.Dict[str, str]]
    if described or allow_none:
        choices = {name: described.get(name, "") for name in names}
        if allow_none:
            choices[NONE_LABEL] = _NONE_DESCRIPTION
    else:
        choices = names
    asked = names + ([NONE_LABEL] if allow_none else [])
    request: typing.Dict[str, typing.Any] = {
        "model": model,
        "messages": [{"role": "user", "content": str(text)}],
        "response_format": {"type": "choice", "choices": choices, "reason": False},
    }

    chat = getattr(client, "chat", client)
    tapped, tap = _tapped(chat)
    if tap is None:
        decision = chat.generate(**request)
    else:
        try:
            decision = tapped.generate(**request)
        except (MalformedRequestError, FeatureUnsupportedError):
            # A server that will not report token probabilities: answer
            # without them, and do not ask it again.
            _NO_LOGPROBS.add(tap._inner)
            tap = None
            decision = chat.generate(**request)

    label = decision.choice if decision.matched and decision.choice != NONE_LABEL else None
    return Classification(label=label, confidence=_confidence(decision, asked, tap), decision=decision)


__all__ = ["Classification", "NONE_LABEL", "classify"]
