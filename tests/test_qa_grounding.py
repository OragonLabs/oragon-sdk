"""A question the documents do not cover is refused before anything is written.

Retrieval always returns its best few passages, however poor they are, so
"something came back" has never been evidence that the documents cover the
question. Measured against a staff handbook and a performance note, with no
floor: asked who won the 2018 World Cup, `DocumentQA` answered "France" from
the model's own memory and attached a citation to the handbook. The citation
is what makes that dangerous: it is the mark of an answer somebody checked.

The floor is a distance in meaning, not a score from the ranking in hand: a
hybrid ranking's scores are built from positions, so they read the same for a
question the documents answer and one they have never heard of.
"""

import pytest

from oragon.rag.qa import _MEANING_FLOOR, _close_enough


class Hit:
    def __init__(self, score):
        self.score = score
        self.chunk = None


class Retriever:
    """A retriever that can rank by meaning, and remembers how it was asked."""

    def __init__(self, score=0.9, modes_supported=True):
        self._score = score
        self._modes = modes_supported
        self.asked = []

    def search(self, question, k=4, *, mode=None):
        if mode is not None and not self._modes:
            raise TypeError("search() got an unexpected keyword argument 'mode'")
        self.asked.append((question, k, mode))
        return [] if self._score is None else [Hit(self._score)]


def test_a_close_passage_passes():
    assert _close_enough(Retriever(score=_MEANING_FLOOR + 0.1), "covered?") is True


def test_a_distant_passage_does_not():
    assert _close_enough(Retriever(score=_MEANING_FLOOR - 0.1), "uncovered?") is False


def test_the_floor_itself_passes():
    assert _close_enough(Retriever(score=_MEANING_FLOOR), "exactly at it") is True


def test_nothing_retrieved_is_not_close_enough():
    assert _close_enough(Retriever(score=None), "anything?") is False


def test_the_question_is_judged_by_meaning():
    """Not by the ranking already in hand, whose scores are positions."""
    retriever = Retriever()
    _close_enough(retriever, "how much leave?")
    assert retriever.asked == [("how much leave?", 1, "semantic")]


def test_a_retriever_without_meaning_is_left_alone():
    """Word matching says nothing comparable across questions, so refusing on
    it would turn a question phrased differently into "not covered"."""
    assert _close_enough(Retriever(modes_supported=False), "anything?") is True


def test_a_retriever_that_fails_is_left_alone():
    class Broken:
        def search(self, *args, **kwargs):
            raise RuntimeError("no embedding model")

    assert _close_enough(Broken(), "anything?") is True


def test_a_score_that_is_not_a_number_is_left_alone():
    class Odd(Retriever):
        def search(self, question, k=4, *, mode=None):
            hit = Hit(None)
            hit.score = "high"
            return [hit]

    assert _close_enough(Odd(), "anything?") is True


@pytest.mark.parametrize("floor", [_MEANING_FLOOR])
def test_the_floor_sits_between_what_was_measured(floor):
    """Covered questions scored 0.50 to 0.74, uncovered ones 0.29 to 0.46.

    This fails if someone moves the floor outside the gap those measurements
    left, which is the only thing that makes the number defensible.
    """
    assert 0.465 <= floor <= 0.495
