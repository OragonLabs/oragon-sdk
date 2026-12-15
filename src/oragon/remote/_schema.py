"""Pydantic models as response schemas.

`response_schema=Invoice` (a Pydantic model class) asks for an `Invoice`
back: the class's JSON Schema is what the model is asked to match, and the
checked document is validated into an instance. Works with Pydantic 1 and 2,
and with plain dict schemas, which come back as plain data.
"""

from __future__ import annotations

import typing


def is_model_class(value: typing.Any) -> bool:
    return isinstance(value, type) and (
        hasattr(value, "model_json_schema") or (hasattr(value, "schema") and hasattr(value, "parse_obj"))
    )


def schema_of(value: typing.Any) -> typing.Any:
    """A dict schema for `value`, which may be a dict or a Pydantic class."""
    if not is_model_class(value):
        return value
    if hasattr(value, "model_json_schema"):
        return value.model_json_schema()
    return value.schema()


def build(cls: typing.Any, data: typing.Any) -> typing.Any:
    """`data` as an instance of `cls`; a failure raises ExtractionError."""
    from .._decide import ExtractionError

    try:
        if hasattr(cls, "model_validate"):
            return cls.model_validate(data)
        return cls.parse_obj(data)
    except Exception as exc:  # pydantic's ValidationError differs by version
        raise ExtractionError((str(exc),), repr(data)) from exc
