"""Plain instructions for servers that are not Oragon's engine.

On Oragon's engine the SDK sends an intent ("answer with one of these
labels", "reply with JSON matching this schema") and the engine words it
itself. Any other server needs the words in the request, so these are short,
plain sentences anyone could write. They state the contract and nothing
more; the SDK checks every reply against it afterwards.
"""

from __future__ import annotations

import json
import typing


def _labels(directive: typing.Mapping[str, typing.Any]) -> typing.List[str]:
    labels = directive.get("labels")
    return [str(label) for label in labels] if isinstance(labels, list) else []


def _choice(directive: typing.Mapping[str, typing.Any]) -> str:
    labels = _labels(directive)
    lines = ["Answer with one of these labels: " + ", ".join(labels) + "."]
    descriptions = directive.get("descriptions")
    if isinstance(descriptions, dict) and descriptions:
        lines.append("What each label means:")
        lines.extend(f"- {label}: {descriptions.get(label, '')}".rstrip(": ") for label in labels)
    if directive.get("reason", True):
        lines.append("Start your reply with the label, then give a short reason after it.")
    else:
        lines.append("Reply with the label only, and nothing else.")
    return "\n".join(lines)


def _json(directive: typing.Mapping[str, typing.Any]) -> str:
    text = "Reply with one JSON value and nothing else: no explanation and no code fences."
    schema = directive.get("schema")
    if isinstance(schema, dict) and schema:
        text += " It must match this JSON Schema:\n" + json.dumps(schema, separators=(",", ":"))
    return text


def system_text(directive: typing.Optional[typing.Mapping[str, typing.Any]]) -> typing.Optional[str]:
    """Words for a request-level directive, added to the system turn."""
    if not isinstance(directive, dict):
        return None
    kind = directive.get("kind")
    if kind == "choice":
        return _choice(directive)
    if kind == "json":
        return _json(directive)
    if kind == "grounded":
        sources = directive.get("sources", "")
        example = directive.get("example", "[1]")
        return (
            f"Answer using only the numbered sources below, and cite the sources you used like {example}. "
            f"If the sources do not contain the answer, reply with exactly NO_ANSWER.\n\n{sources}"
        )
    return None


def message_text(directive: typing.Optional[typing.Mapping[str, typing.Any]]) -> str:
    """Words for a directive sent as a user turn (a follow-up round)."""
    if not isinstance(directive, dict):
        return ""
    kind = directive.get("kind")
    labels = ", ".join(_labels(directive))
    if kind == "choice_strict":
        return f"Reply with only one of these labels and nothing else: {labels}."
    if kind == "choice_recheck":
        return (
            "Check your answer. Think it through step by step, then end with "
            f"'VERDICT: ' followed by one of these labels: {labels}."
        )
    if kind == "json_retry":
        errors = directive.get("errors")
        listed = "\n".join(f"- {e}" for e in errors) if isinstance(errors, list) else ""
        return "Your reply did not match the required format:\n" + listed + "\nReply again with corrected JSON only."
    if kind == "tool_retry":
        return (
            "Your tool call could not be read. Call the tool again with valid JSON "
            "arguments, or answer in plain text if no tool is needed."
        )
    if kind == "tool_required":
        name = directive.get("name")
        target = f"the {name} tool" if isinstance(name, str) and name else "one of the tools"
        return f"You must call {target} now. Reply with the tool call only."
    return ""
