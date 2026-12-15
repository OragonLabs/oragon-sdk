"""Runtime profiles: what each model server is known to do, as data.

Every server that speaks the OpenAI API differs in small ways that break
apps: a field it ignores, one it rejects, reasoning text in another place, a
context limit it does not report. Those differences live here as JSON files
in `oragon/runtimes/profiles/`, one per runtime, so fixing one is editing a
file rather than code.

Three sources, later ones winning for the same `id`:

1. the profiles shipped with the package;
2. profiles from installed plugins, through the `oragon.runtimes` entry-point
   group (each entry point is a callable returning a list of profile dicts);
3. `*.json` files in the folder named by `$ORAGON_RUNTIME_PROFILES`, for
   trying a change before sending it upstream.

A feature value is `true` (supported), `false` (not supported: the SDK works
around it) or `null` (unknown: the SDK finds out at run time).
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import typing
from pathlib import Path

from .._logging import logger as _root_logger

log = _root_logger.getChild("runtimes")

#: Every feature a profile may describe, and what the SDK does with each.
FEATURES: typing.Tuple[str, ...] = (
    "json_schema",            # response_format {"type": "json_schema"}
    "json_object",            # response_format {"type": "json_object"}
    "tool_choice",            # "required" or a named function is honoured
    "max_completion_tokens",  # the newer spelling of max_tokens
    "stream_usage",           # stream_options.include_usage
    "responses",              # /v1/responses
    "transcription",          # /v1/audio/transcriptions
    "embeddings",             # /v1/embeddings
    "rerank",                 # /v1/rerank
    "tokenize",               # a /tokenize route for exact token counts
)

_ENV = "ORAGON_RUNTIME_PROFILES"
_GROUP = "oragon.runtimes"


@dataclasses.dataclass(frozen=True)
class Profile:
    """One runtime's known behaviour. Built from a profile file."""

    id: str
    name: str
    ports: typing.Tuple[int, ...] = ()
    hosts: typing.Tuple[str, ...] = ()
    openai_path: str = "/v1"
    fingerprint: typing.Tuple[typing.Mapping[str, typing.Any], ...] = ()
    features: typing.Mapping[str, typing.Optional[bool]] = dataclasses.field(default_factory=dict)
    reasoning_fields: typing.Tuple[str, ...] = ("reasoning", "reasoning_content", "thinking")
    context_source: str = "none"
    disable_thinking: typing.Optional[typing.Mapping[str, typing.Any]] = None
    notes: str = ""
    #: The fingerprint is loose (it matches most servers), so it only counts
    #: on the runtime's own default ports.
    port_only: bool = False
    #: Fix-it lines `python -m oragon doctor` shows for this runtime, by
    #: situation: "get_model" (a model it does not have; `{model}` is filled
    #: in) and "bind_local" (it answers on the network with no key).
    hints: typing.Mapping[str, str] = dataclasses.field(default_factory=dict)

    def supports(self, feature: str) -> typing.Optional[bool]:
        """True, False, or None when nobody knows yet."""
        value = self.features.get(feature)
        return value if isinstance(value, bool) else None


def _as_profile(raw: typing.Any, origin: str) -> typing.Optional[Profile]:
    # A profile is data someone else wrote: anything of the wrong shape is
    # skipped with a log line, never a crash (rule 11).
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not raw["id"]:
        log.warning("skipping a runtime profile without an id in %s", origin)
        return None
    features = raw.get("features") if isinstance(raw.get("features"), dict) else {}
    clean_features = {
        key: value for key, value in features.items()
        if key in FEATURES and (value is None or isinstance(value, bool))
    }
    def strings(key: str, default: typing.Tuple[str, ...] = ()) -> typing.Tuple[str, ...]:
        value = raw.get(key)
        if not isinstance(value, list):
            return default
        return tuple(v for v in value if isinstance(v, str))
    ports = raw.get("ports")
    fingerprint = raw.get("fingerprint")
    disable = raw.get("disable_thinking")
    hints = raw.get("hints") if isinstance(raw.get("hints"), dict) else {}
    return Profile(
        id=raw["id"],
        name=raw.get("name") if isinstance(raw.get("name"), str) else raw["id"],
        ports=tuple(p for p in ports if isinstance(p, int)) if isinstance(ports, list) else (),
        hosts=strings("hosts"),
        openai_path=raw.get("openai_path") if isinstance(raw.get("openai_path"), str) else "/v1",
        fingerprint=tuple(f for f in fingerprint if isinstance(f, dict)) if isinstance(fingerprint, list) else (),
        features=clean_features,
        reasoning_fields=strings("reasoning_fields", ("reasoning", "reasoning_content", "thinking")),
        context_source=raw.get("context_source") if isinstance(raw.get("context_source"), str) else "none",
        disable_thinking=disable if isinstance(disable, dict) else None,
        notes=raw.get("notes") if isinstance(raw.get("notes"), str) else "",
        port_only=raw.get("port_only") is True,
        hints={k: v for k, v in hints.items() if isinstance(k, str) and isinstance(v, str)},
    )


def _read_folder(folder: Path) -> typing.List[Profile]:
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("could not read runtime profile %s: %s", path, exc)
            continue
        profile = _as_profile(raw, str(path))
        if profile is not None:
            found.append(profile)
    return found


def _from_plugins() -> typing.List[Profile]:
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover - 3.8 only
        return []
    try:
        eps = entry_points()
        group = eps.select(group=_GROUP) if hasattr(eps, "select") else eps.get(_GROUP, [])
    except Exception as exc:  # a broken plugin must not break the SDK
        log.warning("could not list runtime plugins: %s", exc)
        return []
    found = []
    for ep in group:
        try:
            items = ep.load()()
        except Exception as exc:
            log.warning("runtime plugin %s failed to load: %s", getattr(ep, "name", ep), exc)
            continue
        for raw in items if isinstance(items, list) else []:
            profile = _as_profile(raw, f"plugin {getattr(ep, 'name', ep)}")
            if profile is not None:
                found.append(profile)
    return found


_lock = threading.Lock()
_cache: typing.Optional[typing.Dict[str, Profile]] = None


def profiles() -> typing.Dict[str, Profile]:
    """Every known runtime profile, by id. Read once per process."""
    global _cache
    with _lock:
        if _cache is None:
            merged: typing.Dict[str, Profile] = {}
            for profile in _read_folder(Path(__file__).parent / "profiles"):
                merged[profile.id] = profile
            for profile in _from_plugins():
                merged[profile.id] = profile
            extra = os.environ.get(_ENV)
            if extra:
                for profile in _read_folder(Path(extra)):
                    merged[profile.id] = profile
            _cache = merged
        return dict(_cache)


def profile(runtime_id: typing.Optional[str]) -> Profile:
    """The profile for `runtime_id`, or the generic one."""
    known = profiles()
    return known.get(runtime_id or "generic") or known.get("generic") or Profile(id="generic", name="OpenAI-compatible server")


def _reset_for_tests() -> None:
    global _cache
    with _lock:
        _cache = None
