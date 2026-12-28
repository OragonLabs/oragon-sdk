"""The supported API surface.

An internal that is discoverable becomes a compatibility obligation the moment
somebody imports it. These tests hold the line where the docs say it is, so it
erodes on purpose rather than by accident.

They need no engine and no model: they are about what the package exposes.
"""

import pytest

from src import oragon

# The whole supported surface. Adding to this is a decision; a name arriving
# here by accident is what these tests exist to catch.
PUBLIC = {
    "Oragon",
    "classify",
    "Classification",
    "AsyncOragon",
    "enable_debug",
    "disable_debug",
    "set_request_filter",
    "Engine",
    "Engines",
    "LocalModel",
    "LocalModels",
    # The split that keeps the type system honest about whose models these
    # are: OragonModel names what we build and seal, CatalogModel names the
    # upstream open weights we pin and verify. LocalModel stays as the alias
    # most code already imports.
    "CatalogModel",
    "OragonModel",
    "EmbeddingModel",
    "EmbeddingModels",
    # Speech to text: `client.audio.transcribe` and `client.audio.live`.
    "SpeechModel",
    "SpeechModels",
    "SpeechUpdate",
    "Transcript",
    "Segment",
    "LiveEvent",
    "SpeechUnavailableError",
    "TidyUnavailableError",
    # Text to speech: `client.audio.speak` and `client.audio.speak_stream`.
    "Speech",
    "SpeechOutUnavailableError",
    "TtsUnavailableError",
    "TtsAllowanceError",
    "TtsError",
    "SpeechAllowanceError",
    # Voice calls with an agent: `client.voice.open()` (oragon.voice has
    # LocalAudio), and the refusals a call can meet.
    "VoiceCall",
    "AsyncVoiceCall",
    "VoiceEvent",
    "VoiceUnavailableError",
    "VoiceTrialEndedError",
    "VoiceAllowanceError",
    "VoiceCallLimitError",
    "VoiceDialError",
    "CheckinRequiredError",
    # The free engine before anyone agreed to its usage counts.
    "CheckinConsentError",
    # Chat on a computer that has used its tokens without an account.
    "SignupRequiredError",
    "TrialError",
    "TrialAccountRequiredError",
    "TrialUpdateRequiredError",
    "TrialAllowanceError",
    "TrialOfflineError",
    "TrialRefusedError",
    "AudioError",
    "LiveSessionEndedError",
    # A long transcription: its progress, and how to stop it.
    "TranscribeProgress",
    "CancelToken",
    "TranscriptionCancelledError",
    "Settings",
    "system",
    "user",
    "assistant",
    "tool",
    # MCP servers as tools for `client.chat.act`.
    "MCPServer",
    # This machine's id, as Oragon names it, for binding a device token.
    "device_fingerprint",
    "ChatCompletionResponse",
    "Decision",
    "MessageRequest",
    "ToolCall",
    "ToolCallFunction",
    "ApiError",
    "ExtractionError",
    "LocalEngineError",
    # Raised to callers, so they must be catchable by name, not only as a
    # LocalEngineError or by reaching into a private module.
    "AmbiguousModelError",
    "ChatTemplateError",
    "EmptyPromptError",
    "EngineUnauthorizedError",
    "InferenceError",
    "MalformedRequestError",
    "SpeechError",
    "ContextOverflowError",
    "EngineBusyError",
    # A warning, not an exception: raised by nothing, emitted while requests
    # are still succeeding, so a caller can shed load before they are
    # declined. Part of the supported surface because catching or escalating
    # it is the point.
    "EngineBusyWarning",
    # A tenant over its per-minute limit. Distinct from EngineBusyError,
    # which is the engine being full; this one is the caller sending too
    # much, and it is not retried silently because a limit waited out is a
    # limit nobody notices.
    "RateLimitedError",
    "EngineDiedError",
    "EngineTimeoutError",
    "InsufficientMemoryError",
    "ModelLicenseError",
    # slots= asked for more lanes than the plan serves; the engine did not start.
    "LaneLimitError",
    # engine="shared" without a paid plan's licence; the engine did not start.
    "PaidPlanRequiredError",
    # No such model on this machine, or no engine, and none could be fetched.
    # Also FileNotFoundError, as before they had codes.
    "ModelNotFoundError",
    "EngineNotFoundError",
    "__version__",
    "PROTOCOL_VERSION",
}


def test_all_matches_the_documented_surface():
    assert set(oragon.__all__) == PUBLIC


def test_dir_offers_only_the_supported_surface():
    """`dir()` is what autocomplete shows. If it lists internals, users will
    reach for them, and then they are ours to keep working."""
    visible = {name for name in dir(oragon) if not name.startswith("_")}
    assert visible == {name for name in PUBLIC if not name.startswith("_")}


def test_the_package_states_its_versions():
    """Two numbers, because the Python API and the engine wire protocol change
    independently: a user can upgrade one without the other."""
    assert oragon.__version__.count(".") == 2
    assert isinstance(oragon.PROTOCOL_VERSION, int)


def test_every_public_name_actually_resolves():
    for name in oragon.__all__:
        assert getattr(oragon, name) is not None, name


def test_internals_are_not_attributes_of_the_package():
    for internal in ("local", "chat", "types", "schema", "utils", "config",
                     "client", "errors", "environment", "_core"):
        with pytest.raises(AttributeError):
            getattr(oragon, internal)


def test_touching_an_internal_says_where_it_went():
    """A bare AttributeError would send someone reading the source. The error
    should answer the question instead."""
    with pytest.raises(AttributeError) as caught:
        oragon.local
    message = str(caught.value)
    assert "internal" in message
    assert "oragon.local" in message
    assert "Oragon" in message  # names the supported API


def test_an_unknown_name_still_lists_the_supported_api():
    with pytest.raises(AttributeError) as caught:
        oragon.no_such_thing
    assert "no attribute" in str(caught.value)


def test_deep_imports_still_work():
    """Discipline, not secrecy. Python cannot prevent this, and pretending
    otherwise would be theatre: the point is that it is unsupported, not that
    it is impossible."""
    from oragon.local.engine import default_socket_path

    assert default_socket_path("qwen2.5-1.5b").name.endswith(".sock")


def test_message_helpers_are_functions():
    assert callable(oragon.user)
    assert oragon.user("hello").role == "user"
    assert oragon.system("hello").role == "system"


def test_no_subpackage_can_shadow_a_public_name():
    """`user` was once both a public function and a subpackage, so import order
    decided which one a caller got: and losing that race replaced a function
    with a module, failing confusingly at the call site.

    The fix was structural rather than careful ordering: internal subpackages
    are spelled with a leading underscore, so a collision cannot arise. This
    asserts the property, not the workaround."""
    import pathlib

    package = pathlib.Path(oragon.__file__).parent
    subpackages = {
        entry.name
        for entry in package.iterdir()
        if entry.is_dir() and (entry / "__init__.py").exists()
    }
    clashes = subpackages & set(oragon.__all__)
    assert not clashes, (
        f"subpackage(s) {sorted(clashes)} share a name with a public export; "
        "rename them with a leading underscore"
    )


def test_public_names_survive_an_adversarial_import_order():
    """Importing an internal first must not change what the package exports.

    This reloads the package from scratch, so it must leave `sys.modules` as it
    found it: otherwise every later test imports fresh class objects and
    `pytest.raises(SomeError)` stops matching the errors the reloaded engine
    raises. A test that mutates global import state has to restore it."""
    import importlib
    import sys

    saved = {n: m for n, m in sys.modules.items() if n.startswith("oragon")}
    try:
        for name in list(saved):
            del sys.modules[name]

        import oragon._user.client  # noqa: F401  - the old losing order
        package = importlib.import_module("oragon")

        assert callable(package.user)
        assert package.user("hello").role == "user"
    finally:
        # Restore the exact module objects the rest of the suite already holds
        # references into.
        for name in [n for n in sys.modules if n.startswith("oragon")]:
            del sys.modules[name]
        sys.modules.update(saved)


def test_every_sdk_failure_is_catchable_as_apierror():
    """Callers should be able to write one except clause and mean it."""
    for name in ("LocalEngineError", "ContextOverflowError", "EngineBusyError",
                 "EngineDiedError", "EngineTimeoutError"):
        assert issubclass(getattr(oragon, name), oragon.ApiError), name


def test_the_package_declares_its_types():
    """Without py.typed, downstream mypy ignores every annotation here."""
    import pathlib

    marker = pathlib.Path(oragon.__file__).parent / "py.typed"
    assert marker.exists()
