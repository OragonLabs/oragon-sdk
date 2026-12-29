"""Environment configuration for the SDK, sourced via pydantic-settings.

One typed object owns every environment variable the SDK reads, so settings are
declared once, validated on load, and discoverable by name instead of being
scattered across `os.environ.get` calls.

Variables use the `ORAGON_` prefix and are matched case-insensitively, so
`ORAGON_API_KEY` and `Oragon_API_KEY` both resolve to `api_key`.

Only the process environment is read by default. A `.env` file is read only
when `ORAGON_ENV_FILE` names one, and even then settings that choose a
program, a library or an endpoint are taken from the real environment only.
"""

import os
import typing

try:
    from pydantic_settings import BaseSettings, DotEnvSettingsSource, SettingsConfigDict
    from pydantic import Field

    _HAS_PYDANTIC_SETTINGS = True
except ImportError:  # pragma: no cover - pydantic v1 environments
    _HAS_PYDANTIC_SETTINGS = False


# Never taken from a `.env` file. A file in whatever directory a program
# happens to start in is not a trust boundary: one of these would run a
# program of its choosing (serve_bin, backends_dir) or send requests, tokens
# and prompts where it chooses (the rest).
_ENV_ONLY = frozenset(
    {
        "serve_bin",
        "backends_dir",
        "socket",
        "server",
        "base_url",
        "gpu_server",
        "server_base_url",
    }
)


def _env_file() -> typing.Optional[str]:
    """The `.env` file the user asked for by name, if any."""
    return os.environ.get("ORAGON_ENV_FILE") or None


if _HAS_PYDANTIC_SETTINGS:

    class _SafeDotEnv(DotEnvSettingsSource):
        # The opted-in `.env` file, minus everything in _ENV_ONLY.
        def __call__(self) -> typing.Dict[str, typing.Any]:
            return {
                key: value
                for key, value in super().__call__().items()
                if key.lower() not in _ENV_ONLY
            }

    class OragonConfig(BaseSettings):
        """Typed view of the SDK's environment."""

        model_config = SettingsConfigDict(
            env_prefix="ORAGON_",
            case_sensitive=False,
            extra="ignore",
        )

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls,
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
        ):
            path = _env_file()
            if path is None:
                return (init_settings, env_settings, file_secret_settings)
            dotenv = _SafeDotEnv(settings_cls, env_file=path, env_file_encoding="utf-8")
            return (init_settings, env_settings, dotenv, file_secret_settings)

        api_key: typing.Optional[str] = None
        """Credential for the hosted API. Unused by the local engine."""

        server: typing.Optional[str] = None
        """Hosted server URL backing `OragonEnvironment.DEFAULT_SERVER`."""

        base_url: typing.Optional[str] = None
        """Explicit base URL, overriding the environment enum when set."""

        model: typing.Optional[str] = None
        """Default GGUF model for the local engine (name or path)."""

        model_dir: typing.Optional[str] = None
        """Directory searched for GGUF files."""

        serve_bin: typing.Optional[str] = None
        """Override for the compiled `serve` binary's location."""

        socket: typing.Optional[str] = None
        """Where the shared engine listens: a socket path, or tcp://host:port."""

        gpu_server: typing.Optional[str] = None
        """A model server to generate from: `host:port`, or `auto` to start one."""

        reproducible: bool = False
        """Reproducible mode: an answer never depends on what was asked before it."""

        answer_cache: typing.Optional[str] = None
        """Answer a question already answered: 'off' (default) or 'auto'."""

        auth_token: typing.Optional[str] = None
        """Shared secret for a network-reachable engine. Unused for socket files."""

        backends_dir: typing.Optional[str] = None
        """Directory of engine backend modules, for runtime-dispatch builds."""

        threads: typing.Optional[int] = None
        """Threads for token generation. Defaults to physical/performance cores."""

        threads_batch: typing.Optional[int] = None
        """Threads for prompt prefill."""

        debug: typing.Optional[str] = None
        """Truthy ("1", "true", "yes", "on") turns on developer logging to
        stderr. The same switch as `oragon.enable_debug()`, for programs
        you cannot edit."""

        banner: typing.Optional[str] = None
        """"0"/"false"/"no"/"off" hides the Oragon Labs banner the SDK logs
        when it starts an engine. NO_COLOR keeps it, without colour."""

        memory_check: typing.Optional[str] = None
        """"0"/"false"/"no"/"off" disables the pre-load memory check that
        declines models the machine has no room for. The check errs
        conservative because the failure it prevents is a swap-frozen
        machine, not an exception."""

        auto_download: typing.Optional[str] = None
        """"0"/"false"/"no"/"off" forbids fetching a missing shipped model on
        first use: the air-gap switch. Unset means on: naming a shipped
        model is the ask, and the SDK fetches exactly that, checks first."""

        # Engine updates between SDK releases: installed by themselves unless
        # this is "tell" (only says there is one) or "0" (neither). In a
        # container nothing is checked unless this is "1" or "tell".
        # `engine_version` keeps exactly that engine, e.g. "0.1.18".
        engine_updates: typing.Optional[str] = None
        engine_version: typing.Optional[str] = None

        server_base_url: typing.Optional[str] = Field(
            default=None, validation_alias="SERVER_BASE_URL"
        )
        """Base URL used by the LangChain wrapper. Unprefixed for compatibility."""

else:  # pragma: no cover - pydantic v1 environments

    class OragonConfig:  # type: ignore[no-redef]
        """Fallback used when pydantic-settings is unavailable.

        Reads the same variables straight from the environment. `.env` files
        (`ORAGON_ENV_FILE`) are not parsed here; install pydantic-settings for that.
        """

        def __init__(self) -> None:
            # Case-folded so this path matches variables the same way
            # pydantic-settings does, including the legacy
            # `Oragon_API_KEY` spelling.
            env = {k.upper(): v for k, v in os.environ.items()}

            def get(name: str) -> typing.Optional[str]:
                return env.get(f"ORAGON_{name}")

            def get_int(name: str) -> typing.Optional[int]:
                raw = get(name)
                try:
                    return int(raw) if raw else None
                except ValueError:
                    return None

            self.api_key = get("API_KEY")
            self.server = get("SERVER")
            self.base_url = get("BASE_URL")
            self.model = get("MODEL")
            self.model_dir = get("MODEL_DIR")
            self.serve_bin = get("SERVE_BIN")
            self.socket = get("SOCKET")
            self.gpu_server = get("GPU_SERVER")
            self.reproducible = (get("REPRODUCIBLE") or "").lower() in ("1", "true", "yes")
            self.answer_cache = (get("CACHE") or None)
            self.auth_token = get("AUTH_TOKEN")
            self.backends_dir = get("BACKENDS_DIR")
            self.threads = get_int("THREADS")
            self.threads_batch = get_int("THREADS_BATCH")
            self.debug = get("DEBUG")
            self.banner = get("BANNER")
            self.memory_check = get("MEMORY_CHECK")
            self.auto_download = get("AUTO_DOWNLOAD")
            self.engine_updates = get("ENGINE_UPDATES")
            self.engine_version = get("ENGINE_VERSION")
            self.server_base_url = env.get("SERVER_BASE_URL")


config = OragonConfig()
"""Process-wide configuration, loaded once at import."""

__all__ = ["OragonConfig", "config"]
