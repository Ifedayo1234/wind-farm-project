"""Settings loaded from the environment and the ``.env`` file.

pydantic-settings reads ``.env`` directly, so no separate dotenv loading step
is required. Real values live in ``.env``, which is git-ignored; the committed
``.env_sample`` records which variables must be set.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FLORIS_CONFIG = PACKAGE_ROOT / "config" / "gch.yaml"


class Settings(BaseSettings):
    """Runtime configuration.

    Environment variables take precedence over ``.env``, which allows CI or a
    shell export to override a developer's local file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-120b"
    groq_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    groq_timeout_s: float = Field(default=30.0, gt=0.0)
    groq_max_retries: int = Field(default=1, ge=0, le=5)

    floris_config: Path = DEFAULT_FLORIS_CONFIG

    logfire_token: SecretStr = SecretStr("")
    logfire_environment: str = "development"
    logfire_console: bool = False
    """Print agent traces to the terminal as well.

    The one way to read a trace without a Logfire account. Off by default because
    it interleaves with the CLI's own output and the dev server's logs.
    """

    @property
    def has_groq_credentials(self) -> bool:
        return bool(self.groq_api_key.get_secret_value().strip())

    @property
    def has_logfire_credentials(self) -> bool:
        """Whether traces will actually be sent anywhere.

        Unlike the Groq key, nothing is gated on this: without it the
        instrumentation is simply inert.
        """
        return bool(self.logfire_token.get_secret_value().strip())

    def require_groq_api_key(self) -> str:
        """Return the API key, or explain precisely what is missing."""
        key = self.groq_api_key.get_secret_value().strip()
        if not key:
            raise MissingCredentialsError(
                "GROQ_API_KEY is not set. Copy .env_sample to .env and add "
                "your key from https://console.groq.com/keys, or export "
                "GROQ_API_KEY in your shell."
            )
        return key


class MissingCredentialsError(RuntimeError):
    """Raised when an LLM call is attempted without an API key."""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()
