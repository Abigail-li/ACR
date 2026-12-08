"""Configuration helpers for API and local language-model backends."""

from __future__ import annotations

import os
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass, field
from typing import Literal

try:
    from dotenv import load_dotenv
except ImportError:  # The environment can still be configured by the shell.
    load_dotenv = None


if load_dotenv is not None:
    load_dotenv()


ProviderType = Literal["api", "local"]


@dataclass(slots=True)
class LLMConfig:
    """Runtime settings for an OpenAI-compatible or Transformers model."""

    provider_type: ProviderType = "api"
    provider: str = "openai"
    model_name: str = "gpt-4o"
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    local_model_path: str | None = None
    temperature: float = 0.7
    max_new_tokens: int = 1024
    top_p: float = 0.9
    timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 2.0

    def __post_init__(self) -> None:
        self.provider = self.provider.lower()
        provider = self.provider
        env_prefix = {
            "openai": "OPENAI",
            "claude": "CLAUDE",
            "qwen": "QWEN",
            "gemini": "GEMINI",
        }.get(provider)

        if env_prefix:
            self.api_key = self.api_key or os.getenv(f"{env_prefix}_API_KEY")
            self.api_base = self.api_base or os.getenv(f"{env_prefix}_API_BASE")
        self.local_model_path = self.local_model_path or os.getenv("LOCAL_MODEL_PATH")

    def validate(self) -> None:
        """Raise a useful error for an incomplete configuration."""
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if self.provider_type == "api" and not self.api_key:
            raise ValueError(
                f"Missing API key for provider {self.provider!r}. "
                "Set the provider-specific environment variable or pass --*-api-key."
            )
        if self.provider_type == "local" and self.provider == "transformers":
            if not self.local_model_path:
                raise ValueError("local_model_path is required for Transformers inference")


def add_llm_arguments(
    parser: ArgumentParser,
    prefix: str,
    *,
    default_provider_type: ProviderType,
    default_provider: str,
    default_model: str,
    default_temperature: float,
    default_max_tokens: int = 1024,
) -> None:
    """Add one consistently named group of model arguments to a parser."""
    option = prefix.replace("_", "-")
    group = parser.add_argument_group(f"{prefix.replace('_', ' ').title()} model")
    group.add_argument(
        f"--{option}-provider-type",
        choices=("api", "local"),
        default=default_provider_type,
    )
    group.add_argument(f"--{option}-provider", default=default_provider)
    group.add_argument(f"--{option}-model", default=default_model)
    group.add_argument(f"--{option}-api-key")
    group.add_argument(f"--{option}-api-base")
    group.add_argument(f"--{option}-local-model-path")
    group.add_argument(
        f"--{option}-temperature", type=float, default=default_temperature
    )
    group.add_argument(
        f"--{option}-max-tokens", type=int, default=default_max_tokens
    )


def config_from_args(args: Namespace, prefix: str) -> LLMConfig:
    """Build :class:`LLMConfig` from arguments added by ``add_llm_arguments``."""
    return LLMConfig(
        provider_type=getattr(args, f"{prefix}_provider_type"),
        provider=getattr(args, f"{prefix}_provider"),
        model_name=getattr(args, f"{prefix}_model"),
        api_key=getattr(args, f"{prefix}_api_key"),
        api_base=getattr(args, f"{prefix}_api_base"),
        local_model_path=getattr(args, f"{prefix}_local_model_path"),
        temperature=getattr(args, f"{prefix}_temperature"),
        max_new_tokens=getattr(args, f"{prefix}_max_tokens"),
    )
