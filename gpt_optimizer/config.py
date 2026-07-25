"""Configuration defaults for the GitHub Copilot optimizer runtime."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass


DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_TARGET_MODEL = "gpt-5.6-sol"
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_CONTEXT_TIER = "long_context"
DEFAULT_TIMEOUT = 120.0


class ConfigurationError(ValueError):
    """Raised when optimizer runtime configuration is invalid."""


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime values validated against Copilot model discovery before use."""

    execution_model: str = DEFAULT_MODEL
    target_model: str = DEFAULT_TARGET_MODEL
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    context_tier: str = DEFAULT_CONTEXT_TIER
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_overrides(
        cls,
        *,
        execution_model: str | None = None,
        target_model: str | None = None,
        reasoning_effort: str | None = None,
        context_tier: str | None = None,
        timeout: float | None = None,
    ) -> RuntimeConfig:
        if timeout is None:
            raw_timeout = os.environ.get(
                "OPTIMIZER_TIMEOUT", str(DEFAULT_TIMEOUT)
            )
            try:
                resolved_timeout = float(raw_timeout)
            except ValueError as exc:
                raise ConfigurationError(
                    "OPTIMIZER_TIMEOUT must be a number"
                ) from exc
        else:
            resolved_timeout = timeout
        config = cls(
            execution_model=(
                os.environ.get("OPTIMIZER_MODEL", DEFAULT_MODEL)
                if execution_model is None
                else execution_model
            ),
            target_model=(
                os.environ.get(
                    "OPTIMIZER_TARGET_MODEL", DEFAULT_TARGET_MODEL
                )
                if target_model is None
                else target_model
            ),
            reasoning_effort=(
                os.environ.get(
                    "OPTIMIZER_REASONING_EFFORT",
                    DEFAULT_REASONING_EFFORT,
                )
                if reasoning_effort is None
                else reasoning_effort
            ),
            context_tier=(
                os.environ.get(
                    "OPTIMIZER_CONTEXT_TIER", DEFAULT_CONTEXT_TIER
                )
                if context_tier is None
                else context_tier
            ),
            timeout=resolved_timeout,
        )
        config.validate_inputs()
        return config

    def validate_inputs(self) -> None:
        if not self.execution_model.strip():
            raise ConfigurationError("execution model must not be empty")
        if not self.target_model.strip():
            raise ConfigurationError("target model must not be empty")
        if not self.reasoning_effort.strip():
            raise ConfigurationError("reasoning effort must not be empty")
        if self.context_tier not in {"default", "long_context"}:
            raise ConfigurationError(
                "context tier must be 'default' or 'long_context'"
            )
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ConfigurationError(
                "timeout must be a finite number greater than zero"
            )
