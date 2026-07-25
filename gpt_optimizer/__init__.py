"""GitHub Copilot-powered prompt optimization."""

from .models import (
    CandidateEvaluation,
    CanonicalMode,
    ChatMessage,
    CriterionEvaluation,
    EvaluationCase,
    EvaluationMetadata,
    ModeSelection,
    OptimizeRequest,
    OptimizeResponse,
    OptimizerMode,
    PresetCheck,
    Role,
)
from .optimizer import (
    LowConfidenceRoutingError,
    optimize_from_request,
    optimize_prompt,
)
from .runtime import (
    CopilotRuntimeError,
    RuntimeConfigurationError,
    RuntimeResponseError,
)

__all__ = [
    "CandidateEvaluation",
    "CanonicalMode",
    "ChatMessage",
    "CopilotRuntimeError",
    "CriterionEvaluation",
    "EvaluationCase",
    "EvaluationMetadata",
    "LowConfidenceRoutingError",
    "ModeSelection",
    "OptimizeRequest",
    "OptimizeResponse",
    "OptimizerMode",
    "PresetCheck",
    "Role",
    "RuntimeConfigurationError",
    "RuntimeResponseError",
    "optimize_from_request",
    "optimize_prompt",
]
