"""Pydantic models for Simple and Advanced prompt optimization."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, JsonValue


class Role(str, Enum):
    user = "user"
    assistant = "assistant"


class OptimizerMode(str, Enum):
    """Stable public values mapped to the canonical product modes."""

    instant = "instant"
    default = "default"
    pro = "pro"


class CanonicalMode(str, Enum):
    simple = "Simple"
    advanced = "Advanced"


class PresetCheck(str, Enum):
    conflicting_instructions = "conflicting_instructions"
    ambiguity = "ambiguity"
    output_format = "output_format"


class ChatMessage(BaseModel):
    role: Role
    content: str


class EvaluationCase(BaseModel):
    """A representative input and explicit criteria for Advanced mode."""

    input: JsonValue
    criteria: list[str] = Field(min_length=1)
    reference_output: JsonValue | None = None
    annotations: dict[str, JsonValue] | None = None


class Issues(BaseModel):
    has_issues: bool
    issues: List[str]

    @classmethod
    def no_issues(cls) -> Issues:
        return cls(has_issues=False, issues=[])


class FewShotIssues(Issues):
    rewrite_suggestions: List[str] = Field(default_factory=list)

    @classmethod
    def no_issues(cls) -> FewShotIssues:
        return cls(has_issues=False, issues=[], rewrite_suggestions=[])


class DevRewriteOutput(BaseModel):
    new_developer_message: str
    changes: List[str] = Field(default_factory=list)


class MessagesOutput(BaseModel):
    messages: list[ChatMessage]


class RouterOutput(BaseModel):
    mode: CanonicalMode
    confidence: float = Field(ge=0, le=1)
    reason: str
    managed_backend_recommended: bool = False


class SyntheticCasesOutput(BaseModel):
    cases: list[EvaluationCase] = Field(min_length=1)
    rationale: str


class CandidateOutput(BaseModel):
    candidate_prompt: str
    changes: list[str] = Field(default_factory=list)


class CriterionEvaluation(BaseModel):
    criterion: str
    score: float = Field(ge=0, le=100)
    critical: bool = False
    finding: str


class CandidateEvaluation(BaseModel):
    candidate: str
    aggregate_score: float = Field(ge=0, le=100)
    criteria: list[CriterionEvaluation] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class GraderOutput(BaseModel):
    evaluation: CandidateEvaluation


class SelectorOutput(BaseModel):
    selected_candidate: str
    confirmed: bool
    reason: str


class ModeSelection(BaseModel):
    requested_mode: OptimizerMode
    selected_mode: CanonicalMode
    explicit: bool
    confidence: float = Field(ge=0, le=1)
    reason: str
    provisional: bool = False
    managed_backend_recommended: bool = False


class EvaluationMetadata(BaseModel):
    cases: list[EvaluationCase] = Field(default_factory=list)
    case_source: str = "provided"
    baseline_evaluation: CandidateEvaluation | None = None
    candidate_evaluations: list[CandidateEvaluation] = Field(default_factory=list)
    grader_findings: list[str] = Field(default_factory=list)
    cycle_count: int = Field(default=0, ge=0, le=2)
    selected_candidate: str = "original"
    stop_reason: str = ""
    provisional: bool = False


class OptimizeRequest(BaseModel):
    developer_message: str
    messages: List[ChatMessage] = Field(
        default_factory=lambda: [ChatMessage(role=Role.user, content="")]
    )
    model_name: str = "gpt-5.6-sol"
    optimizer_mode: OptimizerMode = OptimizerMode.default
    tools: list[dict[str, JsonValue]] = Field(default_factory=list)
    optimizing_for: str = "gpt-5.6-sol"
    preset_check: Optional[PresetCheck] = None
    requested_changes: Optional[str] = None
    evaluation_cases: list[EvaluationCase] = Field(default_factory=list)
    reasoning_effort: str = "high"
    context_tier: str = "long_context"
    timeout: float = Field(default=120.0, gt=0)


class Comment(BaseModel):
    kind: str
    reason: str
    location: Optional[dict] = None


class OptimizeResponse(BaseModel):
    """Existing response fields plus additive routing and evaluation evidence."""

    comments: List[Comment] = Field(default_factory=list)
    issues_found: Optional[bool] = None
    new_developer_message: str
    new_messages: List[ChatMessage] = Field(default_factory=list)
    operation_mode: str = "full_optimize"
    preset_check: Optional[str] = None
    summary: str = ""
    mode_selection: ModeSelection | None = None
    evaluation: EvaluationMetadata | None = None
