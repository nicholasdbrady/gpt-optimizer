"""Unit coverage for mode routing and bounded optimization orchestration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from gpt_optimizer.models import (
    CandidateEvaluation,
    CanonicalMode,
    CriterionEvaluation,
    EvaluationCase,
    Issues,
    OptimizerMode,
    RouterOutput,
    SelectorOutput,
    SyntheticCasesOutput,
    CandidateOutput,
)
from gpt_optimizer.optimizer import (
    LowConfidenceRoutingError,
    _critical_regressed,
    _normalize_messages,
    optimize_prompt,
)


def _evaluation(
    name: str, score: float, criterion_score: float | None = None
) -> CandidateEvaluation:
    return CandidateEvaluation(
        candidate=name,
        aggregate_score=score,
        criteria=[
            CriterionEvaluation(
                criterion="Must be accurate",
                score=criterion_score if criterion_score is not None else score,
                critical=True,
                finding=f"{name} accuracy",
            )
        ],
        findings=[f"{name} finding"],
    )


def _case() -> EvaluationCase:
    return EvaluationCase(input="sample", criteria=["Must be accurate"])


@pytest.fixture(autouse=True)
def runtime_stub():
    with patch("gpt_optimizer.optimizer._get_runtime", return_value=MagicMock()):
        yield


def test_normalize_messages():
    from gpt_optimizer import ChatMessage, Role

    assert _normalize_messages(
        [ChatMessage(role=Role.user, content="hello")]
    ) == [{"role": "user", "content": "hello"}]
    assert _normalize_messages([{"role": "assistant", "content": "ok"}]) == [
        {"role": "assistant", "content": "ok"}
    ]
    assert _normalize_messages([{"invalid": "value"}]) == []


@patch("gpt_optimizer.optimizer.check_format", return_value=Issues.no_issues())
@patch(
    "gpt_optimizer.optimizer.check_contradictions",
    return_value=Issues.no_issues(),
)
def test_instant_maps_to_simple(mock_contradictions, mock_format):
    response = optimize_prompt(
        "Prompt", mode=OptimizerMode.instant, evaluation_cases=[_case()]
    )

    assert response.mode_selection.selected_mode == CanonicalMode.simple
    assert response.mode_selection.explicit is True
    assert response.evaluation is None
    mock_contradictions.assert_called_once()
    mock_format.assert_called_once()


@patch("gpt_optimizer.optimizer.check_format", return_value=Issues.no_issues())
@patch(
    "gpt_optimizer.optimizer.check_contradictions",
    return_value=Issues.no_issues(),
)
@patch("gpt_optimizer.optimizer.route_mode")
def test_default_uses_semantic_router(
    mock_route, _mock_contradictions, _mock_format
):
    mock_route.return_value = RouterOutput(
        mode=CanonicalMode.simple,
        confidence=0.91,
        reason="Focused cleanup is sufficient.",
        managed_backend_recommended=True,
    )

    response = optimize_prompt("Prompt")

    mock_route.assert_called_once()
    assert response.mode_selection.confidence == 0.91
    assert response.mode_selection.explicit is False
    assert response.mode_selection.managed_backend_recommended is True


@patch("gpt_optimizer.optimizer.route_mode")
def test_low_confidence_router_fails_clearly(mock_route):
    mock_route.return_value = RouterOutput(
        mode=CanonicalMode.simple,
        confidence=0.4,
        reason="Evidence is mixed.",
    )

    with pytest.raises(LowConfidenceRoutingError, match="instant.*pro"):
        optimize_prompt("Prompt")


@patch("gpt_optimizer.optimizer.select_candidate")
@patch("gpt_optimizer.optimizer.grade_prompt")
@patch("gpt_optimizer.optimizer.generate_candidate")
def test_eval_cases_force_advanced_and_confirm_improvement(
    mock_candidate, mock_grade, mock_selector
):
    mock_grade.side_effect = [_evaluation("original", 60), _evaluation("x", 80)]
    mock_candidate.return_value = CandidateOutput(
        candidate_prompt="Improved", changes=["Clarified the rule"]
    )
    mock_selector.return_value = SelectorOutput(
        selected_candidate="candidate-1",
        confirmed=True,
        reason="Evidence supports improvement.",
    )

    response = optimize_prompt("Original", evaluation_cases=[_case()])

    assert response.mode_selection.selected_mode == CanonicalMode.advanced
    assert response.new_developer_message == "Improved"
    assert response.evaluation.selected_candidate == "candidate-1"
    assert response.evaluation.cycle_count == 1


@patch("gpt_optimizer.optimizer.select_candidate")
@patch("gpt_optimizer.optimizer.grade_prompt")
@patch("gpt_optimizer.optimizer.generate_candidate")
@patch("gpt_optimizer.optimizer.generate_synthetic_cases")
def test_pro_without_cases_is_provisional(
    mock_synthetic, mock_candidate, mock_grade, mock_selector
):
    mock_synthetic.return_value = SyntheticCasesOutput(
        cases=[_case()], rationale="Representative synthetic case."
    )
    mock_grade.side_effect = [_evaluation("original", 60), _evaluation("x", 70)]
    mock_candidate.return_value = CandidateOutput(candidate_prompt="Candidate")
    mock_selector.return_value = SelectorOutput(
        selected_candidate="candidate-1", confirmed=True, reason="Confirmed."
    )

    response = optimize_prompt("Original", mode=OptimizerMode.pro)

    assert response.mode_selection.provisional is True
    assert response.evaluation.provisional is True
    assert response.evaluation.case_source == "synthetic"
    assert response.evaluation.cases == [_case()]


@patch("gpt_optimizer.optimizer.select_candidate")
@patch("gpt_optimizer.optimizer.grade_prompt")
@patch("gpt_optimizer.optimizer.generate_candidate")
def test_advanced_stops_after_two_non_improving_cycles(
    mock_candidate, mock_grade, mock_selector
):
    mock_grade.side_effect = [
        _evaluation("original", 80),
        _evaluation("candidate-1", 75),
        _evaluation("candidate-2", 79),
    ]
    mock_candidate.side_effect = [
        CandidateOutput(candidate_prompt="First"),
        CandidateOutput(candidate_prompt="Second"),
    ]

    response = optimize_prompt(
        "Original", mode=OptimizerMode.pro, evaluation_cases=[_case()]
    )

    assert response.new_developer_message == "Original"
    assert response.evaluation.cycle_count == 2
    assert response.evaluation.selected_candidate == "original"
    mock_selector.assert_not_called()


@patch("gpt_optimizer.optimizer.select_candidate")
@patch("gpt_optimizer.optimizer.grade_prompt")
@patch("gpt_optimizer.optimizer.generate_candidate")
def test_critical_regression_prevents_selection(
    mock_candidate, mock_grade, mock_selector
):
    mock_grade.side_effect = [
        _evaluation("original", 60, criterion_score=90),
        _evaluation("candidate", 80, criterion_score=70),
        _evaluation("candidate", 80, criterion_score=70),
    ]
    mock_candidate.return_value = CandidateOutput(candidate_prompt="Risky")

    response = optimize_prompt(
        "Original", mode=OptimizerMode.pro, evaluation_cases=[_case()]
    )

    assert response.new_developer_message == "Original"
    assert "critical criterion" in response.evaluation.stop_reason
    mock_selector.assert_not_called()


@patch("gpt_optimizer.optimizer.select_candidate")
@patch("gpt_optimizer.optimizer.grade_prompt")
@patch("gpt_optimizer.optimizer.generate_candidate")
def test_selector_rejection_returns_original(
    mock_candidate, mock_grade, mock_selector
):
    mock_grade.side_effect = [
        _evaluation("original", 60),
        _evaluation("candidate", 80),
        _evaluation("candidate", 82),
    ]
    mock_candidate.return_value = CandidateOutput(candidate_prompt="Unconfirmed")
    mock_selector.return_value = SelectorOutput(
        selected_candidate="original",
        confirmed=False,
        reason="Evidence is insufficient.",
    )

    response = optimize_prompt(
        "Original", mode=OptimizerMode.pro, evaluation_cases=[_case()]
    )

    assert response.new_developer_message == "Original"
    assert response.evaluation.cycle_count == 2
    assert "not independently confirmed" in response.evaluation.stop_reason


@patch("gpt_optimizer.optimizer.select_candidate")
@patch("gpt_optimizer.optimizer.grade_prompt")
@patch("gpt_optimizer.optimizer.generate_candidate")
def test_confirmed_unrelated_selector_id_does_not_select_candidate(
    mock_candidate, mock_grade, mock_selector
):
    mock_grade.side_effect = [
        _evaluation("original", 60),
        _evaluation("candidate", 80),
        _evaluation("candidate", 82),
    ]
    mock_candidate.return_value = CandidateOutput(
        candidate_prompt="Unrelated selection"
    )
    mock_selector.return_value = SelectorOutput(
        selected_candidate="candidate-99",
        confirmed=True,
        reason="Confirmed a different candidate.",
    )

    response = optimize_prompt(
        "Original", mode=OptimizerMode.pro, evaluation_cases=[_case()]
    )

    assert response.new_developer_message == "Original"
    assert response.evaluation.selected_candidate == "original"
    assert response.evaluation.cycle_count == 2


def test_critical_regression_helper_handles_missing_criterion():
    baseline = _evaluation("original", 60)
    candidate = CandidateEvaluation(candidate="candidate", aggregate_score=80)
    assert _critical_regressed(baseline, candidate) is True


def test_api_key_warns_and_is_not_used():
    with patch(
        "gpt_optimizer.optimizer.check_contradictions",
        return_value=Issues.no_issues(),
    ), patch(
        "gpt_optimizer.optimizer.check_format",
        return_value=Issues.no_issues(),
    ):
        with pytest.warns(DeprecationWarning, match="ignored"):
            optimize_prompt(
                "Prompt", mode=OptimizerMode.instant, api_key="unused"
            )


def test_target_and_runtime_overrides_are_preserved():
    runtime = MagicMock()
    with patch(
        "gpt_optimizer.optimizer._get_runtime", return_value=runtime
    ) as get_runtime, patch(
        "gpt_optimizer.optimizer.check_contradictions",
        return_value=Issues.no_issues(),
    ), patch(
        "gpt_optimizer.optimizer.check_format",
        return_value=Issues.no_issues(),
    ):
        optimize_prompt(
            "Prompt",
            mode=OptimizerMode.instant,
            model="gpt-5.6-sol",
            target_model="target-x",
            reasoning_effort="medium",
            context_tier="default",
            timeout=42,
        )

    config = get_runtime.call_args.args[0]
    assert config.target_model == "target-x"
    assert config.reasoning_effort == "medium"
    assert config.context_tier == "default"
    assert config.timeout == 42
