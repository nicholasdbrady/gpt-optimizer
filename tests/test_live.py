"""Opt-in smoke tests using existing GitHub Copilot CLI authentication.

Run with: pytest -m live -v
The runtime remains tool-disabled and never starts login UI.
"""

import pytest

from gpt_optimizer import EvaluationCase, OptimizerMode, PresetCheck
from gpt_optimizer.optimizer import optimize_prompt


pytestmark = pytest.mark.live


def test_live_checker_smoke():
    prompt = (
        "Always keep every response under 50 words. Always make every response "
        "at least 200 words. Both requirements are mandatory without exception."
    )
    result = optimize_prompt(
        prompt,
        mode=OptimizerMode.instant,
        preset_check=PresetCheck.conflicting_instructions,
    )
    assert result.issues_found is True
    assert result.new_developer_message


def test_live_advanced_smoke():
    result = optimize_prompt(
        "Answer support questions accurately and concisely.",
        mode=OptimizerMode.pro,
        evaluation_cases=[
            EvaluationCase(
                input="My shipment is late.",
                criteria=[
                    "Acknowledge the delay",
                    "Offer a concrete next step",
                ],
            )
        ],
    )
    assert result.evaluation is not None
    assert 1 <= result.evaluation.cycle_count <= 2
    assert result.evaluation.selected_candidate
