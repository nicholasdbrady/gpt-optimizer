"""Tool-disabled Copilot agents used by the optimization pipelines."""

from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel

from .models import (
    CandidateEvaluation,
    CandidateOutput,
    DevRewriteOutput,
    EvaluationCase,
    FewShotIssues,
    GraderOutput,
    Issues,
    MessagesOutput,
    RouterOutput,
    SelectorOutput,
    SyntheticCasesOutput,
)
from .runtime import CopilotRuntime


T = TypeVar("T", bound=BaseModel)


def run_agent(
    runtime: CopilotRuntime,
    instructions: str,
    user_input: str,
    output_type: type[T],
) -> T:
    """Run one fresh structured-output session."""

    return runtime.run_structured(
        instructions=instructions,
        user_input=user_input,
        output_type=output_type,
    )


CONTRADICTION_CHECKER_PROMPT = """# Role and objective
You are Dev-Contradiction-Checker. Detect genuine self-contradictions or
impossibilities within the supplied developer prompt. A contradiction is two
clauses that cannot both be followed; overlap and redundancy are not
contradictions. Compare all imperatives and prohibitions, report at most five
specific issues, and be conservative."""


FORMAT_CHECKER_PROMPT = """# Role and objective
You are Format-Checker. Determine whether the developer prompt requires
structured output and identify only clearly supported missing or ambiguous
format requirements (fields, data types, ordering, or error handling). Do not
invent a structured schema for a conversational task. Report at most five
issues and be conservative."""


FEWSHOT_CONSISTENCY_PROMPT = """# Role and objective
You are FewShot-Consistency-Checker. Compare assistant examples only against
explicit constraints in the developer message: required syntax, hard limits,
language, forbidden content, and mandatory fields or tokens. Do not grade
general quality. Quote the violated rule, remain conservative when uncertain,
and provide at most five issues and rewrite suggestions."""


DEV_REWRITER_PROMPT = """# Role and objective
Refine a developer message for clarity while preserving intent, capabilities,
scope, and constraints. Resolve supplied contradictions. Address format issues
only when the original prompt calls for structured or machine-readable output;
otherwise clarify in prose and never invent a schema. Do not modify examples.
Return the complete rewritten prompt and one short change explanation per edit.
The response JSON envelope is not part of the rewritten prompt."""


FEWSHOT_REWRITER_PROMPT = """# Role and objective
Regenerate only assistant examples flagged by the supplied findings so they
comply with the optimized developer message. Preserve user turns, unflagged
content, ordering, roles, and total message count exactly."""


CUSTOM_REWRITER_PROMPT = """# Role and objective
Apply the requested update to the developer message while preserving existing
functionality, intent, tone, style, and non-conflicting instructions. Return
the complete rewritten prompt and one short explanation per material edit.
The response JSON envelope is not part of the rewritten prompt."""


ROUTER_PROMPT = """# Role and objective
Select the canonical optimization mode semantically.
- Simple: prompt-first checks and rewriting are sufficient.
- Advanced: evidence-driven candidate generation and independent grading are
  warranted by complexity, measurable quality requirements, material risk, or
  costly failure.
Do not use keyword or length heuristics. Confidence reflects whether the
available request evidence clearly supports the selection. Recommend the
managed /copilot-goal backend only for high-risk work that may warrant an
explicitly approved high-assurance handoff; never activate it."""


SYNTHETIC_CASE_PROMPT = """# Role and objective
Create 2-4 clearly labeled synthetic evaluation cases for a developer prompt
when Advanced mode lacks user-supplied cases. Cases must be representative,
diverse, and grounded only in the prompt. Each case needs an input and concrete
criteria; use reference output or annotations only when supported. These cases
are provisional evidence, not a substitute for user-authored evaluations."""


CANDIDATE_PROMPT = """# Role and objective
Act as an isolated candidate generator in a bounded evidence-driven optimizer.
Propose one candidate prompt that preserves scope and intent while addressing
the evaluation evidence and grader findings. Do not optimize by deleting hard
requirements or gaming criteria. Return the full candidate and concise changes."""


GRADER_PROMPT = """# Role and objective
Act as an isolated grader. Evaluate one prompt against every supplied evaluation
case and criterion. Score each criterion from 0-100, mark a criterion critical
only when its regression would violate a hard requirement or create material
risk, and explain findings. Aggregate scores consistently across candidates.
Do not infer that a newer candidate is better."""


SELECTOR_PROMPT = """# Role and objective
Act as an independent selector. Confirm a candidate only when the supplied
grader evidence demonstrates a real aggregate improvement over the original
and no critical criterion regresses. Select `original` otherwise. Do not trust
candidate-generation claims; use only the evaluations supplied."""


def check_contradictions(runtime: CopilotRuntime, prompt: str) -> Issues:
    return run_agent(runtime, CONTRADICTION_CHECKER_PROMPT, prompt, Issues)


def check_format(runtime: CopilotRuntime, prompt: str) -> Issues:
    return run_agent(runtime, FORMAT_CHECKER_PROMPT, prompt, Issues)


def check_fewshot(
    runtime: CopilotRuntime,
    developer_message: str,
    user_examples: list[str],
    assistant_examples: list[str],
) -> FewShotIssues:
    return run_agent(
        runtime,
        FEWSHOT_CONSISTENCY_PROMPT,
        json.dumps(
            {
                "developer_message": developer_message,
                "user_examples": user_examples,
                "assistant_examples": assistant_examples,
            }
        ),
        FewShotIssues,
    )


def rewrite_dev_prompt(
    runtime: CopilotRuntime,
    original: str,
    contradiction_issues: Issues,
    format_issues: Issues,
) -> DevRewriteOutput:
    return run_agent(
        runtime,
        DEV_REWRITER_PROMPT,
        json.dumps(
            {
                "original_developer_message": original,
                "contradiction_issues": contradiction_issues.model_dump(),
                "format_issues": format_issues.model_dump(),
            }
        ),
        DevRewriteOutput,
    )


def rewrite_fewshot(
    runtime: CopilotRuntime,
    new_dev_message: str,
    original_messages: list[dict[str, str]],
    fewshot_issues: FewShotIssues,
) -> MessagesOutput:
    return run_agent(
        runtime,
        FEWSHOT_REWRITER_PROMPT,
        json.dumps(
            {
                "new_developer_message": new_dev_message,
                "original_messages": original_messages,
                "few_shot_issues": fewshot_issues.model_dump(),
            }
        ),
        MessagesOutput,
    )


def rewrite_custom(
    runtime: CopilotRuntime, original: str, requested_changes: str
) -> DevRewriteOutput:
    return run_agent(
        runtime,
        CUSTOM_REWRITER_PROMPT,
        json.dumps(
            {
                "original_developer_message": original,
                "requested_changes": requested_changes,
            }
        ),
        DevRewriteOutput,
    )


def route_mode(
    runtime: CopilotRuntime,
    developer_message: str,
    messages: list[dict[str, str]],
) -> RouterOutput:
    return run_agent(
        runtime,
        ROUTER_PROMPT,
        json.dumps(
            {"developer_message": developer_message, "messages": messages}
        ),
        RouterOutput,
    )


def generate_synthetic_cases(
    runtime: CopilotRuntime, developer_message: str
) -> SyntheticCasesOutput:
    return run_agent(
        runtime,
        SYNTHETIC_CASE_PROMPT,
        developer_message,
        SyntheticCasesOutput,
    )


def generate_candidate(
    runtime: CopilotRuntime,
    original_prompt: str,
    cases: list[EvaluationCase],
    baseline: CandidateEvaluation,
    prior_evaluations: list[CandidateEvaluation],
) -> CandidateOutput:
    return run_agent(
        runtime,
        CANDIDATE_PROMPT,
        json.dumps(
            {
                "original_prompt": original_prompt,
                "evaluation_cases": [
                    case.model_dump(mode="json") for case in cases
                ],
                "baseline_evaluation": baseline.model_dump(mode="json"),
                "prior_candidate_evaluations": [
                    item.model_dump(mode="json") for item in prior_evaluations
                ],
            }
        ),
        CandidateOutput,
    )


def grade_prompt(
    runtime: CopilotRuntime,
    candidate_name: str,
    prompt: str,
    cases: list[EvaluationCase],
) -> CandidateEvaluation:
    result = run_agent(
        runtime,
        GRADER_PROMPT,
        json.dumps(
            {
                "candidate_name": candidate_name,
                "prompt": prompt,
                "evaluation_cases": [
                    case.model_dump(mode="json") for case in cases
                ],
            }
        ),
        GraderOutput,
    )
    return result.evaluation.model_copy(update={"candidate": candidate_name})


def select_candidate(
    runtime: CopilotRuntime,
    original_prompt: str,
    candidate_prompt: str,
    baseline: CandidateEvaluation,
    candidate: CandidateEvaluation,
) -> SelectorOutput:
    return run_agent(
        runtime,
        SELECTOR_PROMPT,
        json.dumps(
            {
                "original_prompt": original_prompt,
                "candidate_prompt": candidate_prompt,
                "baseline_evaluation": baseline.model_dump(mode="json"),
                "candidate_evaluation": candidate.model_dump(mode="json"),
            }
        ),
        SelectorOutput,
    )
