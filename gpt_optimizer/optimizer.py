"""Orchestration for canonical Simple and Advanced optimization modes."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor

from .agents import (
    check_contradictions,
    check_fewshot,
    check_format,
    generate_candidate,
    generate_synthetic_cases,
    grade_prompt,
    rewrite_custom,
    rewrite_dev_prompt,
    rewrite_fewshot,
    route_mode,
    select_candidate,
)
from .config import RuntimeConfig
from .models import (
    CandidateEvaluation,
    CanonicalMode,
    ChatMessage,
    Comment,
    EvaluationCase,
    EvaluationMetadata,
    FewShotIssues,
    Issues,
    ModeSelection,
    OptimizeRequest,
    OptimizeResponse,
    OptimizerMode,
    PresetCheck,
    Role,
)
from .runtime import CopilotRuntime


ROUTING_CONFIDENCE_THRESHOLD = 0.70


class LowConfidenceRoutingError(RuntimeError):
    """Automatic routing could not safely select a canonical mode."""


def _get_runtime(config: RuntimeConfig) -> CopilotRuntime:
    return CopilotRuntime(config)


def _normalize_messages(messages: list[object]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, ChatMessage):
            result.append(
                {"role": message.role.value, "content": message.content}
            )
        elif isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
            if role is not None and content is not None:
                result.append({"role": str(role), "content": str(content)})
    return result


def optimize_prompt(
    developer_message: str,
    messages: list[ChatMessage] | None = None,
    mode: OptimizerMode = OptimizerMode.default,
    preset_check: PresetCheck | None = None,
    requested_changes: str | None = None,
    model: str | None = None,
    target_model: str | None = None,
    api_key: str | None = None,
    evaluation_cases: list[EvaluationCase] | None = None,
    reasoning_effort: str | None = None,
    context_tier: str | None = None,
    timeout: float | None = None,
) -> OptimizeResponse:
    """Optimize a prompt through a tool-disabled GitHub Copilot SDK runtime."""

    if api_key is not None:
        warnings.warn(
            "api_key is deprecated and ignored; authentication uses the logged-in "
            "GitHub Copilot/CLI state",
            DeprecationWarning,
            stacklevel=2,
        )
    mode = OptimizerMode(mode)
    config = RuntimeConfig.from_overrides(
        execution_model=model,
        target_model=target_model,
        reasoning_effort=reasoning_effort,
        context_tier=context_tier,
        timeout=timeout,
    )
    runtime = _get_runtime(config)
    message_list = messages or []
    cases = evaluation_cases or []
    try:
        return _dispatch_optimization(
            runtime,
            developer_message,
            message_list,
            mode,
            preset_check,
            requested_changes,
            cases,
        )
    finally:
        runtime.close()


def _dispatch_optimization(
    runtime: CopilotRuntime,
    developer_message: str,
    message_list: list[ChatMessage],
    mode: OptimizerMode,
    preset_check: PresetCheck | None,
    requested_changes: str | None,
    cases: list[EvaluationCase],
) -> OptimizeResponse:
    if requested_changes:
        selection = _simple_operation_selection(
            mode, "Custom changes use the focused Simple rewrite operation."
        )
        result = rewrite_custom(runtime, developer_message, requested_changes)
        comments = [
            Comment(kind="explanation", reason=change)
            for change in result.changes
        ] or [
            Comment(
                kind="explanation",
                reason=f"Applied requested changes: {requested_changes}",
            )
        ]
        return OptimizeResponse(
            comments=comments,
            new_developer_message=result.new_developer_message,
            new_messages=_normalize_messages(message_list),
            operation_mode="custom",
            summary=f"Applied custom optimization: {requested_changes}",
            mode_selection=selection,
        )

    if preset_check:
        selection = _simple_operation_selection(
            mode, "Targeted checks use the focused Simple check operation."
        )
        return _run_preset_check(
            runtime,
            developer_message,
            message_list,
            preset_check,
            selection,
        )

    selection = _select_mode(
        runtime, mode, developer_message, message_list, cases
    )
    if selection.selected_mode == CanonicalMode.simple:
        return _run_simple(runtime, developer_message, message_list, selection)
    return _run_advanced(
        runtime, developer_message, message_list, cases, selection
    )


def _simple_operation_selection(
    requested: OptimizerMode, reason: str
) -> ModeSelection:
    return ModeSelection(
        requested_mode=requested,
        selected_mode=CanonicalMode.simple,
        explicit=True,
        confidence=1.0,
        reason=reason,
    )


def _select_mode(
    runtime: CopilotRuntime,
    requested: OptimizerMode,
    developer_message: str,
    messages: list[ChatMessage],
    cases: list[EvaluationCase],
) -> ModeSelection:
    if requested == OptimizerMode.instant:
        return ModeSelection(
            requested_mode=requested,
            selected_mode=CanonicalMode.simple,
            explicit=True,
            confidence=1.0,
            reason="Explicit `instant` request maps to Simple mode.",
        )
    if requested == OptimizerMode.pro:
        return ModeSelection(
            requested_mode=requested,
            selected_mode=CanonicalMode.advanced,
            explicit=True,
            confidence=1.0,
            reason="Explicit `pro` request maps to Advanced mode.",
        )
    if cases:
        return ModeSelection(
            requested_mode=requested,
            selected_mode=CanonicalMode.advanced,
            explicit=False,
            confidence=1.0,
            reason="Evaluation cases require evidence-driven Advanced mode.",
        )
    routed = route_mode(
        runtime, developer_message, _normalize_messages(messages)
    )
    if routed.confidence < ROUTING_CONFIDENCE_THRESHOLD:
        raise LowConfidenceRoutingError(
            "Automatic mode selection confidence was "
            f"{routed.confidence:.2f}: {routed.reason} "
            "Select `instant` (Simple) or `pro` (Advanced) explicitly."
        )
    return ModeSelection(
        requested_mode=requested,
        selected_mode=routed.mode,
        explicit=False,
        confidence=routed.confidence,
        reason=routed.reason,
        managed_backend_recommended=routed.managed_backend_recommended,
    )


def _run_preset_check(
    runtime: CopilotRuntime,
    developer_message: str,
    messages: list[ChatMessage],
    preset_check: PresetCheck,
    selection: ModeSelection | None = None,
) -> OptimizeResponse:
    comments: list[Comment] = []
    if preset_check == PresetCheck.conflicting_instructions:
        issues = check_contradictions(runtime, developer_message)
    else:
        issues = check_format(runtime, developer_message)
    comments.extend(
        Comment(kind="finding", reason=issue) for issue in issues.issues
    )
    new_prompt = developer_message
    if issues.has_issues:
        rewrite = rewrite_dev_prompt(
            runtime,
            developer_message,
            issues
            if preset_check == PresetCheck.conflicting_instructions
            else Issues.no_issues(),
            issues
            if preset_check != PresetCheck.conflicting_instructions
            else Issues.no_issues(),
        )
        new_prompt = rewrite.new_developer_message
        comments.extend(
            Comment(kind="explanation", reason=change)
            for change in rewrite.changes
        )
        if not rewrite.changes:
            comments.append(
                Comment(
                    kind="explanation",
                    reason=f"Rewrote prompt to resolve {len(issues.issues)} issue(s).",
                )
            )
    count = len(issues.issues)
    return OptimizeResponse(
        comments=comments,
        issues_found=issues.has_issues,
        new_developer_message=new_prompt,
        new_messages=_normalize_messages(messages),
        operation_mode="preset_check",
        preset_check=preset_check.value,
        summary=(
            f"{preset_check.value} check found {count} issue(s)."
            if issues.has_issues
            else f"{preset_check.value} check found no issues."
        ),
        mode_selection=selection
        or _simple_operation_selection(
            OptimizerMode.instant, "Targeted Simple check."
        ),
    )


def _run_simple(
    runtime: CopilotRuntime,
    developer_message: str,
    messages: list[ChatMessage],
    selection: ModeSelection,
) -> OptimizeResponse:
    comments: list[Comment] = []
    has_examples = any(message.role == Role.assistant for message in messages)
    with ThreadPoolExecutor(max_workers=3) as executor:
        contradiction_future = executor.submit(
            check_contradictions, runtime, developer_message
        )
        format_future = executor.submit(check_format, runtime, developer_message)
        fewshot_future = None
        if has_examples:
            fewshot_future = executor.submit(
                check_fewshot,
                runtime,
                developer_message,
                [m.content for m in messages if m.role == Role.user],
                [m.content for m in messages if m.role == Role.assistant],
            )
        contradiction_issues = contradiction_future.result()
        format_issues = format_future.result()
        fewshot_issues = (
            fewshot_future.result()
            if fewshot_future is not None
            else FewShotIssues.no_issues()
        )

    comments.extend(
        Comment(kind="finding", reason=f"Contradiction: {issue}")
        for issue in contradiction_issues.issues
    )
    comments.extend(
        Comment(kind="finding", reason=f"Format: {issue}")
        for issue in format_issues.issues
    )
    comments.extend(
        Comment(kind="finding", reason=f"Few-shot: {issue}")
        for issue in fewshot_issues.issues
    )

    final_prompt = developer_message
    if contradiction_issues.has_issues or format_issues.has_issues:
        rewrite = rewrite_dev_prompt(
            runtime,
            developer_message,
            contradiction_issues,
            format_issues,
        )
        final_prompt = rewrite.new_developer_message
        comments.extend(
            Comment(kind="explanation", reason=change)
            for change in rewrite.changes
        )
        if not rewrite.changes:
            comments.append(
                Comment(
                    kind="explanation",
                    reason="Rewrote developer prompt to resolve detected issues.",
                )
            )

    final_messages: list[ChatMessage] = messages
    if fewshot_issues.has_issues:
        rewritten = rewrite_fewshot(
            runtime,
            final_prompt,
            _normalize_messages(messages),
            fewshot_issues,
        )
        final_messages = rewritten.messages
        comments.append(
            Comment(
                kind="explanation",
                reason="Rewrote few-shot examples to comply with the prompt.",
            )
        )

    issue_count = (
        len(contradiction_issues.issues)
        + len(format_issues.issues)
        + len(fewshot_issues.issues)
    )
    changed = final_prompt != developer_message or final_messages != messages
    return OptimizeResponse(
        comments=comments,
        issues_found=issue_count > 0 if issue_count else None,
        new_developer_message=final_prompt,
        new_messages=_normalize_messages(final_messages),
        operation_mode="full_optimize",
        summary=(
            f"Applied a Simple optimize pass with {len(comments)} finding(s) and change(s)."
            if changed
            else "No issues found; prompt is already well-structured."
        ),
        mode_selection=selection,
    )


def _critical_regressed(
    baseline: CandidateEvaluation, candidate: CandidateEvaluation
) -> bool:
    baseline_by_criterion = {
        item.criterion: item for item in baseline.criteria
    }
    candidate_by_criterion = {
        item.criterion: item for item in candidate.criteria
    }
    for criterion, baseline_item in baseline_by_criterion.items():
        candidate_item = candidate_by_criterion.get(criterion)
        critical = baseline_item.critical or (
            candidate_item.critical if candidate_item is not None else False
        )
        if critical and (
            candidate_item is None
            or candidate_item.score < baseline_item.score
        ):
            return True
    return False


def _run_advanced(
    runtime: CopilotRuntime,
    developer_message: str,
    messages: list[ChatMessage],
    cases: list[EvaluationCase],
    selection: ModeSelection,
) -> OptimizeResponse:
    provisional = False
    if not cases:
        synthetic = generate_synthetic_cases(runtime, developer_message)
        cases = synthetic.cases
        provisional = True
        selection = selection.model_copy(
            update={
                "provisional": True,
                "reason": (
                    f"{selection.reason} Synthetic evaluation cases were "
                    "generated because none were supplied."
                ),
            }
        )

    baseline = grade_prompt(
        runtime, "original", developer_message, cases
    )
    evaluations: list[CandidateEvaluation] = []
    findings = list(baseline.findings)
    selected_prompt = developer_message
    selected_name = "original"
    selected_changes: list[str] = []
    stop_reason = "No independently supported improvement was found."
    cycle_count = 0

    for cycle in range(1, 3):
        cycle_count = cycle
        candidate = generate_candidate(
            runtime,
            developer_message,
            cases,
            baseline,
            evaluations,
        )
        evaluation = grade_prompt(
            runtime,
            f"candidate-{cycle}",
            candidate.candidate_prompt,
            cases,
        )
        evaluation = evaluation.model_copy(
            update={"candidate": f"candidate-{cycle}"}
        )
        evaluations.append(evaluation)
        findings.extend(evaluation.findings)
        improved = evaluation.aggregate_score > baseline.aggregate_score
        regressed = _critical_regressed(baseline, evaluation)
        if not improved:
            stop_reason = (
                f"Cycle {cycle} did not improve the aggregate grader score."
            )
            continue
        if regressed:
            stop_reason = (
                f"Cycle {cycle} regressed at least one critical criterion."
            )
            continue
        selector = select_candidate(
            runtime,
            developer_message,
            candidate.candidate_prompt,
            baseline,
            evaluation,
        )
        if (
            selector.confirmed
            and selector.selected_candidate == evaluation.candidate
        ):
            selected_prompt = candidate.candidate_prompt
            selected_name = evaluation.candidate
            selected_changes = candidate.changes
            stop_reason = (
                f"Independent selector confirmed cycle {cycle}: "
                f"{selector.reason}"
            )
            break
        stop_reason = (
            f"Cycle {cycle} was not independently confirmed: {selector.reason}"
        )

    metadata = EvaluationMetadata(
        cases=cases,
        case_source="synthetic" if provisional else "provided",
        baseline_evaluation=baseline,
        candidate_evaluations=evaluations,
        grader_findings=findings,
        cycle_count=cycle_count,
        selected_candidate=selected_name,
        stop_reason=stop_reason,
        provisional=provisional,
    )
    comments = [
        Comment(kind="finding", reason=finding) for finding in findings
    ]
    comments.extend(
        Comment(kind="explanation", reason=change)
        for change in selected_changes
    )
    changed = selected_name != "original"
    return OptimizeResponse(
        comments=comments,
        issues_found=True if findings else None,
        new_developer_message=selected_prompt,
        new_messages=_normalize_messages(messages),
        operation_mode="advanced_optimize",
        summary=(
            f"Advanced mode selected {selected_name} after {cycle_count} cycle(s)."
            if changed
            else "Advanced mode retained the original prompt; no independently "
            "supported improvement was found."
        ),
        mode_selection=selection,
        evaluation=metadata,
    )


def optimize_from_request(
    request: OptimizeRequest, api_key: str | None = None
) -> OptimizeResponse:
    return optimize_prompt(
        developer_message=request.developer_message,
        messages=request.messages,
        mode=request.optimizer_mode,
        preset_check=request.preset_check,
        requested_changes=request.requested_changes,
        model=request.model_name,
        target_model=request.optimizing_for,
        api_key=api_key,
        evaluation_cases=request.evaluation_cases,
        reasoning_effort=request.reasoning_effort,
        context_tier=request.context_tier,
        timeout=request.timeout,
    )
