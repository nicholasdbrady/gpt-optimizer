"""Command-line interface for the GitHub Copilot prompt optimizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .config import ConfigurationError
from .models import (
    ChatMessage,
    EvaluationCase,
    OptimizerMode,
    PresetCheck,
    Role,
)
from .optimizer import LowConfidenceRoutingError, optimize_prompt
from .runtime import CopilotRuntimeError


def _parse_messages(raw_json: str, source: str) -> list[ChatMessage]:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f'Error: --{source} must be a JSON array of {{"role", "content"}} '
            f"objects. {exc}"
        )
    if not isinstance(data, list):
        raise SystemExit(
            f"Error: --{source} must be a JSON array, got "
            f"{type(data).__name__}."
        )
    messages: list[ChatMessage] = []
    for index, item in enumerate(data):
        if (
            not isinstance(item, dict)
            or "role" not in item
            or "content" not in item
        ):
            raise SystemExit(
                f"Error: --{source}[{index}] must contain 'role' and 'content'."
            )
        role = str(item["role"]).lower()
        if role not in (Role.user.value, Role.assistant.value):
            raise SystemExit(
                f"Error: --{source}[{index}] role must be 'user' or "
                f"'assistant', got '{item['role']}'."
            )
        messages.append(
            ChatMessage(role=Role(role), content=str(item["content"]))
        )
    return messages


def _parse_evals(raw_json: str, source: str) -> list[EvaluationCase]:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Error: --{source} must be a JSON array of evaluation cases. {exc}"
        )
    try:
        return TypeAdapter(list[EvaluationCase]).validate_python(data)
    except ValidationError as exc:
        raise SystemExit(
            f"Error: --{source} evaluation cases are invalid: {exc}"
        )


def _read(path: str, flag: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"Error: could not read --{flag}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gpt-optimizer",
        description="Optimize prompts with tool-disabled GitHub Copilot agents",
    )
    parser.add_argument("prompt", help="Developer/system prompt to optimize")
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in OptimizerMode],
        default=OptimizerMode.default.value,
        help="instant=Simple, default=semantic routing, pro=Advanced",
    )
    parser.add_argument(
        "--check",
        choices=["conflicts", "ambiguity", "output_format"],
        help="Run one focused Simple check",
    )
    parser.add_argument(
        "--changes", help="Free-text custom optimization instruction"
    )
    parser.add_argument(
        "--messages",
        help='Few-shot turns as JSON [{"role":"user|assistant","content":"..."}]',
    )
    parser.add_argument(
        "--messages-file", help="File containing few-shot turns JSON"
    )
    parser.add_argument(
        "--evals",
        help=(
            "Evaluation cases as JSON: "
            '[{"input":...,"criteria":["..."],"reference_output":...}]'
        ),
    )
    parser.add_argument(
        "--evals-file", help="File containing evaluation cases JSON"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Execution model override (default: gpt-5.6-sol)",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Target model override (default: gpt-5.6-sol)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Reasoning effort override (default: high)",
    )
    parser.add_argument(
        "--context-tier",
        choices=["default", "long_context"],
        default=None,
        help="Context tier override (default: long_context)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-agent timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output raw JSON",
    )
    args = parser.parse_args()

    if args.messages and args.messages_file:
        raise SystemExit(
            "Error: pass only one of --messages or --messages-file."
        )
    if args.evals and args.evals_file:
        raise SystemExit("Error: pass only one of --evals or --evals-file.")

    messages: list[ChatMessage] = []
    if args.messages_file:
        messages = _parse_messages(
            _read(args.messages_file, "messages-file"), "messages-file"
        )
    elif args.messages:
        messages = _parse_messages(args.messages, "messages")

    cases: list[EvaluationCase] = []
    if args.evals_file:
        cases = _parse_evals(
            _read(args.evals_file, "evals-file"), "evals-file"
        )
    elif args.evals:
        cases = _parse_evals(args.evals, "evals")

    preset_map = {
        "conflicts": PresetCheck.conflicting_instructions,
        "ambiguity": PresetCheck.ambiguity,
        "output_format": PresetCheck.output_format,
    }
    try:
        result = optimize_prompt(
            developer_message=args.prompt,
            messages=messages or None,
            mode=OptimizerMode(args.mode),
            preset_check=preset_map.get(args.check) if args.check else None,
            requested_changes=args.changes,
            model=args.model,
            target_model=args.target,
            evaluation_cases=cases or None,
            reasoning_effort=args.reasoning_effort,
            context_tier=args.context_tier,
            timeout=args.timeout,
        )
    except (
        LowConfidenceRoutingError,
        CopilotRuntimeError,
        ConfigurationError,
    ) as exc:
        raise SystemExit(f"Error: {exc}")

    if args.output_json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    print(f"\n{'─' * 60}\n  {result.summary}\n{'─' * 60}")
    if result.mode_selection:
        selection = result.mode_selection
        print(
            f"Mode: {selection.selected_mode.value} "
            f"(confidence {selection.confidence:.2f})"
        )
        print(f"Reason: {selection.reason}")
        if selection.provisional:
            print("Evidence: provisional synthetic evaluation cases")
        if selection.managed_backend_recommended:
            print(
                "Recommendation: consider an explicitly approved "
                "/copilot-goal handoff for high-assurance work"
            )
    if result.comments:
        print("\nFindings and changes:")
        for comment in result.comments:
            print(f"  - {comment.reason}")
    print(f"\nOptimized prompt:\n{'─' * 40}")
    print(result.new_developer_message)
    print("─" * 40)
    if result.evaluation:
        evidence = result.evaluation
        print(
            f"\nEvaluation: {evidence.cycle_count} cycle(s), selected "
            f"{evidence.selected_candidate}"
        )
        print(f"Case source: {evidence.case_source}")
        print(f"Stop reason: {evidence.stop_reason}")
    if result.new_messages:
        print("\nOptimized few-shot examples:")
        for message in result.new_messages:
            print(f"[{message.role.value}] {message.content}")


if __name__ == "__main__":
    main()
