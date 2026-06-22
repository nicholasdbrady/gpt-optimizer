"""CLI entry point for gpt-optimizer.

Usage:
    python -m gpt_optimizer "Your prompt here"
    python -m gpt_optimizer --mode pro "Your prompt"
    python -m gpt_optimizer --check conflicts "Your prompt"
    python -m gpt_optimizer --changes "Add error handling" "Your prompt"
"""

import argparse
import json
import sys

from .models import ChatMessage, OptimizerMode, PresetCheck, Role
from .optimizer import optimize_prompt


def _parse_messages(raw_json: str, source: str) -> list[ChatMessage]:
    """Parse a JSON array of {role, content} few-shot example turns.

    Few-shot examples are what let the optimizer's consistency checker spot a
    mismatch between the prompt's rules and the example replies (and rewrite the
    examples to comply), so we accept them as structured turns rather than letting
    them get mashed into the developer message.
    """
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Error: --{source} must be a JSON array of {{\"role\", \"content\"}} objects. {exc}"
        )
    if not isinstance(data, list):
        raise SystemExit(f"Error: --{source} must be a JSON array, got {type(data).__name__}.")
    messages: list[ChatMessage] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or "role" not in item or "content" not in item:
            raise SystemExit(
                f"Error: --{source}[{i}] must be an object with 'role' and 'content' keys."
            )
        role = str(item["role"]).lower()
        if role not in (Role.user.value, Role.assistant.value):
            raise SystemExit(
                f"Error: --{source}[{i}] role must be 'user' or 'assistant', got '{item['role']}'."
            )
        messages.append(ChatMessage(role=Role(role), content=str(item["content"])))
    return messages


def main():
    parser = argparse.ArgumentParser(
        prog="gpt-optimizer",
        description="Optimize prompts using OpenAI's multi-agent approach",
    )
    parser.add_argument("prompt", help="The developer/system prompt to optimize")
    parser.add_argument(
        "--mode",
        choices=["instant", "default", "pro"],
        default="default",
        help="Optimization depth (default: default)",
    )
    parser.add_argument(
        "--check",
        choices=["conflicts", "ambiguity", "output_format"],
        help="Run a targeted check only",
    )
    parser.add_argument(
        "--changes",
        help="Free-text custom optimization instruction",
    )
    parser.add_argument(
        "--messages",
        help=(
            "Few-shot example turns as a JSON array of {\"role\", \"content\"} objects "
            "(roles: user/assistant). Pass these whenever the prompt ships with examples "
            "so the optimizer can check and rewrite them for consistency."
        ),
    )
    parser.add_argument(
        "--messages-file",
        help="Path to a file containing the few-shot example turns JSON (alternative to --messages).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the agent model (default: gpt-5.4)",
    )
    parser.add_argument(
        "--target",
        default="gpt-5.4",
        help="Target model to optimize for (default: gpt-5.4)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output raw JSON instead of formatted text",
    )

    args = parser.parse_args()

    messages: list[ChatMessage] = []
    if args.messages and args.messages_file:
        raise SystemExit("Error: pass only one of --messages or --messages-file, not both.")
    if args.messages_file:
        try:
            raw = open(args.messages_file, encoding="utf-8").read()
        except OSError as exc:
            raise SystemExit(f"Error: could not read --messages-file: {exc}")
        messages = _parse_messages(raw, "messages-file")
    elif args.messages:
        messages = _parse_messages(args.messages, "messages")

    preset_map = {
        "conflicts": PresetCheck.conflicting_instructions,
        "ambiguity": PresetCheck.ambiguity,
        "output_format": PresetCheck.output_format,
    }

    result = optimize_prompt(
        developer_message=args.prompt,
        messages=messages or None,
        mode=OptimizerMode(args.mode),
        preset_check=preset_map.get(args.check) if args.check else None,
        requested_changes=args.changes,
        model=args.model,
        target_model=args.target,
    )

    if args.output_json:
        print(json.dumps(result.model_dump(), indent=2))
    else:
        print(f"\n{'─' * 60}")
        print(f"  {result.summary}")
        print(f"{'─' * 60}\n")

        if result.comments:
            print("Changes:")
            for c in result.comments:
                icon = "⚠️" if c.kind == "finding" else "✏️"
                print(f"  {icon}  {c.reason}")
            print()

        print("Optimized prompt:")
        print(f"{'─' * 40}")
        print(result.new_developer_message)
        print(f"{'─' * 40}\n")

        if result.new_messages:
            print("Optimized few-shot examples:")
            print(f"{'─' * 40}")
            for m in result.new_messages:
                role = m.role.value if hasattr(m.role, "value") else m.role
                print(f"[{role}] {m.content}")
            print(f"{'─' * 40}\n")


if __name__ == "__main__":
    main()
