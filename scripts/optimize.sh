#!/usr/bin/env bash
set -euo pipefail

# Self-locating wrapper for the GitHub Copilot prompt optimizer.
# The caller must already be authenticated with GitHub Copilot CLI.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
args=("$@")

if ! command -v python &>/dev/null; then
    echo "Error: python is required." >&2
    exit 1
fi

if ! command -v copilot &>/dev/null; then
    echo "Error: GitHub Copilot CLI is required and must already be signed in." >&2
    exit 1
fi

if ! copilot --version &>/dev/null; then
    echo "Error: GitHub Copilot CLI is unavailable." >&2
    exit 1
fi

if ! python -c "import gpt_optimizer, copilot" &>/dev/null; then
    echo "Installing the local Python project..." >&2
    python -m pip install -e "$PROJECT_DIR" --quiet
fi

if ! python -c "from gpt_optimizer.config import RuntimeConfig; from gpt_optimizer.runtime import CopilotRuntime; r=CopilotRuntime(RuntimeConfig(timeout=30)); r.validate(); r.close()" &>/dev/null; then
    echo "Error: Copilot runtime authentication/model discovery failed. Sign in outside this script." >&2
    exit 1
fi

echo "-> Copilot execution model: ${OPTIMIZER_MODEL:-gpt-5.6-sol}" >&2
echo "-> target model: ${OPTIMIZER_TARGET_MODEL:-gpt-5.6-sol}" >&2
echo "-> reasoning effort: ${OPTIMIZER_REASONING_EFFORT:-high}" >&2
echo "-> context tier: ${OPTIMIZER_CONTEXT_TIER:-long_context}" >&2

if [[ ! " ${args[*]} " =~ " --json " ]]; then
    args+=("--json")
fi

cd "$PROJECT_DIR"
exec python -m gpt_optimizer "${args[@]}"
