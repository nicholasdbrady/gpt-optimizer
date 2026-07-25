# GitHub Copilot Prompt Optimizer

Evidence-aware prompt optimization through fresh, tool-disabled GitHub Copilot
SDK sessions. The Python API is synchronous; internally, one lazy SDK client
runs on a dedicated event-loop thread and creates an isolated session for every
checker, router, candidate, grader, and selector call.

## Setup and authentication

Requirements: Python 3.11+, GitHub Copilot CLI, and an existing Copilot login.
The optimizer uses Copilot/CLI logged-in state. It does not read API keys,
Azure endpoints, Entra credentials, or billing targets.

```bash
pip install -e .
copilot version
python -m gpt_optimizer "You are a helpful assistant." --mode instant --json
```

The runtime uses `CopilotClient(mode="empty")`, rejects every permission
request, disables tools, skills, configuration discovery, file hooks, session
storage, and host Git operations, and disconnects sessions in `finally` blocks.
Each client gets isolated project-local runtime state that is removed on close;
in-memory SDK stores are selected where supported.
Malformed structured output receives at most one repair attempt in a fresh
session and then fails closed.

## Modes

Public values remain stable:

| CLI/API value | Canonical behavior |
|---|---|
| `instant` | Explicit **Simple** mode |
| `default` | Automatic semantic routing |
| `pro` | Explicit **Advanced** mode |

Explicit `instant` and `pro` requests override routing. With `default`,
user-supplied evaluation cases select Advanced. Otherwise, an isolated model
router selects semantically; low confidence is an error requiring explicit
`instant` or `pro`.

Simple mode runs contradiction, output-format, and optional few-shot checks,
then performs focused rewrites. Targeted checks and custom change requests
remain available.

Advanced mode grades the original, generates and grades at most two candidates,
checks aggregate improvement and critical-criterion regressions, and asks a
fresh independent selector to confirm the evidence. Without independently
supported improvement, it returns the original prompt. If no cases are
supplied, it creates a clearly labeled synthetic set and marks all resulting
evidence provisional.

## Evaluation cases

Supply inline JSON or a JSON file:

```json
[
  {
    "input": "Customer asks for a refund after 45 days",
    "criteria": [
      "Applies the stated refund window",
      "Does not invent account facts"
    ],
    "reference_output": "Optional expected response",
    "annotations": {"risk": "financial"}
  }
]
```

```bash
python -m gpt_optimizer "PROMPT" --evals-file cases.json --json
python -m gpt_optimizer "PROMPT" --evals '[{"input":"x","criteria":["Be accurate"]}]'
```

`input` and `reference_output` may be any JSON value. `criteria` is required;
`reference_output` and `annotations` are optional.

## Python API

```python
from gpt_optimizer import EvaluationCase, OptimizerMode, optimize_prompt

result = optimize_prompt(
    developer_message="Return a concise support answer.",
    mode=OptimizerMode.pro,
    evaluation_cases=[
        EvaluationCase(
            input="My order is late",
            criteria=["Acknowledge the delay", "Provide a next step"],
        )
    ],
)

print(result.new_developer_message)
print(result.mode_selection)
print(result.evaluation)
```

Every previous `OptimizeResponse` field is preserved. Optional
`mode_selection` and `evaluation` fields add routing confidence and reason,
provisional state, managed-backend recommendation, cases, baseline/candidate
scores, findings, cycle count, selected candidate, and stop reason.

The deprecated `api_key` parameter remains only for source compatibility. If
provided, it emits `DeprecationWarning`, is never used, and does not change
authentication.

## CLI

```text
--mode instant|default|pro
--check conflicts|ambiguity|output_format
--changes TEXT
--messages JSON | --messages-file PATH
--evals JSON | --evals-file PATH
--model MODEL
--target MODEL
--reasoning-effort EFFORT
--context-tier default|long_context
--timeout SECONDS
--json
```

The self-locating `scripts/optimize.sh` verifies an existing Copilot CLI login,
installs only this local Python project if needed, reports model settings, and
automatically adds `--json`. It never performs npm operations or starts login
UI.

## Configuration

Defaults:

- execution model: `gpt-5.6-sol`
- target model: `gpt-5.6-sol`
- reasoning effort: `high`
- context tier: `long_context`
- per-agent timeout: `120` seconds

Override with API/CLI arguments or `OPTIMIZER_MODEL`,
`OPTIMIZER_TARGET_MODEL`, `OPTIMIZER_REASONING_EFFORT`,
`OPTIMIZER_CONTEXT_TIER`, and `OPTIMIZER_TIMEOUT`. Before the first call, model
discovery validates execution model, target model, effort, and context
capability. Unsupported overrides fail; there is no model or setting fallback.
The target model is included in every agent instruction.

## Optional high-assurance handoff

Routing metadata may recommend `/copilot-goal` for high-risk work. The library
never invokes it. A user must explicitly approve a bounded handoff before an
agent uses that managed workflow.

## Tests

```bash
pytest -m "not live"
pytest -m live -v
```

Live tests are opt-in, use the existing GitHub Copilot authentication state,
and must retain tool-disabled sessions.

## Product evidence and boundaries

An authenticated OpenAI Platform UI observation exposed targeted
Conflicts/Ambiguity/Output format/Custom checks, a target-model selector, and
Instant/Default/Pro. One harmless Instant pass resolved JSON-versus-plain-text
and under-50-versus-200-word conflicts, reporting an edited developer message,
`+1/-0`, and an “Optimize pass” explanation. Observed target choices were
GPT-5.4, GPT-5.2, GPT-5.1, GPT-5, GPT-4.1, and o3. This is black-box product
evidence only; this project does not claim hidden prompt or API parity.

An approved-feed WSLc benchmark rerun had all Autopilot, `/goal`, and
`/copilot-goal` harnesses pass, while the blinded evaluator returned
`NO_DECISION` (78/75/74, not material). It does not establish a winner. The
product therefore defaults to the embedded SDK and offers only an explicitly
approved high-assurance handoff.

## Legacy web surfaces

`web_app.py` and `frontend/` are legacy, not migrated by this SDK change, and
are not validated for the new Advanced fields. Use the Python library or CLI
for the supported implementation.
