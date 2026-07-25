---
name: prompt-optimizer
description: Optimize or troubleshoot an existing AI developer/system prompt. Use for prompt refinement, conflicts, ambiguity, output format, few-shot consistency, model-specific optimization, or evidence-driven comparison. Not for creating a prompt from scratch or general prose editing.
---

# Optimize Prompt

Optimize the actual developer/system prompt with the repository's GitHub
Copilot SDK pipeline. Separate wrapper language and few-shot turns from the
prompt before invoking it.

## Choose inputs

- Use `--messages` for example user/assistant turns.
- Use `--evals` or `--evals-file` when representative cases exist. Each case
  requires `input` and `criteria[]`; `reference_output` and `annotations` are
  optional.
- Use `--check` for a focused conflict, ambiguity, or output-format check.
- Use `--changes` for a specific requested edit.
- Preserve model, effort, context, and timeout overrides supplied by the user.

## Modes

- `instant` explicitly selects **Simple**.
- `default` uses isolated semantic routing. Evaluation cases select Advanced.
- `pro` explicitly selects **Advanced**.

Explicit mode requests override automatic routing. Never replace routing with
a keyword or length heuristic. If automatic routing reports low confidence,
show the error and ask the user to choose `instant` or `pro`; do not downgrade.

Advanced mode uses at most two isolated candidate/grader cycles and an
independent selector. If it lacks supplied cases, clearly label generated cases
as synthetic and the result as provisional. If the evidence does not support
an improvement, present the unchanged original prompt.

## Run

From this skill directory:

```bash
./scripts/optimize.sh "PROMPT" --mode default
```

The wrapper adds `--json`. Authentication comes only from the existing GitHub
Copilot/CLI login. Do not request or store endpoints, API keys, Entra
credentials, or billing configuration. Defaults are `gpt-5.6-sol`, `high`
reasoning, and `long_context`. Unsupported overrides fail without fallback.

## Present results

Show:

1. canonical selected mode, confidence, and reason;
2. findings and concise change explanations;
3. optimized prompt;
4. for Advanced, case provenance, baseline/candidate evidence, cycle count,
   selected candidate, and stop reason;
5. provisional and managed-backend recommendation flags when present.

Do not describe a provisional synthetic result as validated.

## High-assurance handoff

The response may recommend `/copilot-goal` for high-risk work. Never invoke it
automatically. First obtain explicit user opt-in. Then hand off only the
original prompt, approved evaluation cases, target settings, material findings,
and a maximum-two-cycle objective. Return control after that bounded run; do
not implement or emulate its controller in the Python library.

## Product-evidence boundary

The OpenAI Platform UI has exposed targeted checks, a target selector, and
Instant/Default/Pro. A harmless observed Instant pass fixed two explicit
contradictions and reported an edited developer message, `+1/-0`, and an
Optimize-pass explanation. Observed target choices were GPT-5.4, GPT-5.2,
GPT-5.1, GPT-5, GPT-4.1, and o3. Treat this only as observable behavior; never
claim hidden prompt or API parity.

An approved-feed benchmark produced `NO_DECISION` between Autopilot, `/goal`,
and `/copilot-goal`. Do not claim a harness winner.
