# Prompt Optimization

This context defines the language used to improve an existing prompt and judge whether the result is better.

## Language

**Prompt Optimizer**:
A capability that analyzes an existing prompt, proposes a revised prompt, and explains material findings and changes.
_Avoid_: Prompt generator, prompt writer

**Simple Mode**:
Prompt-first optimization that judges the supplied prompt and optional example messages without requiring an evaluation dataset.
_Avoid_: Basic mode, instant mode

**Advanced Mode**:
Evidence-driven optimization that compares candidate prompts against evaluation cases and independent graders before selecting a result.
_Avoid_: Pro mode, goal mode

**Automatic Mode Selection**:
The default routing decision that chooses Simple Mode or Advanced Mode from the optimization request and available evidence. An explicit user-selected mode always overrides it.
_Avoid_: Auto mode, smart mode

**Evaluation Case**:
One representative input and its expected qualities or outcome, used to test a candidate prompt.
_Avoid_: Dataset row, test prompt

**Grader**:
An independent judge that assesses a candidate response against one or more explicit criteria.
_Avoid_: Checker, inspector

**Candidate Prompt**:
A proposed revision evaluated before it can become the optimized prompt.
_Avoid_: Draft, variant

**Optimized Prompt**:
The candidate prompt selected as the best supported improvement for the supplied evidence and constraints.
_Avoid_: Final answer, winning prompt
