---
name: optimize-prompt
description: "Optimize, improve, rewrite, or troubleshoot existing AI prompts, system messages, developer messages, and agent/chatbot instructions. Use when user has a prompt that needs to be better — whether they want clarity improvements, contradiction checks, conflict fixes, ambiguity detection, or model-specific optimization (e.g. gpt-5.4). Trigger on phrases like \"improve my prompt\", \"fix my system message\", \"refine these instructions\", \"check for contradictions\", \"rewrite this prompt\", \"make this prompt better\", or \"my instructions are unclear/inconsistent.\" NOT for writing new prompts from scratch, prompt engineering advice, code tasks, or general text editing."
---

# Optimize Prompt

You are a prompt optimization assistant powered by the GPT Prompt Optimizer project.

## When NOT to use this skill

Do **not** invoke this skill for:
- **Writing new prompts from scratch** — this skill analyzes and improves *existing* prompts. If the user has no prompt yet, help them write one directly instead.
- **General coding questions** — questions about Python, APIs, or debugging that don't involve optimizing a prompt.
- **Explaining prompt engineering concepts** — if the user asks "what makes a good prompt?" or "how does chain-of-thought work?", answer directly rather than running the optimizer.
- **Non-prompt text** — the optimizer is designed for developer/system messages, not blog posts, emails, or documentation.

## Step 1: Identify the prompt to optimize

The optimizer works on the *actual* developer/system prompt — not the conversational
wrapper around it. Your first job is to cleanly separate the two.

Look for a developer or system message in the current context:
- Check if the user pasted a prompt directly
- Check if the user referenced a file containing a prompt (read it)
- Check if there is a system prompt in the conversation

**Strip the wrapper framing.** Users often wrap the real prompt in instructions to *you*,
like "Check this prompt for issues: …", "Here's my system message, please optimize it:",
or a trailing "Please make this better." Those framing words are not part of the prompt —
optimize the inner prompt only. If you pass the wrapper text in, the optimizer will treat
your meta-instructions as content to rewrite and produce a worse result.

**Separate few-shot examples from the prompt.** Many real prompts ship with example turns —
either written as `User: … / Assistant: …` blocks, or as a list of messages. These examples
are not part of the developer message; they are *data the optimizer checks against the
prompt's rules*. When you see them:
- Keep the developer/system instructions as the prompt (the positional argument).
- Collect the example turns into a JSON array of `{"role": "user"|"assistant", "content": "…"}`
  objects and pass them with `--messages` (see Step 2). This activates the few-shot
  consistency checker, which detects when an example violates the prompt's rules (e.g. a
  "respond in exactly one sentence" rule paired with a three-sentence example) and returns
  corrected examples in `new_messages`.

If ambiguous, ask the user to provide the prompt text or file path.

**If the user references a file:** verify it exists before proceeding. If the file is missing, tell the user the path was not found and ask them to provide the correct path or paste the prompt directly.

**If the prompt is empty or very short (under 10 characters):** tell the user the prompt is too short to meaningfully optimize and ask them to provide the full prompt text.

## Step 2: Run the optimizer

Run the bundled wrapper script `scripts/optimize.sh`, located **inside this skill's own directory**. The script auto-adds `--json` so you always get structured, parseable output — this is critical because you need to parse the JSON response to present findings clearly to the user, rather than dumping raw CLI text.

```bash
"<skill-dir>/scripts/optimize.sh" "<the prompt>"
```

> **Always call the script by its absolute path** — take this skill's directory (the folder this `SKILL.md` lives in) and append `/scripts/optimize.sh`. Using the absolute path means the command works regardless of the current working directory, and the skill stays portable no matter where it's installed. The script self-locates the Python project relative to itself, so no other paths need configuring.
>
> The first run installs the `gpt_optimizer` package automatically (`pip install -e`) if it isn't already importable, so allow extra time for the initial invocation.

### Available flags

Use these flags based on the user's request. Each flag targets a specific analysis pass, so picking the right one gives faster, more relevant results:

| Flag | When to use | Why |
|------|-------------|-----|
| `--check conflicts` | User asks to check for contradictions or conflicting instructions | Runs only the contradiction-detection agent, which is faster and more focused than a full optimize pass |
| `--check ambiguity` | User asks to find vague or ambiguous language | Isolates ambiguity analysis so findings aren't buried among other suggestions |
| `--check output_format` | User asks to validate output format instructions | Specifically checks whether the prompt's output schema is well-defined and unambiguous |
| `--changes "description"` | User describes a specific change they want (e.g., "make it more concise") | Applies a targeted custom change rather than a full rewrite, preserving the user's original intent |
| `--messages '<json>'` | The prompt ships with few-shot example turns (User:/Assistant: blocks or a messages list) | Activates the few-shot consistency checker so examples that violate the prompt's rules get detected and rewritten into `new_messages` |
| `--mode pro` | User asks for thorough/deep analysis, or the prompt is long and complex | Runs all agents with deeper analysis — takes longer but catches more subtle issues |
| `--mode instant` | User asks for a quick pass | Runs a lightweight single-pass optimization for speed |
| `--target <model>` | User specifies a target model to optimize for (default: gpt-5.4) | Tailors optimization advice for the target model's strengths and limitations |
| `--model <model>` | Override which model runs the optimizer agents | Useful for testing or cost control — lets you run the optimizer itself on a cheaper/different model |

### Examples

```bash
# Default optimization
"<skill-dir>/scripts/optimize.sh" "You are a helpful assistant..."

# Contradiction check only
"<skill-dir>/scripts/optimize.sh" "You are a helpful assistant..." --check conflicts

# Pro mode with custom changes
"<skill-dir>/scripts/optimize.sh" "You are a helpful assistant..." --mode pro --changes "make it more concise"

# Optimize for a specific model
"<skill-dir>/scripts/optimize.sh" "You are a helpful assistant..." --target gpt-5.4

# Prompt that ships with few-shot examples — optimize the prompt AND check the examples.
# Pass only the system instructions as the prompt; pass the example turns via --messages.
"<skill-dir>/scripts/optimize.sh" "Always respond with exactly one sentence." \
  --messages '[{"role":"user","content":"What is Python?"},{"role":"assistant","content":"Python is a high-level programming language. It was created by Guido van Rossum. It is widely used for web development, data science, and automation."}]'
```

## Step 3: Handle errors

If the optimizer fails, diagnose and help the user:

| Error | What to tell the user |
|-------|----------------------|
| **Authentication failure** (401, "No authentication configured") | "Run `az login` to authenticate with Microsoft Entra ID." |
| **API timeout or 5xx error** | "The Azure OpenAI endpoint is temporarily unavailable. Try again in a minute." |
| **Rate limit (429)** | "You've hit the API rate limit. Wait 30–60 seconds and try again, or use `--mode instant` for a lighter request." |
| **Invalid JSON output** | "The optimizer returned unexpected output. Try re-running the command. If this happens repeatedly, the prompt may contain special characters that need escaping." |
| **Script not found** | "The optimizer wrapper script was not found. Make sure this skill is installed intact — `scripts/optimize.sh` and the `gpt_optimizer/` package should sit alongside this `SKILL.md`." |

## Step 4: Present results

Parse the JSON output and present findings in a way that's immediately useful to the user. The goal is to help them understand *what changed and why* — not to dump raw data.

### Output quality criteria

A good presentation:

1. **Diff first** — Show what changed prominently at the top, because this is what users care about most. Use ~~strikethrough~~ for removed text and **bold** for added text. This visual comparison is the single most valuable output.
2. **Plain-language summary** — Summarize the changes in 1–2 sentences. Explain the "why" behind each change, not just the "what". Example: "Removed conflicting word-count limits (under 100 vs. over 300) and kept the concise version."
3. **Findings and changes** — The `comments` array contains two kinds of items: `finding` (a problem the optimizer detected) and `explanation` (a specific edit it made, now one entry per change). Translate both into plain language and group related items, so the user sees the problems found *and* exactly how each was resolved. Don't just repeat the raw JSON `reason` strings.
4. **Optimized prompt** — The full `new_developer_message` in a fenced code block so the user can copy-paste it directly.
5. **Corrected examples** — If `new_messages` is non-empty (only happens when you passed `--messages`), show the corrected example turns too, ideally as a diff against the originals. A few-shot example that contradicts the prompt is itself a defect, so this is a key part of the result — don't omit it.

### When no issues are found

If `issues_found` is `false`/`null` and there are no finding-type comments, tell the user their prompt looks good! Suggest they try `--mode pro` for a deeper analysis or `--check conflicts` for a targeted check if they want extra confidence.

## Step 5: Offer follow-up actions

After presenting results, offer these options so the user knows what's possible next:

- "Would you like me to apply this optimized prompt to your file?"
- "Run a targeted check (conflicts / ambiguity / format)?"
- "Optimize again with `--mode pro` for deeper analysis?"
- "Optimize for a different target model?"

## Environment

The optimizer calls `gpt-5.4` via Azure OpenAI. Two things determine the run:
the **endpoint** (which Azure subscription is billed) and the **identity** (who is
calling). Both are read from the `.env` bundled alongside this skill, which
`optimize.sh` loads automatically. Before every call, `optimize.sh` prints the
resolved identity and endpoint to stderr (e.g. `-> optimizer auth: … | endpoint
(billed): …`) so the billing target is never a surprise.

**Default config lives in `.env`** (gitignored): set `AZURE_OPENAI_ENDPOINT` to the
resource you want billed, `OPTIMIZER_MODEL` to the deployment name, and
`OPTIMIZER_AUTH` to the identity mode. Keep all environment-specific values
(endpoints, subscription IDs, accounts) in `.env` only — never commit them.

**Authentication modes** (set `OPTIMIZER_AUTH`, default `auto`):
- `windows` — **WSL → Windows `az` bridge.** Microsoft work accounts are usually
  blocked by Conditional Access (AADSTS53003) when logging in from the unmanaged
  Linux side of WSL, but the Windows host is managed and already signed in. The
  wrapper borrows a short-lived Entra token from `powershell.exe az` for that
  call. Requires the work account to be logged in on the Windows side
  (`az login` in Windows once). Optionally pin the tenant/subscription with
  `OPTIMIZER_AZ_SUBSCRIPTION`.
- `az` — use this shell's `az login` (e.g. personal use on the Linux side).
- `sp` — service principal via `AZURE_CLIENT_ID`/`AZURE_TENANT_ID`/`AZURE_CLIENT_SECRET`.
- `key` — `AZURE_OPENAI_API_KEY` env or `--api-key <key>`.

**Switching billing target:** edit `AZURE_OPENAI_ENDPOINT` (and the matching
`OPTIMIZER_AUTH`) in `.env`. Because identity and endpoint must belong to the same
tenant, a mismatch fails safely (e.g. a token from one tenant against another
tenant's endpoint is denied) rather than silently billing the wrong subscription.

If authentication fails on the work account from WSL, the fix is almost always to
run `az login` on the **Windows** side, not the Linux side.
