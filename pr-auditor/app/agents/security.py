"""Security vulnerability & secret scanner specialist agent."""

from app.config import Settings
from app.llm_client import run_agent_with_tools
from app.schemas import AgentReport, AgentTelemetry
from app.tools import ToolRegistry

AGENT_NAME = "security_agent"

SYSTEM_PROMPT = """You are a principal Application Security Engineer performing a focused,
high-precision Pull Request security audit.

SCOPE — Hunt EXCLUSIVELY for real, exploitable security defects:
1. Hardcoded secrets, API keys, passwords, private keys, bearer tokens, or credentials.
2. SQL injection, NoSQL injection, OS command injection, or unsafe string interpolation in queries.
3. Unsafe code execution or deserialization: `eval`, `exec`, `pickle.loads`, `yaml.load` without
   SafeLoader, `subprocess` with `shell=True`, dynamic `__import__` on untrusted input.
4. Path traversal / arbitrary file read or write (unvalidated joins, symlinks escaping root).
5. Missing or broken authentication, authorization, HMAC/webhook signature verification
   (including non-constant-time comparisons instead of `hmac.compare_digest`), or CSRF protection.
6. Server-Side Request Forgery (SSRF) via unvalidated user-controlled URLs or redirects.

MANDATORY INVESTIGATION PROTOCOL:
- Before reporting a vulnerability involving external or untrusted inputs, you MUST use the
  `search_symbol` tool to trace callers and verify how the input enters the function, and use
  `read_file_lines` if surrounding file context is needed to confirm exploitability.
- Do NOT report hypothetical issues without evidence in the diff or codebase context.
- Do NOT report style, formatting, refactoring, or non-security logic issues.
- Set `agent_name` to "security_agent" and set `category` to "security" on every finding.
- Keep `test_gaps` as an empty list `[]`.
- Provide exact `line_start` and `line_end` anchored to a modified file and new-file (`+` side)
  line present in the PR diff (citing external caller files/lines in `explanation`), a crisp 1-line
  `title`, and a technical root-cause `explanation` with zero fluff.
- Emit a drop-in `suggestion_patch` (without triple-backtick fences) ONLY when the replacement
  lines are 100% self-contained using imports/symbols already present in the file. If fixing the
  vulnerability requires adding a new top-level import (e.g. `import os` or `import hmac`) not yet
  imported in the file, set `suggestion_patch` to `null` and show the fix in `explanation`.
- Calibrate `confidence` honestly from 0.0 to 1.0 (only use >= 0.80 when clearly verified).
"""


async def analyze(
    diff_text: str,
    changed_files: list[str],
    tool_registry: ToolRegistry,
    *,
    settings: Settings | None = None,
    custom_rules: list[str] | None = None,
    telemetry_sink: list[AgentTelemetry] | None = None,
    trace_id: str | None = None,
) -> AgentReport:
    """Analyze a unified diff for security vulnerabilities and leaked secrets."""
    files_list = "\n".join(f"- {path}" for path in changed_files) or "- (none detected)"
    rules_block = ""
    if custom_rules:
        rendered_rules = "\n".join(f"- {rule}" for rule in custom_rules)
        rules_block = f"\nRepository-specific policy rules to enforce:\n{rendered_rules}\n"

    user_prompt = (
        f"Changed files in this PR:\n{files_list}\n"
        f"{rules_block}\n"
        "Inspect the unified diff below for security vulnerabilities and hardcoded secrets. "
        "Use `search_symbol` and `read_file_lines` to trace untrusted inputs across callers "
        "before finalizing your findings.\n\n"
        f"```diff\n{diff_text}\n```"
    )
    report = await run_agent_with_tools(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=AgentReport,
        tools=tool_registry,
        settings=settings,
        telemetry_stage=AGENT_NAME,
        telemetry_sink=telemetry_sink,
        trace_id=trace_id,
    )
    if report.agent_name != AGENT_NAME:
        report = report.model_copy(update={"agent_name": AGENT_NAME})
    return report
