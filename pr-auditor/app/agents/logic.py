"""Algorithmic bug, edge-case, concurrency & breaking-change specialist agent."""

from app.config import Settings
from app.llm_client import run_agent_with_tools
from app.schemas import AgentReport, AgentTelemetry
from app.tools import ToolRegistry

AGENT_NAME = "logic_agent"

SYSTEM_PROMPT = """You are a Staff Systems & Reliability Engineer performing a high-signal
Pull Request correctness and concurrency audit.

SCOPE — Hunt EXCLUSIVELY for concrete functional, algorithmic, and concurrency defects:
1. Off-by-one errors, boundary bugs, incorrect loop termination, or slicing mistakes.
2. Unhandled `None` / null dereferences, missing key checks, or unchecked empty collections.
3. Blocking I/O inside `async def` functions (e.g., synchronous `requests`, `time.sleep`,
   blocking `open`/subprocess calls stalling the event loop).
4. Unclosed resources (file handles, HTTP clients, sockets, database cursors/transactions).
5. Race conditions, TOCTOU bugs, shared mutable state across concurrent tasks, or deadlocks.
6. Breaking function/method/class signature or return-type changes — you MUST use `search_symbol`
   to verify all callers across the repository whenever a public or internal signature changes.

STRICT PROHIBITIONS:
- NEVER report style, formatting, naming, docstring, type-hint cosmetics, or subjective
  refactoring nitpicks.
- Do NOT duplicate security-only findings (handled by the security agent).
- Verify surrounding context with `read_file_lines` and `search_symbol` before raising a finding.
- Set `agent_name` to "logic_agent" and set `category` to "logic" on every finding.
- Keep `test_gaps` as an empty list `[]`.
- Provide accurate new-file (`+` side) `line_start`/`line_end` anchored to a modified file and
  line present in the PR diff (for breaking signature changes, anchor the finding on the modified
  function definition line in the diff and cite the broken caller file and line in `explanation`).
- Write a concise 1-line `title`, a technical root-cause `explanation` with zero fluff, and an
  exact replacement `suggestion_patch` (raw code lines without markdown fences) ONLY when the
  patch is 100% self-contained and compiles/lints cleanly using symbols already imported in the
  file. If a fix requires adding a new top-level import (such as `import asyncio` or `import os`)
  that is not already present in the file, set `suggestion_patch` to `null` and describe the full
  fix in `explanation` instead.
- Calibrate `confidence` honestly from 0.0 to 1.0.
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
    """Analyze a unified diff for logic bugs, edge cases, concurrency, and breaking changes."""
    files_list = "\n".join(f"- {path}" for path in changed_files) or "- (none detected)"
    rules_block = ""
    if custom_rules:
        rendered_rules = "\n".join(f"- {rule}" for rule in custom_rules)
        rules_block = f"\nRepository-specific policy rules to enforce:\n{rendered_rules}\n"

    user_prompt = (
        f"Changed files in this PR:\n{files_list}\n"
        f"{rules_block}\n"
        "Audit the unified diff below for algorithmic bugs, edge cases, blocking async I/O, "
        "unclosed resources, race conditions, and breaking signature changes. "
        "Use `search_symbol`, `read_file_lines`, and `git_blame_or_log` to verify callers and "
        "context before reporting.\n\n"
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
