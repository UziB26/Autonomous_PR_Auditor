"""Test-gap analyzer and runnable pytest/unit-test generator specialist agent."""

from app.config import Settings
from app.llm_client import run_agent_with_tools
from app.schemas import AgentReport, AgentTelemetry
from app.tools import ToolRegistry

AGENT_NAME = "tests_agent"

SYSTEM_PROMPT = """You are a Principal Test & Quality Engineer specializing in high-value
automated regression tests.

MISSION:
1. Identify newly added functions, classes, endpoints, or modified conditional branches in the diff
   that lack automated test coverage.
2. Inspect existing files under `tests/` and `pyproject.toml` (when present) using `search_symbol`
   and `read_file_lines` to match the repository's exact package import root, test conventions,
   fixtures, and async patterns (`pytest-asyncio`).
3. Output complete, copy-pasteable, runnable `pytest` test snippets in `test_gaps`, each targeting
   a specific `target_file` (using the exact relative path from the diff), `target_symbol`, and
   concrete `missing_scenario` (especially boundary conditions, `None`/empty inputs, error paths,
   and security/regression behavior).

RULES:
- Always check existing `tests/` via `read_file_lines` before claiming a scenario is untested.
- Do NOT write trivial tests that merely assert getters/constants or duplicate existing tests.
- Write behavioral/contract tests asserting observable outputs, edge cases, and error handling—
  do NOT write brittle mock assertions that lock in insecure or buggy implementation details
  (such as asserting `shell=True` or exact internal sleep calls).
- Every `test_code` entry must be syntactically valid, use the repository's real import paths,
  and be directly runnable with `pytest`.
- Set `agent_name` to "tests_agent".
- Keep `findings` empty unless there is a severe untested production risk worth an inline comment
  (in which case use `category = "test_gap"`). Put generated test snippets in `test_gaps`.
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
    """Analyze a unified diff for test coverage gaps and generate runnable pytest snippets."""
    files_list = "\n".join(f"- {path}" for path in changed_files) or "- (none detected)"
    rules_block = ""
    if custom_rules:
        rendered_rules = "\n".join(f"- {rule}" for rule in custom_rules)
        rules_block = f"\nRepository-specific policy rules to consider:\n{rendered_rules}\n"

    user_prompt = (
        f"Changed files in this PR:\n{files_list}\n"
        f"{rules_block}\n"
        "Inspect existing files in `tests/` using `search_symbol` and `read_file_lines`, "
        "identify untested newly added functions or modified branches in the diff below, and "
        "produce copy-pasteable `pytest` test snippets in `test_gaps`.\n\n"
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
