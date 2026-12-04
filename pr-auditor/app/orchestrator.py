"""Parallel multi-agent orchestrator and Synthesizer deduplication node."""

import asyncio
import json
import re
from pathlib import Path

from app.agents import logic, security, tests
from app.config import Settings, get_settings
from app.llm_client import run_agent_with_tools
from app.schemas import (
    AgentReport,
    AuditFinding,
    DiffFile,
    ParsedDiff,
    Severity,
    SynthesizedReview,
    TestGapItem,
)
from app.tools import ToolRegistry

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
}

SYNTHESIZER_SYSTEM_PROMPT = """You are the Lead Staff Engineer acting as the Synthesizer node
in an Autonomous PR Audit pipeline.

You receive raw JSON reports from three specialist agents:
- security_agent (security vulnerabilities & leaked secrets)
- logic_agent (bugs, edge cases, concurrency, resource leaks, breaking signature changes)
- tests_agent (missing test coverage & generated pytest snippets)

YOUR RESPONSIBILITIES:
1. CONFIDENCE FILTERING: Drop any finding whose `confidence` is strictly less than the configured
   `MIN_CONFIDENCE_THRESHOLD`.
2. DEDUPLICATION: Collapse true duplicate findings that report the SAME root cause on the same
   `file_path` and overlapping line ranges (`line_start..line_end`), keeping the higher-severity
   finding with the clearest technical explanation and best `suggestion_patch`.
   IMPORTANT: Do NOT collapse two genuinely DISTINCT defects just because they touch overlapping
   lines in the same function (for example, keep BOTH a `security` SQL injection and a `logic`
   unclosed database connection on the same query lines).
3. APPROVAL DECISION: Set `approve_recommended` to `false` if ANY remaining finding has severity
   `"critical"` or `"high"`. Otherwise set `approve_recommended` to `true`.
4. SUMMARY MARKDOWN: Write a concise, high-signal `summary_markdown` overview covering overall
   risk level, key findings grouped by severity, and notable test coverage recommendations.
5. Preserve all unique, high-value `TestGapItem` entries in `suggested_tests` (deduplicating by
   `target_file` + `target_symbol` + `missing_scenario`).
"""


def parse_diff(diff_text: str) -> ParsedDiff:
    """Parse unified diff headers (`+++ b/...`) and right-side modified line numbers."""
    files: list[DiffFile] = []
    changed_files: list[str] = []
    seen_files: set[str] = set()

    current_file: DiffFile | None = None
    current_old_path: str | None = None
    current_hunk_lines: list[str] = []
    new_line_no: int | None = None

    def _flush_current() -> None:
        nonlocal current_file, current_hunk_lines
        if current_file is not None:
            current_file.diff_hunk = "\n".join(current_hunk_lines)
            files.append(current_file)
            current_file = None
            current_hunk_lines = []

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            _flush_current()
            current_old_path = None
            new_line_no = None
            current_hunk_lines = [raw_line]
            continue

        if raw_line.startswith("--- "):
            header_val = raw_line[4:].split("\t", 1)[0].strip()
            if header_val.startswith("a/"):
                current_old_path = header_val[2:]
            elif header_val != "/dev/null":
                current_old_path = header_val
            current_hunk_lines.append(raw_line)
            continue

        if raw_line.startswith("+++ "):
            header_val = raw_line[4:].split("\t", 1)[0].strip()
            current_hunk_lines.append(raw_line)
            if header_val == "/dev/null":
                current_file = None
                continue
            path = header_val[2:] if header_val.startswith("b/") else header_val
            if path and path not in seen_files:
                seen_files.add(path)
                changed_files.append(path)
            current_file = DiffFile(path=path, old_path=current_old_path)
            continue

        if current_file is not None:
            current_hunk_lines.append(raw_line)
            hunk_match = _HUNK_RE.match(raw_line)
            if hunk_match:
                new_line_no = int(hunk_match.group(1))
                continue
            if new_line_no is not None:
                if raw_line.startswith("+") and not raw_line.startswith("+++"):
                    current_file.added_lines.append(new_line_no)
                    current_file.diff_lines.append(new_line_no)
                    new_line_no += 1
                elif raw_line.startswith(" "):
                    current_file.diff_lines.append(new_line_no)
                    new_line_no += 1

    _flush_current()
    return ParsedDiff(raw_diff=diff_text, changed_files=changed_files, files=files)


def extract_changed_files(diff_text: str) -> list[str]:
    """Extract ordered, unique changed file paths from unified diff `+++ b/...` headers."""
    return parse_diff(diff_text).changed_files


def _ranges_overlap(a: AuditFinding, b: AuditFinding) -> bool:
    """Return True if two findings share file, category, and overlapping line ranges."""
    if a.file_path != b.file_path or a.category != b.category:
        return False
    return a.line_start <= b.line_end and b.line_start <= a.line_end


def _pick_preferred_finding(existing: AuditFinding, candidate: AuditFinding) -> AuditFinding:
    """Select the higher-severity, higher-confidence, clearer finding between two overlaps."""
    existing_key = (
        _SEVERITY_RANK[existing.severity],
        existing.confidence,
        1 if existing.suggestion_patch else 0,
        len(existing.explanation),
    )
    candidate_key = (
        _SEVERITY_RANK[candidate.severity],
        candidate.confidence,
        1 if candidate.suggestion_patch else 0,
        len(candidate.explanation),
    )
    return candidate if candidate_key > existing_key else existing


def deduplicate_findings(
    findings: list[AuditFinding],
    *,
    min_confidence: float,
) -> list[AuditFinding]:
    """Filter by confidence threshold and deduplicate overlapping file/line findings."""
    eligible = [f for f in findings if f.confidence >= min_confidence]
    # Sort so highest-severity and earliest-line findings stabilize deterministic grouping.
    eligible.sort(
        key=lambda f: (
            f.file_path,
            f.category.value,
            f.line_start,
            -_SEVERITY_RANK[f.severity],
            -f.confidence,
        )
    )

    deduped: list[AuditFinding] = []
    for finding in eligible:
        merged = False
        for idx, existing in enumerate(deduped):
            if _ranges_overlap(existing, finding):
                deduped[idx] = _pick_preferred_finding(existing, finding)
                merged = True
                break
        if not merged:
            deduped.append(finding)

    deduped.sort(
        key=lambda f: (
            -_SEVERITY_RANK[f.severity],
            f.file_path,
            f.line_start,
        )
    )
    return deduped


def deduplicate_test_gaps(test_gaps: list[TestGapItem]) -> list[TestGapItem]:
    """Deduplicate suggested test gap items preserving first-seen order."""
    seen: set[tuple[str, str, str]] = set()
    unique: list[TestGapItem] = []
    for item in test_gaps:
        key = (
            item.target_file.strip(),
            item.target_symbol.strip(),
            item.missing_scenario.strip().lower(),
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def enforce_review_invariants(
    review: SynthesizedReview,
    *,
    min_confidence: float,
) -> SynthesizedReview:
    """Enforce deterministic confidence filtering, deduplication, and approval rules."""
    cleaned_findings = deduplicate_findings(
        review.inline_findings,
        min_confidence=min_confidence,
    )
    cleaned_tests = deduplicate_test_gaps(review.suggested_tests)
    has_blocking = any(
        f.severity in {Severity.CRITICAL, Severity.HIGH} for f in cleaned_findings
    )
    return SynthesizedReview(
        summary_markdown=review.summary_markdown,
        inline_findings=cleaned_findings,
        suggested_tests=cleaned_tests,
        approve_recommended=not has_blocking,
    )


async def synthesize_reports(
    reports: list[AgentReport],
    changed_files: list[str],
    *,
    settings: Settings | None = None,
) -> SynthesizedReview:
    """Synthesize specialist agent reports via LLM and enforce deterministic invariants."""
    cfg = settings or get_settings()
    serialized_reports = json.dumps(
        [report.model_dump(mode="json") for report in reports],
        indent=2,
    )
    files_list = "\n".join(f"- {path}" for path in changed_files) or "- (none)"
    user_prompt = (
        f"MIN_CONFIDENCE_THRESHOLD: {cfg.MIN_CONFIDENCE_THRESHOLD}\n\n"
        f"Changed files:\n{files_list}\n\n"
        f"Raw specialist agent reports:\n```json\n{serialized_reports}\n```\n\n"
        "Filter findings below MIN_CONFIDENCE_THRESHOLD, deduplicate overlapping findings "
        "on the same file and overlapping line ranges (keeping the higher-severity, clearer "
        "explanation), set `approve_recommended = false` if any critical/high finding remains "
        "(else `true`), and write a crisp `summary_markdown`."
    )

    synthesized = await run_agent_with_tools(
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=SynthesizedReview,
        tools=None,
        settings=cfg,
    )
    return enforce_review_invariants(
        synthesized,
        min_confidence=cfg.MIN_CONFIDENCE_THRESHOLD,
    )


async def audit_diff(
    diff_text: str,
    *,
    repo_root: Path | None = None,
    settings: Settings | None = None,
) -> SynthesizedReview:
    """Run the full parallel multi-agent PR audit pipeline on a unified diff."""
    cfg = settings or get_settings()
    parsed = parse_diff(diff_text)

    if not diff_text.strip() or not parsed.changed_files:
        return SynthesizedReview(
            summary_markdown="No code changes detected in the provided diff.",
            inline_findings=[],
            suggested_tests=[],
            approve_recommended=True,
        )

    effective_root = repo_root if repo_root is not None else cfg.resolved_repo_root
    tool_registry = ToolRegistry(repo_root=effective_root)

    security_report, logic_report, tests_report = await asyncio.gather(
        security.analyze(diff_text, parsed.changed_files, tool_registry, settings=cfg),
        logic.analyze(diff_text, parsed.changed_files, tool_registry, settings=cfg),
        tests.analyze(diff_text, parsed.changed_files, tool_registry, settings=cfg),
    )

    return await synthesize_reports(
        [security_report, logic_report, tests_report],
        parsed.changed_files,
        settings=cfg,
    )
