"""Parallel multi-agent orchestrator and Synthesizer deduplication node."""

import asyncio
import fnmatch
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from app.agents import logic, security, tests
from app.config import RepoAuditPolicy, Settings, get_settings, load_repo_policy
from app.llm_client import run_agent_with_tools
from app.schemas import (
    AgentReport,
    AgentTelemetry,
    AuditFinding,
    AuditMetrics,
    DiffFile,
    ParsedDiff,
    Severity,
    SynthesizedReview,
    TestGapItem,
)
from app.tools import ToolRegistry

logger = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class FilteredDiffResult:
    """Result of applying ignore globs and character budgets to a parsed diff."""

    diff_text: str
    changed_files: list[str]
    skipped_files: list[str]
    truncated_files: list[str]


def _matches_ignore_globs(file_path: str, globs: tuple[str, ...]) -> bool:
    """Return True if a relative POSIX file path matches any ignore glob pattern."""
    posix = file_path.replace("\\", "/").lstrip("./")
    basename = PurePosixPath(posix).name
    for pattern in globs:
        clean_pat = pattern.strip().lstrip("./")
        if not clean_pat:
            continue
        if fnmatch.fnmatch(posix, clean_pat) or fnmatch.fnmatch(basename, clean_pat):
            return True
        if clean_pat.endswith("/**"):
            prefix = clean_pat[:-3].rstrip("/")
            if posix == prefix or posix.startswith(f"{prefix}/"):
                return True
    return False


def filter_and_budget_diff(
    parsed: ParsedDiff,
    policy: RepoAuditPolicy,
) -> FilteredDiffResult:
    """Filter out lockfiles/generated/ignored files and enforce per-file and total size budgets."""
    ignore_globs = policy.all_ignore_globs
    kept_chunks: list[str] = []
    kept_files: list[str] = []
    skipped_files: list[str] = []
    truncated_files: list[str] = []
    remaining_budget = policy.max_diff_chars

    for diff_file in parsed.files:
        if _matches_ignore_globs(diff_file.path, ignore_globs):
            skipped_files.append(diff_file.path)
            continue

        hunk = diff_file.diff_hunk
        if "Binary files " in hunk and " differ" in hunk:
            skipped_files.append(diff_file.path)
            continue

        if len(hunk) > policy.max_file_diff_chars:
            hunk = (
                f"{hunk[:policy.max_file_diff_chars]}\n"
                f"... [file diff truncated at {policy.max_file_diff_chars} chars]"
            )
            truncated_files.append(diff_file.path)

        if remaining_budget <= 0:
            skipped_files.append(diff_file.path)
            continue

        if len(hunk) > remaining_budget:
            if remaining_budget >= 500:
                hunk = (
                    f"{hunk[:remaining_budget]}\n"
                    f"... [diff truncated to fit {policy.max_diff_chars} char budget]"
                )
                truncated_files.append(diff_file.path)
            else:
                skipped_files.append(diff_file.path)
                continue

        kept_chunks.append(hunk)
        kept_files.append(diff_file.path)
        remaining_budget -= len(hunk)

    return FilteredDiffResult(
        diff_text="\n".join(kept_chunks),
        changed_files=kept_files,
        skipped_files=skipped_files,
        truncated_files=list(dict.fromkeys(truncated_files)),
    )


def enforce_review_invariants(
    review: SynthesizedReview,
    *,
    min_confidence: float,
    blocking_severities: set[Severity] | None = None,
) -> SynthesizedReview:
    """Enforce deterministic confidence filtering, deduplication, and approval rules."""
    effective_blocking = (
        blocking_severities
        if blocking_severities is not None
        else {Severity.CRITICAL, Severity.HIGH}
    )
    cleaned_findings = deduplicate_findings(
        review.inline_findings,
        min_confidence=min_confidence,
    )
    cleaned_tests = deduplicate_test_gaps(review.suggested_tests)
    has_blocking = any(f.severity in effective_blocking for f in cleaned_findings)
    return SynthesizedReview(
        summary_markdown=review.summary_markdown,
        inline_findings=cleaned_findings,
        suggested_tests=cleaned_tests,
        approve_recommended=not has_blocking,
        metrics=review.metrics,
    )


async def synthesize_reports(
    reports: list[AgentReport],
    changed_files: list[str],
    *,
    settings: Settings | None = None,
    min_confidence: float | None = None,
    blocking_severities: set[Severity] | None = None,
    failed_agents: list[str] | None = None,
    telemetry_sink: list[AgentTelemetry] | None = None,
    trace_id: str | None = None,
) -> SynthesizedReview:
    """Synthesize specialist agent reports via LLM and enforce deterministic invariants."""
    cfg = settings or get_settings()
    threshold = min_confidence if min_confidence is not None else cfg.MIN_CONFIDENCE_THRESHOLD
    effective_blocking = (
        blocking_severities
        if blocking_severities is not None
        else {Severity.CRITICAL, Severity.HIGH}
    )
    blocking_names = ", ".join(sorted(s.value for s in effective_blocking)) or "(none)"

    serialized_reports = json.dumps(
        [report.model_dump(mode="json") for report in reports],
        indent=2,
    )
    files_list = "\n".join(f"- {path}" for path in changed_files) or "- (none)"
    partial_note = ""
    if failed_agents:
        failed_list = ", ".join(entry.split(":", 1)[0] for entry in failed_agents)
        partial_note = (
            f"\nPARTIAL AUDIT WARNING: The following specialist(s) failed to run: {failed_list}. "
            "Do NOT claim the PR is clean or recommend approval; set `approve_recommended = false` "
            "and clearly state that coverage is incomplete.\n"
        )
    user_prompt = (
        f"MIN_CONFIDENCE_THRESHOLD: {threshold}\n"
        f"BLOCKING_SEVERITIES: {blocking_names}\n"
        f"{partial_note}\n"
        f"Changed files:\n{files_list}\n\n"
        f"Raw specialist agent reports:\n```json\n{serialized_reports}\n```\n\n"
        "Filter findings below MIN_CONFIDENCE_THRESHOLD, deduplicate true duplicate findings "
        "on the same file and overlapping line ranges (keeping the higher-severity, clearer "
        "explanation while preserving distinct root causes), set `approve_recommended = false` "
        "if any finding with a blocking severity remains (else `true`), and write a crisp "
        "`summary_markdown`."
    )

    synthesized = await run_agent_with_tools(
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=SynthesizedReview,
        tools=None,
        settings=cfg,
        telemetry_stage="synthesizer",
        telemetry_sink=telemetry_sink,
        trace_id=trace_id,
    )
    return enforce_review_invariants(
        synthesized,
        min_confidence=threshold,
        blocking_severities=effective_blocking,
    )


async def audit_diff(
    diff_text: str,
    *,
    repo_root: Path | None = None,
    settings: Settings | None = None,
    policy: RepoAuditPolicy | None = None,
) -> SynthesizedReview:
    """Run the full parallel multi-agent PR audit pipeline on a unified diff."""
    started = time.perf_counter()
    cfg = settings or get_settings()
    parsed = parse_diff(diff_text)

    if not diff_text.strip() or not parsed.changed_files:
        return SynthesizedReview(
            summary_markdown="No code changes detected in the provided diff.",
            inline_findings=[],
            suggested_tests=[],
            approve_recommended=True,
            metrics=AuditMetrics(total_duration_seconds=round(time.perf_counter() - started, 2)),
        )

    effective_root = repo_root if repo_root is not None else cfg.resolved_repo_root
    repo_policy = policy if policy is not None else load_repo_policy(effective_root)
    filtered = filter_and_budget_diff(parsed, repo_policy)

    if not filtered.changed_files:
        skipped_list = ", ".join(f"`{p}`" for p in filtered.skipped_files[:10])
        suffix = (
            f" (+{len(filtered.skipped_files) - 10} more)"
            if len(filtered.skipped_files) > 10
            else ""
        )
        return SynthesizedReview(
            summary_markdown=(
                "No auditable source code changes detected. "
                f"Skipped {len(filtered.skipped_files)} ignored/generated file(s): "
                f"{skipped_list}{suffix}."
            ),
            inline_findings=[],
            suggested_tests=[],
            approve_recommended=True,
            metrics=AuditMetrics(
                total_duration_seconds=round(time.perf_counter() - started, 2),
                skipped_files=filtered.skipped_files,
                truncated_files=filtered.truncated_files,
            ),
        )

    tool_registry = ToolRegistry(repo_root=effective_root)
    telemetry_sink: list[AgentTelemetry] = []
    audit_trace_id = uuid.uuid4().hex
    effective_threshold = (
        repo_policy.min_confidence_threshold
        if repo_policy.min_confidence_threshold is not None
        else cfg.MIN_CONFIDENCE_THRESHOLD
    )
    blocking_set = set(repo_policy.block_on_severities)

    specialist_specs = [
        (
            "security_agent",
            security.analyze(
                filtered.diff_text,
                filtered.changed_files,
                tool_registry,
                settings=cfg,
                custom_rules=repo_policy.custom_rules,
                telemetry_sink=telemetry_sink,
                trace_id=audit_trace_id,
            ),
        ),
        (
            "logic_agent",
            logic.analyze(
                filtered.diff_text,
                filtered.changed_files,
                tool_registry,
                settings=cfg,
                custom_rules=repo_policy.custom_rules,
                telemetry_sink=telemetry_sink,
                trace_id=audit_trace_id,
            ),
        ),
        (
            "tests_agent",
            tests.analyze(
                filtered.diff_text,
                filtered.changed_files,
                tool_registry,
                settings=cfg,
                custom_rules=repo_policy.custom_rules,
                telemetry_sink=telemetry_sink,
                trace_id=audit_trace_id,
            ),
        ),
    ]

    raw_results = await asyncio.gather(
        *(coro for _, coro in specialist_specs),
        return_exceptions=True,
    )

    successful_reports: list[AgentReport] = []
    failed_agents: list[str] = []
    for (agent_name, _), result in zip(specialist_specs, raw_results, strict=True):
        if isinstance(result, BaseException):
            logger.error("Specialist agent %s failed: %s", agent_name, result)
            failed_agents.append(f"{agent_name}: {type(result).__name__}: {result}")
        else:
            successful_reports.append(result)

    if not successful_reports:
        raise RuntimeError(
            "All specialist audit agents failed: " + "; ".join(failed_agents)
        )

    review = await synthesize_reports(
        successful_reports,
        filtered.changed_files,
        settings=cfg,
        min_confidence=effective_threshold,
        blocking_severities=blocking_set,
        failed_agents=failed_agents,
        telemetry_sink=telemetry_sink,
        trace_id=audit_trace_id,
    )

    budget_notes: list[str] = []
    if failed_agents:
        failed_names = ", ".join(f"`{entry.split(':', 1)[0]}`" for entry in failed_agents)
        budget_notes.append(
            f"> [!WARNING]\n> **Partial audit:** {failed_names} failed to complete. "
            "Auto-approval has been disabled until a full audit succeeds."
        )
    if filtered.skipped_files:
        preview = ", ".join(f"`{p}`" for p in filtered.skipped_files[:8])
        extra = (
            f" (+{len(filtered.skipped_files) - 8} more)"
            if len(filtered.skipped_files) > 8
            else ""
        )
        budget_notes.append(
            f"*Skipped {len(filtered.skipped_files)} ignored/generated file(s): {preview}{extra}.*"
        )
    if filtered.truncated_files:
        preview = ", ".join(f"`{p}`" for p in filtered.truncated_files[:8])
        budget_notes.append(
            f"*Truncated oversized diff(s) to fit budget: {preview}.*"
        )

    summary_markdown = review.summary_markdown
    if budget_notes:
        summary_markdown = f"{summary_markdown.strip()}\n\n" + "\n\n".join(budget_notes)

    metrics = AuditMetrics(
        total_duration_seconds=round(time.perf_counter() - started, 2),
        skipped_files=filtered.skipped_files,
        truncated_files=filtered.truncated_files,
        failed_agents=failed_agents,
        agents=telemetry_sink,
    )
    return review.model_copy(
        update={
            "summary_markdown": summary_markdown,
            "approve_recommended": False if failed_agents else review.approve_recommended,
            "metrics": metrics,
        }
    )
