"""Async GitHub REST API client for fetching PR diffs and posting idempotent inline reviews."""

import asyncio
import hashlib
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.orchestrator import parse_diff
from app.schemas import AuditFinding, AuditMetrics, Severity, SynthesizedReview, TestGapItem

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"

_SEVERITY_BADGES: dict[Severity, str] = {
    Severity.CRITICAL: "**[CRITICAL]**",
    Severity.HIGH: "**[HIGH]**",
    Severity.MEDIUM: "**[MEDIUM]**",
    Severity.LOW: "**[LOW]**",
}

_MARKER_RE = re.compile(
    r"<!--\s*pr-auditor:category=([a-z_]+);fp=([a-f0-9]+)\s*-->",
    re.IGNORECASE,
)
_LEGACY_HEADER_RE = re.compile(
    r"^\*\*\[(?:CRITICAL|HIGH|MEDIUM|LOW)\]\*\*\s+`(security|logic|test_gap)`\s+—\s+",
)


@dataclass(frozen=True)
class ExistingAuditComment:
    """Normalized metadata for an existing inline comment authored by pr-auditor."""

    path: str
    line: int | None
    start_line: int | None
    category: str
    fingerprint: str | None


def _build_headers(token: str, accept: str) -> dict[str, str]:
    """Construct standard GitHub REST API request headers."""
    headers = {
        "Accept": accept,
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
        "User-Agent": "autonomous-pr-auditor/0.1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@asynccontextmanager
async def _resolve_http_client(
    client: httpx.AsyncClient | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield an injected httpx.AsyncClient or manage a short-lived one."""
    if client is not None:
        yield client
        return

    async with httpx.AsyncClient(
        base_url=GITHUB_API_BASE,
        timeout=httpx.Timeout(30.0),
        follow_redirects=True,
    ) as managed_client:
        yield managed_client


def compute_finding_fingerprint(finding: AuditFinding) -> str:
    """Compute a deterministic short fingerprint for an AuditFinding."""
    normalized_title = " ".join(finding.title.strip().lower().split())
    raw = f"{finding.file_path}|{finding.category.value}|{normalized_title}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def format_inline_comment_body(finding: AuditFinding) -> str:
    """Format an AuditFinding as a GitHub inline PR review comment body with marker."""
    badge = _SEVERITY_BADGES[finding.severity]
    header = (
        f"{badge} `{finding.category.value}` — {finding.title} "
        f"*(confidence: {finding.confidence:.0%})*"
    )
    parts = [header, "", finding.explanation.strip()]
    if finding.suggestion_patch is not None:
        parts.extend(["", f"```suggestion\n{finding.suggestion_patch}\n```"])
    fp = compute_finding_fingerprint(finding)
    parts.extend(["", f"<!-- pr-auditor:category={finding.category.value};fp={fp} -->"])
    return "\n".join(parts)


def _format_off_diff_findings_markdown(findings: list[AuditFinding]) -> str:
    """Format findings whose lines fall outside the PR diff hunk for the review summary body."""
    lines = [f"### Additional Findings Outside Diff Hunks ({len(findings)})", ""]
    for finding in findings:
        loc = (
            f"{finding.file_path}:{finding.line_start}"
            if finding.line_start == finding.line_end
            else f"{finding.file_path}:{finding.line_start}-{finding.line_end}"
        )
        lines.append(f"- `{loc}` — {format_inline_comment_body(finding)}")
        lines.append("")
    return "\n".join(lines).strip()


def _format_suggested_tests_markdown(test_gaps: list[TestGapItem]) -> str:
    """Render generated pytest snippets inside a collapsible markdown section."""
    blocks = [
        "<details>",
        f"<summary>Suggested Tests ({len(test_gaps)})</summary>",
        "",
    ]
    for item in test_gaps:
        blocks.extend(
            [
                f"#### `{item.target_file}` — `{item.target_symbol}`",
                f"**Missing scenario:** {item.missing_scenario}",
                "",
                "```python",
                item.test_code.strip(),
                "```",
                "",
            ]
        )
    blocks.append("</details>")
    return "\n".join(blocks)


def _format_telemetry_markdown(metrics: AuditMetrics) -> str:
    """Render per-agent runtime and token telemetry inside a collapsible markdown footer."""
    summary = (
        f"Audit Telemetry ({metrics.total_duration_seconds:.2f}s · "
        f"{metrics.total_tokens:,} tokens)"
    )
    lines = [
        "<details>",
        f"<summary>{summary}</summary>",
        "",
        "| Stage | Provider / Model | Duration | LLM Calls | Tool Calls | Input | Output | Total |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in metrics.agents:
        model_label = f"{item.provider}/{item.model}" if item.provider else item.model
        lines.append(
            f"| `{item.stage}` | `{model_label}` | {item.duration_seconds:.2f}s | "
            f"{item.llm_calls} | {item.tool_calls} | {item.input_tokens:,} | "
            f"{item.output_tokens:,} | {item.total_tokens:,} |"
        )
    lines.extend(
        [
            "",
            f"**Total:** {metrics.total_duration_seconds:.2f}s wall-clock · "
            f"{metrics.total_input_tokens:,} input + {metrics.total_output_tokens:,} output = "
            f"{metrics.total_tokens:,} tokens",
            "</details>",
        ]
    )
    return "\n".join(lines)


def format_review_body(
    review: SynthesizedReview,
    *,
    off_diff_findings: list[AuditFinding] | None = None,
    skipped_duplicates: int = 0,
) -> str:
    """Format the top-level GitHub PR review body including verdict, tests, and telemetry."""
    verdict = (
        "**Verdict:** APPROVE RECOMMENDED"
        if review.approve_recommended
        else "**Verdict:** CHANGES REQUESTED"
    )
    sections = [verdict, review.summary_markdown.strip()]
    if skipped_duplicates > 0:
        sections.append(
            f"*(Skipped {skipped_duplicates} already-reported inline finding(s) "
            "from an earlier commit on this PR.)*"
        )
    if off_diff_findings:
        sections.append(_format_off_diff_findings_markdown(off_diff_findings))
    if review.suggested_tests:
        sections.append(_format_suggested_tests_markdown(review.suggested_tests))
    if review.metrics and review.metrics.agents:
        sections.append(_format_telemetry_markdown(review.metrics))
    return "\n\n".join(sections)


def parse_existing_audit_comments(
    raw_comments: list[dict[str, Any]],
) -> list[ExistingAuditComment]:
    """Extract existing pr-auditor inline comments from GitHub PR review comments API JSON."""
    parsed: list[ExistingAuditComment] = []
    for comment in raw_comments:
        body = str(comment.get("body") or "")
        path = str(comment.get("path") or "")
        if not path or not body:
            continue

        marker_match = _MARKER_RE.search(body)
        if marker_match:
            category = marker_match.group(1).lower()
            fp: str | None = marker_match.group(2).lower()
        else:
            legacy_match = _LEGACY_HEADER_RE.match(body)
            if not legacy_match:
                continue
            category = legacy_match.group(1).lower()
            fp = None

        raw_line = comment.get("line")
        raw_start = comment.get("start_line")
        line = int(raw_line) if isinstance(raw_line, int) else None
        start_line = int(raw_start) if isinstance(raw_start, int) else None

        parsed.append(
            ExistingAuditComment(
                path=path,
                line=line,
                start_line=start_line,
                category=category,
                fingerprint=fp,
            )
        )
    return parsed


def _matches_existing_comment(
    finding: AuditFinding,
    existing: ExistingAuditComment,
) -> bool:
    """Return True if a finding duplicates an already-posted active PR comment."""
    if existing.path != finding.file_path or existing.category != finding.category.value:
        return False

    finding_fp = compute_finding_fingerprint(finding)
    if existing.fingerprint and existing.fingerprint == finding_fp:
        return True

    if existing.line is None:
        return False

    existing_start = existing.start_line if existing.start_line is not None else existing.line
    existing_end = existing.line
    return (
        finding.line_start <= existing_end + 1
        and existing_start <= finding.line_end + 1
    )


def filter_already_posted_findings(
    findings: list[AuditFinding],
    existing_comments: list[ExistingAuditComment],
) -> tuple[list[AuditFinding], int]:
    """Drop inline findings already reported on an earlier commit of the same PR."""
    if not existing_comments:
        return list(findings), 0

    fresh: list[AuditFinding] = []
    skipped = 0
    for finding in findings:
        if any(_matches_existing_comment(finding, prev) for prev in existing_comments):
            skipped += 1
        else:
            fresh.append(finding)
    return fresh, skipped


def partition_findings_by_diff(
    findings: list[AuditFinding],
    diff_text: str | None,
) -> tuple[list[AuditFinding], list[AuditFinding]]:
    """Split findings into (inlineable_in_diff, outside_diff_hunk) using parsed diff lines."""
    if not diff_text:
        return list(findings), []

    parsed = parse_diff(diff_text)
    valid_lines_by_file: dict[str, set[int]] = {
        df.path: set(df.diff_lines) for df in parsed.files
    }

    inlineable: list[AuditFinding] = []
    off_diff: list[AuditFinding] = []

    for finding in findings:
        file_lines = valid_lines_by_file.get(finding.file_path)
        if not file_lines or finding.line_end not in file_lines:
            off_diff.append(finding)
            continue

        # GitHub multi-line comments require both start_line and line to be inside the diff hunk.
        if finding.line_start < finding.line_end and finding.line_start not in file_lines:
            inlineable.append(finding.model_copy(update={"line_start": finding.line_end}))
        else:
            inlineable.append(finding)

    return inlineable, off_diff


def build_review_comments(findings: list[AuditFinding]) -> list[dict[str, Any]]:
    """Map AuditFinding items to GitHub Pull Request Review comment payloads."""
    comments: list[dict[str, Any]] = []
    for finding in findings:
        comment: dict[str, Any] = {
            "path": finding.file_path,
            "line": finding.line_end,
            "side": "RIGHT",
            "body": format_inline_comment_body(finding),
        }
        if finding.line_start < finding.line_end:
            comment["start_line"] = finding.line_start
            comment["start_side"] = "RIGHT"
        comments.append(comment)
    return comments


async def fetch_existing_pr_comments(
    owner: str,
    repo: str,
    pr_number: int,
    *,
    headers: dict[str, str],
    http_client: httpx.AsyncClient,
) -> list[ExistingAuditComment]:
    """Fetch existing PR inline review comments to prevent duplicate spam on re-pushes."""
    comments_path = f"/repos/{owner}/{repo}/pulls/{pr_number}/comments"
    try:
        resp = await http_client.get(
            comments_path,
            headers=headers,
            params={"per_page": 100},
        )
        if resp.status_code != 200:
            logger.warning(
                "Could not fetch existing PR comments for %s/%s#%d (HTTP %d); "
                "skipping duplicate check.",
                owner,
                repo,
                pr_number,
                resp.status_code,
            )
            return []
        data = resp.json()
        if not isinstance(data, list):
            return []
        return parse_existing_audit_comments(data)
    except Exception as exc:
        logger.warning(
            "Error fetching existing PR comments for %s/%s#%d: %s",
            owner,
            repo,
            pr_number,
            exc,
        )
        return []


async def fetch_pr_diff(
    owner: str,
    repo: str,
    pr_number: int,
    *,
    settings: Settings | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[str, str]:
    """Fetch a PR's unified diff and latest head commit SHA from GitHub REST API.

    Returns:
        A ``(diff_text, head_sha)`` tuple.
    """
    cfg = settings or get_settings()
    pr_path = f"/repos/{owner}/{repo}/pulls/{pr_number}"

    async with _resolve_http_client(client) as http_client:
        meta_resp, diff_resp = await asyncio.gather(
            http_client.get(
                pr_path,
                headers=_build_headers(cfg.GITHUB_TOKEN, "application/vnd.github+json"),
            ),
            http_client.get(
                pr_path,
                headers=_build_headers(cfg.GITHUB_TOKEN, "application/vnd.github.v3.diff"),
            ),
        )
        meta_resp.raise_for_status()
        diff_resp.raise_for_status()

        pr_metadata = meta_resp.json()
        head_sha = str(pr_metadata["head"]["sha"])
        diff_text = diff_resp.text
        return diff_text, head_sha


async def post_pr_review(
    owner: str,
    repo: str,
    pr_number: int,
    commit_sha: str,
    review: SynthesizedReview,
    *,
    diff_text: str | None = None,
    deduplicate_existing: bool = True,
    settings: Settings | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Post a SynthesizedReview with idempotent inline comments to a GitHub Pull Request.

    - Skips reposting inline comments already authored by pr-auditor on earlier commits.
    - Moves findings outside the PR's diff hunks into the review summary body.
    - Automatically falls back to ``event="COMMENT"`` if GitHub rejects ``APPROVE`` /
      ``REQUEST_CHANGES`` with HTTP 422.
    """
    cfg = settings or get_settings()
    if not cfg.GITHUB_TOKEN:
        raise ValueError(
            "GITHUB_TOKEN is required to post a Pull Request review to GitHub."
        )

    review_path = f"/repos/{owner}/{repo}/pulls/{pr_number}/reviews"
    headers = _build_headers(cfg.GITHUB_TOKEN, "application/vnd.github+json")
    preferred_event = "APPROVE" if review.approve_recommended else "REQUEST_CHANGES"

    async with _resolve_http_client(client) as http_client:
        existing_comments: list[ExistingAuditComment] = []
        if deduplicate_existing and review.inline_findings:
            existing_comments = await fetch_existing_pr_comments(
                owner,
                repo,
                pr_number,
                headers=headers,
                http_client=http_client,
            )

        inlineable, off_diff = partition_findings_by_diff(review.inline_findings, diff_text)
        fresh_inlineable, skipped_duplicates = filter_already_posted_findings(
            inlineable,
            existing_comments,
        )

        payload: dict[str, Any] = {
            "commit_id": commit_sha,
            "body": format_review_body(
                review,
                off_diff_findings=off_diff,
                skipped_duplicates=skipped_duplicates,
            ),
            "event": preferred_event,
            "comments": build_review_comments(fresh_inlineable),
        }

        response = await http_client.post(review_path, headers=headers, json=payload)
        if response.status_code == 422:
            logger.warning(
                "GitHub rejected %s review on %s/%s#%d (422: %s); retrying as COMMENT.",
                preferred_event,
                owner,
                repo,
                pr_number,
                response.text[:300],
            )
            comment_payload = {**payload, "event": "COMMENT"}
            response = await http_client.post(review_path, headers=headers, json=comment_payload)

            if response.status_code == 422 and fresh_inlineable:
                logger.warning(
                    "GitHub rejected inline comments on %s/%s#%d (422: %s); "
                    "retrying with findings in review body.",
                    owner,
                    repo,
                    pr_number,
                    response.text[:300],
                )
                body_only_payload = {
                    "commit_id": commit_sha,
                    "body": format_review_body(
                        review,
                        off_diff_findings=fresh_inlineable + off_diff,
                        skipped_duplicates=skipped_duplicates,
                    ),
                    "event": "COMMENT",
                    "comments": [],
                }
                response = await http_client.post(
                    review_path,
                    headers=headers,
                    json=body_only_payload,
                )

        response.raise_for_status()
        return response.json()
