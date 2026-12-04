"""Async GitHub REST API client for fetching PR diffs and posting inline reviews."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.orchestrator import parse_diff
from app.schemas import AuditFinding, Severity, SynthesizedReview, TestGapItem

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"

_SEVERITY_BADGES: dict[Severity, str] = {
    Severity.CRITICAL: "**[CRITICAL]**",
    Severity.HIGH: "**[HIGH]**",
    Severity.MEDIUM: "**[MEDIUM]**",
    Severity.LOW: "**[LOW]**",
}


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


def format_inline_comment_body(finding: AuditFinding) -> str:
    """Format an AuditFinding as a GitHub inline PR review comment body."""
    badge = _SEVERITY_BADGES[finding.severity]
    header = (
        f"{badge} `{finding.category.value}` — {finding.title} "
        f"*(confidence: {finding.confidence:.0%})*"
    )
    parts = [header, "", finding.explanation.strip()]
    if finding.suggestion_patch is not None:
        parts.extend(["", f"```suggestion\n{finding.suggestion_patch}\n```"])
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


def format_review_body(
    review: SynthesizedReview,
    *,
    off_diff_findings: list[AuditFinding] | None = None,
) -> str:
    """Format the top-level GitHub PR review body including verdict and suggested tests."""
    verdict = (
        "**Verdict:** APPROVE RECOMMENDED"
        if review.approve_recommended
        else "**Verdict:** CHANGES REQUESTED"
    )
    sections = [verdict, review.summary_markdown.strip()]
    if off_diff_findings:
        sections.append(_format_off_diff_findings_markdown(off_diff_findings))
    if review.suggested_tests:
        sections.append(_format_suggested_tests_markdown(review.suggested_tests))
    return "\n\n".join(sections)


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
    settings: Settings | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Post a SynthesizedReview with inline comments to a GitHub Pull Request.

    When ``diff_text`` is provided, findings whose line numbers fall outside the PR's
    diff hunks are placed in the review body instead of causing a GitHub 422 error.
    If GitHub rejects ``APPROVE``/``REQUEST_CHANGES`` (e.g. self-review or Actions
    permission restrictions), automatically retries with ``event="COMMENT"``.
    """
    cfg = settings or get_settings()
    if not cfg.GITHUB_TOKEN:
        raise ValueError(
            "GITHUB_TOKEN is required to post a Pull Request review to GitHub."
        )

    inlineable, off_diff = partition_findings_by_diff(review.inline_findings, diff_text)
    review_path = f"/repos/{owner}/{repo}/pulls/{pr_number}/reviews"
    headers = _build_headers(cfg.GITHUB_TOKEN, "application/vnd.github+json")
    preferred_event = "APPROVE" if review.approve_recommended else "REQUEST_CHANGES"

    payload: dict[str, Any] = {
        "commit_id": commit_sha,
        "body": format_review_body(review, off_diff_findings=off_diff),
        "event": preferred_event,
        "comments": build_review_comments(inlineable),
    }

    async with _resolve_http_client(client) as http_client:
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

            if response.status_code == 422 and inlineable:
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
                    "body": format_review_body(review, off_diff_findings=review.inline_findings),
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
