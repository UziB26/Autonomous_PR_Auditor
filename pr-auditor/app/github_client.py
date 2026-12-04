"""Async GitHub REST API client for fetching PR diffs and posting inline reviews."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.schemas import AuditFinding, Severity, SynthesizedReview, TestGapItem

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


def format_review_body(review: SynthesizedReview) -> str:
    """Format the top-level GitHub PR review body including optional suggested tests."""
    sections = [review.summary_markdown.strip()]
    if review.suggested_tests:
        sections.append(_format_suggested_tests_markdown(review.suggested_tests))
    return "\n\n".join(sections)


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
    settings: Settings | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Post a SynthesizedReview with inline comments to a GitHub Pull Request."""
    cfg = settings or get_settings()
    if not cfg.GITHUB_TOKEN:
        raise ValueError(
            "GITHUB_TOKEN is required to post a Pull Request review to GitHub."
        )

    review_path = f"/repos/{owner}/{repo}/pulls/{pr_number}/reviews"
    payload: dict[str, Any] = {
        "commit_id": commit_sha,
        "body": format_review_body(review),
        "event": "APPROVE" if review.approve_recommended else "REQUEST_CHANGES",
        "comments": build_review_comments(review.inline_findings),
    }

    async with _resolve_http_client(client) as http_client:
        response = await http_client.post(
            review_path,
            headers=_build_headers(cfg.GITHUB_TOKEN, "application/vnd.github+json"),
            json=payload,
        )
        response.raise_for_status()
        return response.json()
