"""Unit tests for Pydantic v2 audit schemas and GitHub review formatting."""

import json

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.github_client import (
    build_review_comments,
    filter_already_posted_findings,
    format_inline_comment_body,
    format_review_body,
    parse_existing_audit_comments,
    partition_findings_by_diff,
    post_pr_review,
)
from app.schemas import (
    AgentCategory,
    AgentReport,
    AgentTelemetry,
    AuditFinding,
    AuditMetrics,
    Severity,
    SynthesizedReview,
    TestGapItem,
)


def test_audit_finding_valid_and_json_roundtrip() -> None:
    finding = AuditFinding(
        file_path="app/auth.py",
        line_start=12,
        line_end=15,
        severity=Severity.HIGH,
        category=AgentCategory.SECURITY,
        confidence=0.92,
        title="Non-constant-time signature comparison",
        explanation="Using == leaks timing information; use hmac.compare_digest instead.",
        suggestion_patch="return hmac.compare_digest(expected, actual)",
    )
    restored = AuditFinding.model_validate_json(finding.model_dump_json())
    assert restored == finding


def test_audit_finding_rejects_invalid_line_range() -> None:
    with pytest.raises(ValidationError, match="line_end"):
        AuditFinding(
            file_path="app/logic.py",
            line_start=20,
            line_end=10,
            severity=Severity.MEDIUM,
            category=AgentCategory.LOGIC,
            confidence=0.85,
            title="Inverted line range",
            explanation="line_end must not precede line_start.",
        )


@pytest.mark.parametrize("bad_confidence", [-0.01, 1.01, 2.5])
def test_audit_finding_rejects_out_of_bounds_confidence(bad_confidence: float) -> None:
    with pytest.raises(ValidationError):
        AuditFinding(
            file_path="app/logic.py",
            line_start=1,
            line_end=1,
            severity=Severity.LOW,
            category=AgentCategory.LOGIC,
            confidence=bad_confidence,
            title="Bad confidence",
            explanation="Confidence must stay between 0.0 and 1.0.",
        )


def test_agent_report_and_synthesized_review_defaults() -> None:
    test_gap = TestGapItem(
        target_file="app/tools.py",
        target_symbol="read_file_lines",
        missing_scenario="Path escapes repository root via symlink",
        test_code="def test_symlink_blocked():\n    assert True\n",
    )
    report = AgentReport(agent_name="tests_agent", findings=[], test_gaps=[test_gap])
    assert report.findings == []
    assert len(report.test_gaps) == 1

    review = SynthesizedReview(
        summary_markdown="Looks clean.",
        inline_findings=[],
        suggested_tests=[test_gap],
        approve_recommended=True,
    )
    assert review.approve_recommended is True


def test_github_inline_comment_formatting_with_suggestion() -> None:
    finding = AuditFinding(
        file_path="app/db.py",
        line_start=40,
        line_end=42,
        severity=Severity.CRITICAL,
        category=AgentCategory.SECURITY,
        confidence=0.98,
        title="SQL injection via f-string",
        explanation="User input is interpolated directly into SQL text.",
        suggestion_patch='cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))',
    )
    body = format_inline_comment_body(finding)
    assert "**[CRITICAL]**" in body
    assert "```suggestion" in body
    assert 'cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))' in body

    comments = build_review_comments([finding])
    assert len(comments) == 1
    assert comments[0]["path"] == "app/db.py"
    assert comments[0]["start_line"] == 40
    assert comments[0]["line"] == 42
    assert comments[0]["side"] == "RIGHT"
    assert comments[0]["start_side"] == "RIGHT"


def test_partition_findings_by_diff_splits_off_hunk_lines() -> None:
    diff_text = (
        "diff --git a/app/db.py b/app/db.py\n"
        "--- a/app/db.py\n"
        "+++ b/app/db.py\n"
        "@@ -10,2 +10,3 @@\n"
        " def query(uid):\n"
        "+    return f'SELECT {uid}'\n"
        "     pass\n"
    )
    in_diff = AuditFinding(
        file_path="app/db.py",
        line_start=11,
        line_end=11,
        severity=Severity.CRITICAL,
        category=AgentCategory.SECURITY,
        confidence=0.95,
        title="SQLi in hunk",
        explanation="Inside changed hunk.",
    )
    outside_diff = AuditFinding(
        file_path="app/db.py",
        line_start=99,
        line_end=99,
        severity=Severity.HIGH,
        category=AgentCategory.LOGIC,
        confidence=0.90,
        title="Out of hunk line",
        explanation="Line 99 is not in diff hunk.",
    )

    inlineable, off_diff = partition_findings_by_diff([in_diff, outside_diff], diff_text)
    assert [f.title for f in inlineable] == ["SQLi in hunk"]
    assert [f.title for f in off_diff] == ["Out of hunk line"]


async def test_post_pr_review_falls_back_to_comment_on_github_422() -> None:
    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
        if body["event"] == "APPROVE":
            return httpx.Response(
                422,
                json={"message": "GitHub Actions is not permitted to approve pull requests"},
            )
        return httpx.Response(200, json={"id": 123, "state": "COMMENTED"})

    review = SynthesizedReview(
        summary_markdown="Looks good overall.",
        inline_findings=[],
        suggested_tests=[],
        approve_recommended=True,
    )
    cfg = Settings(_env_file=None, GITHUB_TOKEN="ghs_test_token")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.github.com",
    ) as mock_client:
        result = await post_pr_review(
            "UziB26",
            "Autonomous_PR_Auditor",
            1,
            "abc1234",
            review,
            settings=cfg,
            client=mock_client,
        )

    assert result["id"] == 123
    assert [p["event"] for p in sent_payloads] == ["APPROVE", "COMMENT"]


async def test_post_pr_review_skips_already_posted_inline_comments() -> None:
    sqli = AuditFinding(
        file_path="app/db.py",
        line_start=14,
        line_end=15,
        severity=Severity.CRITICAL,
        category=AgentCategory.SECURITY,
        confidence=0.99,
        title="SQL Injection in lookup_user",
        explanation="Interpolates username directly into SQL.",
    )
    unclosed_conn = AuditFinding(
        file_path="app/db.py",
        line_start=12,
        line_end=15,
        severity=Severity.HIGH,
        category=AgentCategory.LOGIC,
        confidence=0.92,
        title="Unclosed SQLite connection",
        explanation="Connection is never closed.",
    )

    # Simulate an earlier PR comment from pr-auditor (both marker and legacy formats) plus a human.
    existing_api_comments = [
        {
            "path": "app/db.py",
            "line": 15,
            "start_line": 14,
            "body": format_inline_comment_body(sqli),
        },
        {
            "path": "app/db.py",
            "line": 12,
            "start_line": None,
            "body": "Hey, looks nice to me!",
        },
    ]
    parsed = parse_existing_audit_comments(existing_api_comments)
    assert len(parsed) == 1
    assert parsed[0].category == "security"

    fresh, skipped = filter_already_posted_findings([sqli, unclosed_conn], parsed)
    assert skipped == 1
    assert [f.title for f in fresh] == ["Unclosed SQLite connection"]

    posted_reviews: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/comments"):
            return httpx.Response(200, json=existing_api_comments)
        if request.method == "POST" and request.url.path.endswith("/reviews"):
            payload = json.loads(request.content.decode("utf-8"))
            posted_reviews.append(payload)
            return httpx.Response(200, json={"id": 456})
        return httpx.Response(404)

    review = SynthesizedReview(
        summary_markdown="Found SQLi and unclosed connection.",
        inline_findings=[sqli, unclosed_conn],
        suggested_tests=[],
        approve_recommended=False,
    )
    cfg = Settings(_env_file=None, GITHUB_TOKEN="ghs_test_token")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.github.com",
    ) as mock_client:
        await post_pr_review(
            "UziB26",
            "Autonomous_PR_Auditor",
            1,
            "def5678",
            review,
            settings=cfg,
            client=mock_client,
        )

    assert len(posted_reviews) == 1
    # Only the brand-new logic finding is posted inline; the prior SQLi comment is skipped!
    assert len(posted_reviews[0]["comments"]) == 1
    assert "Unclosed SQLite connection" in posted_reviews[0]["comments"][0]["body"]
    assert "<!-- pr-auditor:category=logic;fp=" in posted_reviews[0]["comments"][0]["body"]
    assert "Skipped 1 already-reported inline finding(s)" in posted_reviews[0]["body"]


def test_format_review_body_includes_telemetry_table() -> None:
    review = SynthesizedReview(
        summary_markdown="Clean PR.",
        inline_findings=[],
        suggested_tests=[],
        approve_recommended=True,
        metrics=AuditMetrics(
            total_duration_seconds=4.25,
            agents=[
                AgentTelemetry(
                    stage="security_agent",
                    provider="gemini",
                    model="gemini-2.5-flash",
                    duration_seconds=2.10,
                    llm_calls=2,
                    tool_calls=1,
                    input_tokens=1200,
                    output_tokens=250,
                )
            ],
        ),
    )
    body = format_review_body(review)
    assert "Audit Telemetry (4.25s · 1,450 tokens)" in body
    assert "`security_agent`" in body
    assert "`gemini/gemini-2.5-flash`" in body
