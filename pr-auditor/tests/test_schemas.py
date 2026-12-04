"""Unit tests for Pydantic v2 audit schemas and GitHub review formatting."""

import pytest
from pydantic import ValidationError

from app.github_client import build_review_comments, format_inline_comment_body
from app.schemas import (
    AgentCategory,
    AgentReport,
    AuditFinding,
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
