"""Offline unit tests for the seeded PR evaluation harness and scorer."""

from unittest.mock import AsyncMock, patch

from app.config import Settings
from app.orchestrator import parse_diff
from app.schemas import (
    AgentCategory,
    AuditFinding,
    AuditMetrics,
    Severity,
    SynthesizedReview,
    TestGapItem,
)
from evals.cases import EVAL_CASES
from evals.runner import run_eval_suite, score_case


def test_all_eval_cases_have_valid_diffs_and_unique_ids() -> None:
    ids = [c.case_id for c in EVAL_CASES]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 6

    for case in EVAL_CASES:
        parsed = parse_diff(case.diff_text)
        assert parsed.changed_files, f"Case {case.case_id} has empty parsed diff"
        for expected in case.expected_findings:
            assert expected.file_path in parsed.changed_files, (
                f"Expected defect file {expected.file_path} missing from diff in {case.case_id}"
            )


def test_score_case_detects_hit_miss_false_positive_and_syntax_error() -> None:
    sqli_case = next(c for c in EVAL_CASES if c.case_id == "sqli_cross_file")

    # Perfect hit with valid pytest snippet.
    good_review = SynthesizedReview(
        summary_markdown="Found SQL injection.",
        inline_findings=[
            AuditFinding(
                file_path="app/repo.py",
                line_start=5,
                line_end=6,
                severity=Severity.CRITICAL,
                category=AgentCategory.SECURITY,
                confidence=0.98,
                title="SQL Injection in search_orders",
                explanation="Untrusted search_term is interpolated directly into SQL.",
            )
        ],
        suggested_tests=[
            TestGapItem(
                target_file="app/repo.py",
                target_symbol="search_orders",
                missing_scenario="SQL injection payload is safely parameterized",
                test_code="def test_sqli_safe():\n    assert True\n",
            )
        ],
        approve_recommended=False,
    )
    good_res = score_case(sqli_case, good_review)
    assert good_res.passed is True
    assert good_res.matched_defects == ["SQL Injection in search_orders"]
    assert good_res.test_syntax_valid is True

    # Invalid Python syntax in generated test must fail the case.
    bad_syntax_review = good_review.model_copy(
        update={
            "suggested_tests": [
                TestGapItem(
                    target_file="app/repo.py",
                    target_symbol="search_orders",
                    missing_scenario="Broken syntax test",
                    test_code="def test_broken(:\n    pass\n",
                )
            ]
        }
    )
    bad_syntax_res = score_case(sqli_case, bad_syntax_review)
    assert bad_syntax_res.passed is False
    assert bad_syntax_res.test_syntax_valid is False

    # False positive on clean PR must fail.
    clean_case = next(c for c in EVAL_CASES if c.case_id == "clean_refactor_pr")
    fp_review = SynthesizedReview(
        summary_markdown="False alarm.",
        inline_findings=[
            AuditFinding(
                file_path="app/utils.py",
                line_start=2,
                line_end=2,
                severity=Severity.MEDIUM,
                category=AgentCategory.LOGIC,
                confidence=0.80,
                title="Spurious nitpick",
                explanation="Unnecessary warning on clean code.",
            )
        ],
        suggested_tests=[],
        approve_recommended=True,
    )
    fp_res = score_case(clean_case, fp_review)
    assert fp_res.passed is False
    assert fp_res.unmatched_findings_count == 1


async def test_run_eval_suite_aggregates_mocked_results() -> None:
    lock_case = next(c for c in EVAL_CASES if c.case_id == "clean_lockfile_only_pr")
    cfg = Settings(_env_file=None, LLM_API_KEY="sk-proj-test", LLM_MODEL="gpt-4.1")

    # Lockfile-only case genuinely runs with 0 LLM calls without any mocking needed!
    summary = await run_eval_suite([lock_case], settings=cfg)
    assert summary.total_cases == 1
    assert summary.passed_cases == 1
    assert summary.clean_pr_false_positives == 0
    assert summary.total_tokens == 0

    # Verify runner dispatches audit_diff cleanly for non-skipped cases.
    clean_case = next(c for c in EVAL_CASES if c.case_id == "clean_refactor_pr")
    mock_review = SynthesizedReview(
        summary_markdown="Clean.",
        inline_findings=[],
        suggested_tests=[],
        approve_recommended=True,
        metrics=AuditMetrics(total_duration_seconds=1.2),
    )
    with patch("evals.runner.audit_diff", new=AsyncMock(return_value=mock_review)):
        summary2 = await run_eval_suite([clean_case], settings=cfg)
    assert summary2.passed_cases == 1
    assert summary2.pass_rate == 1.0

    # Verify runner captures per-case errors gracefully without aborting the suite.
    with patch("evals.runner.audit_diff", new=AsyncMock(side_effect=RuntimeError("429 quota"))):
        summary3 = await run_eval_suite([clean_case], settings=cfg)
    assert summary3.passed_cases == 0
    assert "execution error (RuntimeError)" in summary3.results[0].notes[0]
