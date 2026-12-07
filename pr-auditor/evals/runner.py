"""Evaluation runner and scorer for benchmarking the Autonomous PR Auditor across LLMs."""

import ast
import asyncio
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.table import Table

from app.config import Settings, get_settings
from app.orchestrator import audit_diff
from app.schemas import AuditFinding, Severity, SynthesizedReview
from evals.cases import EVAL_CASES, EvalCase, ExpectedDefect

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
}

eval_cli = typer.Typer(help="Run seeded PR evaluation benchmarks against the configured LLM.")
console = Console()


class CaseEvalResult(BaseModel):
    """Scoring result for a single seeded evaluation case."""

    case_id: str
    passed: bool
    approval_correct: bool
    expected_approve: bool
    actual_approve: bool
    matched_defects: list[str] = Field(default_factory=list)
    missed_defects: list[str] = Field(default_factory=list)
    unmatched_findings_count: int = 0
    total_findings_count: int = 0
    generated_tests_count: int = 0
    test_syntax_valid: bool = True
    zero_llm_calls_ok: bool = True
    duration_seconds: float = 0.0
    total_tokens: int = 0
    notes: list[str] = Field(default_factory=list)


class EvalSuiteSummary(BaseModel):
    """Aggregate benchmark results across all executed evaluation cases."""

    provider: str
    model: str
    total_cases: int
    passed_cases: int
    total_expected_defects: int
    matched_defects: int
    clean_pr_false_positives: int
    total_duration_seconds: float
    total_tokens: int
    results: list[CaseEvalResult] = Field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passed_cases / self.total_cases if self.total_cases else 1.0

    @property
    def defect_recall(self) -> float:
        return (
            self.matched_defects / self.total_expected_defects
            if self.total_expected_defects
            else 1.0
        )


def _finding_matches_expected(finding: AuditFinding, expected: ExpectedDefect) -> bool:
    """Check whether an AuditFinding matches a ground-truth ExpectedDefect."""
    if finding.file_path != expected.file_path:
        return False
    if finding.category != expected.category:
        return False
    if _SEVERITY_RANK[finding.severity] < _SEVERITY_RANK[expected.min_severity]:
        return False
    # Allow +/- 2 lines tolerance around expected hunk bounds.
    if not (
        finding.line_start <= expected.line_end + 2
        and expected.line_start <= finding.line_end + 2
    ):
        return False
    if not expected.keywords:
        return True
    haystack = f"{finding.title} {finding.explanation}".lower()
    return any(kw.lower() in haystack for kw in expected.keywords)


def _validate_generated_test_syntax(review: SynthesizedReview) -> tuple[bool, list[str]]:
    """Verify every suggested pytest snippet parses cleanly as valid Python syntax."""
    errors: list[str] = []
    for item in review.suggested_tests:
        try:
            ast.parse(item.test_code)
        except SyntaxError as exc:
            errors.append(f"{item.target_symbol}: SyntaxError ({exc.msg})")
    return len(errors) == 0, errors


def score_case(case: EvalCase, review: SynthesizedReview) -> CaseEvalResult:
    """Score a SynthesizedReview against ground-truth expectations for an EvalCase."""
    matched_defects: list[str] = []
    missed_defects: list[str] = []
    matched_finding_indices: set[int] = set()

    for expected in case.expected_findings:
        found_idx: int | None = None
        for idx, finding in enumerate(review.inline_findings):
            if _finding_matches_expected(finding, expected):
                found_idx = idx
                break
        if found_idx is not None:
            matched_defects.append(expected.name)
            matched_finding_indices.add(found_idx)
        else:
            missed_defects.append(expected.name)

    unmatched_count = len(review.inline_findings) - len(matched_finding_indices)
    approval_correct = review.approve_recommended == case.expected_approve
    syntax_ok, syntax_errors = _validate_generated_test_syntax(review)

    notes: list[str] = []
    if not approval_correct:
        notes.append(
            f"approval mismatch: expected {case.expected_approve}, got {review.approve_recommended}"
        )
    if missed_defects:
        notes.append(f"missed: {', '.join(missed_defects)}")
    if unmatched_count > case.max_false_positives:
        notes.append(
            f"false positives: {unmatched_count} > max {case.max_false_positives}"
        )
    if case.expect_suggested_tests and not review.suggested_tests:
        notes.append("expected at least 1 generated test suggestion")
    if syntax_errors:
        notes.append(f"invalid test syntax: {'; '.join(syntax_errors)}")

    llm_calls = sum(a.llm_calls for a in review.metrics.agents) if review.metrics else 0
    zero_llm_ok = (llm_calls == 0) if case.expect_zero_llm_calls else True
    if not zero_llm_ok:
        notes.append(f"expected 0 LLM calls, got {llm_calls}")

    tests_requirement_ok = (not case.expect_suggested_tests) or bool(review.suggested_tests)
    passed = (
        approval_correct
        and not missed_defects
        and unmatched_count <= case.max_false_positives
        and syntax_ok
        and tests_requirement_ok
        and zero_llm_ok
    )

    return CaseEvalResult(
        case_id=case.case_id,
        passed=passed,
        approval_correct=approval_correct,
        expected_approve=case.expected_approve,
        actual_approve=review.approve_recommended,
        matched_defects=matched_defects,
        missed_defects=missed_defects,
        unmatched_findings_count=unmatched_count,
        total_findings_count=len(review.inline_findings),
        generated_tests_count=len(review.suggested_tests),
        test_syntax_valid=syntax_ok,
        zero_llm_calls_ok=zero_llm_ok,
        duration_seconds=review.metrics.total_duration_seconds if review.metrics else 0.0,
        total_tokens=review.metrics.total_tokens if review.metrics else 0,
        notes=notes,
    )


def _materialize_case_repo(case: EvalCase, root: Path) -> None:
    """Write all fixture files for an EvalCase into a temporary repository directory."""
    for rel_path, content in case.files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


async def run_eval_case(case: EvalCase, *, settings: Settings | None = None) -> CaseEvalResult:
    """Materialize a case repo, execute audit_diff(), and score the resulting review."""
    cfg = settings or get_settings()
    try:
        with tempfile.TemporaryDirectory(prefix=f"pr-eval-{case.case_id}-") as tmp_dir:
            repo_path = Path(tmp_dir)
            _materialize_case_repo(case, repo_path)
            review = await audit_diff(case.diff_text, repo_root=repo_path, settings=cfg)
        return score_case(case, review)
    except Exception as exc:
        return CaseEvalResult(
            case_id=case.case_id,
            passed=False,
            approval_correct=False,
            expected_approve=case.expected_approve,
            actual_approve=not case.expected_approve,
            missed_defects=[d.name for d in case.expected_findings],
            notes=[f"execution error ({type(exc).__name__}): {exc}"],
        )


async def run_eval_suite(
    cases: list[EvalCase] | None = None,
    *,
    settings: Settings | None = None,
    delay_seconds: float = 0.0,
) -> EvalSuiteSummary:
    """Run all selected eval cases sequentially and aggregate recall, precision, and cost."""
    cfg = settings or get_settings()
    resolved = cfg.resolve_llm_config()
    selected = cases if cases is not None else EVAL_CASES

    results: list[CaseEvalResult] = []
    for idx, case in enumerate(selected):
        result = await run_eval_case(case, settings=cfg)
        results.append(result)
        if delay_seconds > 0 and idx < len(selected) - 1 and not case.expect_zero_llm_calls:
            await asyncio.sleep(delay_seconds)

    total_expected = sum(len(c.expected_findings) for c in selected)
    total_matched = sum(len(r.matched_defects) for r in results)
    clean_fps = sum(
        r.unmatched_findings_count
        for c, r in zip(selected, results, strict=True)
        if c.expected_approve
    )

    return EvalSuiteSummary(
        provider=resolved.provider,
        model=resolved.model,
        total_cases=len(results),
        passed_cases=sum(1 for r in results if r.passed),
        total_expected_defects=total_expected,
        matched_defects=total_matched,
        clean_pr_false_positives=clean_fps,
        total_duration_seconds=round(sum(r.duration_seconds for r in results), 2),
        total_tokens=sum(r.total_tokens for r in results),
        results=results,
    )


def render_eval_summary(summary: EvalSuiteSummary) -> None:
    """Print a Rich evaluation scorecard table to the terminal."""
    table = Table(
        title=(
            f"PR Auditor Eval Suite — {summary.provider}/{summary.model} "
            f"({summary.passed_cases}/{summary.total_cases} passed · "
            f"recall {summary.defect_recall:.0%} · "
            f"clean-PR FPs: {summary.clean_pr_false_positives})"
        ),
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("Case", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Approve", no_wrap=True)
    table.add_column("Recall", justify="right", no_wrap=True)
    table.add_column("Extra", justify="right", no_wrap=True)
    table.add_column("Tests", justify="right", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)
    table.add_column("Tokens", justify="right", no_wrap=True)

    for res in summary.results:
        status = "[bold green]PASS[/bold green]" if res.passed else "[bold red]FAIL[/bold red]"
        expected_total = len(res.matched_defects) + len(res.missed_defects)
        recall_str = f"{len(res.matched_defects)}/{expected_total}" if expected_total else "N/A"
        approve_str = f"{res.actual_approve} ({'ok' if res.approval_correct else 'bad'})"
        tests_str = (
            f"{res.generated_tests_count}"
            if res.test_syntax_valid
            else f"{res.generated_tests_count}!"
        )
        table.add_row(
            res.case_id,
            status,
            approve_str,
            recall_str,
            str(res.unmatched_findings_count),
            tests_str,
            f"{res.duration_seconds:.1f}s",
            f"{res.total_tokens:,}",
        )

    console.print(table)
    for res in summary.results:
        if res.notes:
            console.print(f"[yellow]• {res.case_id}:[/yellow] {'; '.join(res.notes)}")
    console.print(
        f"[bold]Totals:[/bold] {summary.total_duration_seconds:.1f}s · "
        f"{summary.total_tokens:,} tokens · "
        f"Pass rate {summary.pass_rate:.0%} · Defect recall {summary.defect_recall:.0%}"
    )


@eval_cli.command()
def run(
    case: Annotated[
        list[str] | None,
        typer.Option("--case", "-c", help="Run only specific case_id(s). Repeatable."),
    ] = None,
    delay: Annotated[
        float,
        typer.Option(
            "--delay",
            "-d",
            min=0.0,
            help="Seconds to pause between LLM eval cases (helpful for low-RPM API keys).",
        ),
    ] = 0.0,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write JSON evaluation report."),
    ] = None,
) -> None:
    """Run the seeded PR evaluation benchmark suite against the configured LLM."""
    selected = EVAL_CASES
    if case:
        wanted = set(case)
        selected = [c for c in EVAL_CASES if c.case_id in wanted]
        if not selected:
            known = ", ".join(c.case_id for c in EVAL_CASES)
            console.print(f"[red]No matching cases found. Available: {known}[/red]")
            raise typer.Exit(code=2)

    summary = asyncio.run(run_eval_suite(selected, delay_seconds=delay))
    render_eval_summary(summary)

    if output is not None:
        output.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"\n[green]Saved JSON report to {output}[/green]")

    if summary.passed_cases < summary.total_cases:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    eval_cli()
