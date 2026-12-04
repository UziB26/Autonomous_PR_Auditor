"""Local-first Typer CLI for auditing git diffs and GitHub PRs with Rich output."""

import asyncio
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from app.config import get_settings
from app.github_client import fetch_pr_diff, post_pr_review
from app.orchestrator import audit_diff
from app.schemas import Severity, SynthesizedReview

cli = typer.Typer(
    name="pr-auditor",
    help="Autonomous PR & Codebase Auditor — local diff and GitHub PR auditing CLI.",
    no_args_is_help=True,
)
console = Console()

_SEVERITY_STYLES: dict[Severity, str] = {
    Severity.CRITICAL: "bold white on red",
    Severity.HIGH: "bold red",
    Severity.MEDIUM: "bold yellow",
    Severity.LOW: "cyan",
}

_EXT_TO_LEXER: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".sh": "bash",
    ".sql": "sql",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
}


def _guess_lexer(file_path: str) -> str:
    """Infer a Pygments lexer name from a file extension."""
    return _EXT_TO_LEXER.get(Path(file_path).suffix.lower(), "text")


def render_review(review: SynthesizedReview) -> None:
    """Render a SynthesizedReview to the terminal using Rich tables and syntax blocks."""
    verdict_text = (
        "[bold green]APPROVE RECOMMENDED[/bold green]"
        if review.approve_recommended
        else "[bold red]CHANGES REQUESTED[/bold red]"
    )
    console.print(
        Panel(
            Markdown(review.summary_markdown),
            title=f"PR Audit Summary — {verdict_text}",
            border_style="green" if review.approve_recommended else "red",
            padding=(1, 2),
        )
    )

    if review.inline_findings:
        table = Table(
            title=f"Audit Findings ({len(review.inline_findings)})",
            box=box.ROUNDED,
            show_lines=True,
            expand=True,
        )
        table.add_column("Severity", style="bold", width=10)
        table.add_column("Category", width=10)
        table.add_column("Location", style="magenta", width=28)
        table.add_column("Conf.", justify="right", width=7)
        table.add_column("Finding")

        for finding in review.inline_findings:
            loc = (
                f"{finding.file_path}:{finding.line_start}"
                if finding.line_start == finding.line_end
                else f"{finding.file_path}:{finding.line_start}-{finding.line_end}"
            )
            sev_style = _SEVERITY_STYLES[finding.severity]
            table.add_row(
                f"[{sev_style}] {finding.severity.value.upper()} [/{sev_style}]",
                finding.category.value,
                loc,
                f"{finding.confidence:.0%}",
                f"[bold]{finding.title}[/bold]\n{finding.explanation}",
            )

        console.print(table)

        patches = [f for f in review.inline_findings if f.suggestion_patch]
        if patches:
            console.print("\n[bold underline]Suggested Patches[/bold underline]")
            for idx, finding in enumerate(patches, start=1):
                syntax = Syntax(
                    finding.suggestion_patch or "",
                    _guess_lexer(finding.file_path),
                    theme="monokai",
                    line_numbers=True,
                    start_line=finding.line_start,
                )
                console.print(
                    Panel(
                        syntax,
                        title=(
                            f"Patch #{idx} — {finding.file_path}:"
                            f"{finding.line_start}-{finding.line_end} ({finding.title})"
                        ),
                        border_style="yellow",
                    )
                )
    else:
        console.print("[green]No blocking or high-confidence defects detected.[/green]")

    if review.suggested_tests:
        console.print(
            f"\n[bold underline]Generated Test Suggestions ({len(review.suggested_tests)})"
            "[/bold underline]"
        )
        for idx, item in enumerate(review.suggested_tests, start=1):
            syntax = Syntax(
                item.test_code.strip(),
                "python",
                theme="monokai",
                line_numbers=True,
            )
            console.print(
                Panel(
                    syntax,
                    title=(
                        f"Test #{idx} — {item.target_file} :: {item.target_symbol} "
                        f"({item.missing_scenario})"
                    ),
                    border_style="blue",
                )
            )

    if review.metrics and review.metrics.agents:
        metrics = review.metrics
        telemetry_table = Table(
            title=(
                f"Audit Telemetry — {metrics.total_duration_seconds:.2f}s wall-clock · "
                f"{metrics.total_tokens:,} tokens"
            ),
            box=box.SIMPLE_HEAVY,
        )
        telemetry_table.add_column("Stage", style="cyan")
        telemetry_table.add_column("Model", style="dim")
        telemetry_table.add_column("Duration", justify="right")
        telemetry_table.add_column("LLM", justify="right")
        telemetry_table.add_column("Tools", justify="right")
        telemetry_table.add_column("Tokens (In/Out)", justify="right")

        for item in metrics.agents:
            model_label = f"{item.provider}/{item.model}" if item.provider else item.model
            telemetry_table.add_row(
                item.stage,
                model_label,
                f"{item.duration_seconds:.2f}s",
                str(item.llm_calls),
                str(item.tool_calls),
                f"{item.input_tokens:,} / {item.output_tokens:,}",
            )
        console.print()
        console.print(telemetry_table)


def _run_git_diff(repo_root: Path, base: str) -> str:
    """Run `git diff <base>` safely inside repo_root."""
    if not base or base.startswith("-"):
        raise typer.BadParameter(f"Invalid git base ref: {base!r}")

    result = subprocess.run(
        ["git", "diff", base],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        err = result.stderr.strip() or f"git diff exited with code {result.returncode}"
        console.print(f"[bold red]git diff failed:[/bold red] {err}")
        raise typer.Exit(code=1)
    return result.stdout


@cli.command()
def local(
    base: Annotated[
        str,
        typer.Option("--base", "-b", help="Git ref/branch to diff against (default: main)."),
    ] = "main",
    repo_root: Annotated[
        Path | None,
        typer.Option("--repo-root", help="Override REPO_ROOT for local diff & context tools."),
    ] = None,
) -> None:
    """Audit the local `git diff <base>` in REPO_ROOT without webhooks."""
    settings = get_settings()
    effective_root = (
        repo_root.expanduser().resolve() if repo_root is not None else settings.resolved_repo_root
    )

    with console.status(f"[bold cyan]Computing git diff against {base!r}...[/bold cyan]"):
        diff_text = _run_git_diff(effective_root, base)

    if not diff_text.strip():
        console.print(
            f"[yellow]No differences found against {base!r} in {effective_root}.[/yellow]"
        )
        raise typer.Exit(code=0)

    with console.status("[bold cyan]Running multi-agent PR audit...[/bold cyan]"):
        review = asyncio.run(audit_diff(diff_text, repo_root=effective_root, settings=settings))

    render_review(review)


@cli.command()
def pr(
    owner: Annotated[str, typer.Option("--owner", help="GitHub repository owner/org.")],
    repo: Annotated[str, typer.Option("--repo", help="GitHub repository name.")],
    number: Annotated[int, typer.Option("--number", help="Pull Request number.")],
    post: Annotated[
        bool,
        typer.Option("--post", help="Post the synthesized inline review back to GitHub."),
    ] = False,
    repo_root: Annotated[
        Path | None,
        typer.Option("--repo-root", help="Override REPO_ROOT for local context tools."),
    ] = None,
) -> None:
    """Fetch a GitHub PR diff, audit it locally, and optionally post the review to GitHub."""
    settings = get_settings()
    effective_root = (
        repo_root.expanduser().resolve() if repo_root is not None else settings.resolved_repo_root
    )

    async def _run() -> tuple[SynthesizedReview, str]:
        diff_text, commit_sha = await fetch_pr_diff(owner, repo, number, settings=settings)
        review = await audit_diff(diff_text, repo_root=effective_root, settings=settings)
        if post:
            await post_pr_review(
                owner,
                repo,
                number,
                commit_sha,
                review,
                diff_text=diff_text,
                settings=settings,
            )
        return review, commit_sha

    with console.status(
        f"[bold cyan]Fetching and auditing {owner}/{repo}#{number}...[/bold cyan]"
    ):
        review, commit_sha = asyncio.run(_run())

    render_review(review)
    if post:
        console.print(
            f"\n[bold green]Posted inline review to {owner}/{repo}#{number} "
            f"(commit {commit_sha[:8]}).[/bold green]"
        )


if __name__ == "__main__":
    cli()
