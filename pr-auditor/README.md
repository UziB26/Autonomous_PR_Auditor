# Autonomous PR & Codebase Auditor

A production-grade, local-first multi-agent Pull Request and codebase auditing system built with Python 3.12+, `uv`, FastAPI, Pydantic v2, and OpenAI-compatible async tool calling.

## Architecture

1. **Unified Diff Parser & Orchestrator (`app/orchestrator.py`)**
   - Extracts changed files (`+++ b/...`) and right-side line numbers from unified diffs.
   - Dispatches three specialist agents concurrently via `asyncio.gather()`:
     - **Security Agent (`app/agents/security.py`)**: Scans for hardcoded secrets, injection flaws, unsafe `eval`/`pickle`/`subprocess(shell=True)`, path traversal, missing auth/HMAC checks, and SSRF while tracing callers via `search_symbol`.
     - **Logic Agent (`app/agents/logic.py`)**: Detects off-by-one bugs, unhandled `None` dereferences, blocking I/O inside `async def`, unclosed resources, race conditions, and breaking signature changes.
     - **Tests Agent (`app/agents/tests.py`)**: Inspects existing `tests/` via `read_file_lines` and emits copy-pasteable `pytest` regression tests for uncovered branches.
   - **Synthesizer Node**: Filters findings below `MIN_CONFIDENCE_THRESHOLD`, deduplicates overlapping file/line findings (keeping the higher-severity, clearer defect), enforces `approve_recommended = False` whenever any `critical` or `high` finding remains, and generates `summary_markdown`.
2. **Read-Only Codebase Tools (`app/tools.py`)**
   - `search_symbol`: Ripgrep (`rg -n --max-count 30`) search strictly confined to `REPO_ROOT` with traversal & flag-injection protection (and pure-Python fallback if `rg` is absent).
   - `read_file_lines`: Line-numbered reader strictly confined to `REPO_ROOT` and clamped to 150 lines per call.
   - `git_blame_or_log`: Recent `git log -n <limit> --oneline -- <file_path>` history scoped to `REPO_ROOT`.
3. **GitHub Client & Webhook Server (`app/github_client.py`, `app/main.py`)**
   - Constant-time `X-Hub-Signature-256` HMAC-SHA256 verification (`hmac.compare_digest`).
   - Filters `pull_request` events for `opened` and `synchronize`, enqueues `fetch -> audit_diff -> post_pr_review` in FastAPI `BackgroundTasks`, and returns `202 Accepted`.
4. **Local CLI (`cli.py`)**
   - Run full multi-agent audits against local `git diff` or live GitHub PRs with Rich tables and syntax-highlighted patches/tests.

## Setup

```bash
cd pr-auditor
cp .env.example .env
# Edit .env with your LLM_API_KEY (DeepSeek, OpenRouter, OpenAI, etc.) and optional GitHub credentials
uv sync
```

## Usage

### Local Git Diff Audit

```bash
uv run python cli.py local --base main
```

### Live GitHub PR Audit (dry-run or post inline review)

```bash
# Audit locally and render in terminal
uv run python cli.py pr --owner octocat --repo hello-world --number 42

# Audit and post inline GitHub PR review comments
uv run python cli.py pr --owner octocat --repo hello-world --number 42 --post
```

### Run FastAPI Webhook Server

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Health check: `GET /health`
- GitHub Webhook: `POST /webhook/github`

## Testing & Linting

```bash
uv run pytest
uv run ruff check .
```
