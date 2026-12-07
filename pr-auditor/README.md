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
uv sync
```

### Plug-and-Play LLM Providers (`.env`)

`LLM_PROVIDER=auto` (default) automatically detects the provider, wire protocol, and endpoint URL from your API key prefix, `LLM_MODEL`, `LLM_BASE_URL`, or standard vendor env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `AZURE_OPENAI_API_KEY`):

| Provider | Minimal `.env` | Wire Protocol |
|---|---|---|
| **OpenAI / Codex** | `LLM_API_KEY=sk-proj-...` + `LLM_MODEL=gpt-4.1` (or `o4-mini`) | OpenAI Chat Completions |
| **Anthropic Claude** | `LLM_API_KEY=sk-ant-...` + `LLM_MODEL=claude-sonnet-4-5` | Native Anthropic Messages API |
| **Google Gemini** | `LLM_API_KEY=AIza...` + `LLM_MODEL=gemini-2.5-pro` | Google OpenAI-Compatible API |
| **DeepSeek** | `LLM_API_KEY=sk-...` + `LLM_MODEL=deepseek-chat` | DeepSeek OpenAI-Compatible API |
| **OpenRouter** | `LLM_API_KEY=sk-or-...` + `LLM_MODEL=anthropic/claude-sonnet-4.5` | OpenRouter API |
| **Azure OpenAI** | `LLM_PROVIDER=azure` + `LLM_API_KEY=...` + `LLM_BASE_URL=https://<res>.openai.azure.com` + `LLM_MODEL=<deployment>` | Azure OpenAI API |
| **Enterprise Gateway (LiteLLM / vLLM)** | `LLM_PROVIDER=openai` + `LLM_API_KEY=...` + `LLM_BASE_URL=https://gateway/v1` + `LLM_MODEL=...` | OpenAI-Compatible API |
| **Local Ollama** | `LLM_PROVIDER=ollama` + `LLM_MODEL=qwen2.5-coder:14b` | Local OpenAI-Compatible API |

### Repository Policy (`.pr-auditor.yml`)

Place an optional `.pr-auditor.yml` in the root of any audited repository to configure team rules, ignored globs (in addition to built-in lockfile/minified/binary ignores), diff character budgets, and merge-blocking severities:

```yaml
ignore_paths:
  - "generated/**"
custom_rules:
  - "Never use blocking synchronous I/O inside async def functions."
block_on_severities:
  - critical
  - high
min_confidence_threshold: 0.75
max_diff_chars: 60000
max_file_diff_chars: 15000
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
