# Autonomous PR & Codebase Auditor

A production-grade, local-first multi-agent Pull Request and codebase auditing system built with **Python 3.12+**, **`uv`**, **FastAPI**, **Pydantic v2**, and a **plug-and-play multi-provider LLM layer** (OpenAI/Codex, Anthropic Claude, Google Gemini, DeepSeek, OpenRouter, Azure OpenAI, enterprise gateways, and local Ollama).

Instead of dumping an entire repository into a single prompt, three specialist agents run in parallel and use **safe, read-only codebase tools** (`ripgrep`, bounded file reader, `git log`) to trace callers, verify context, and generate actionable inline PR reviews with one-click GitHub ```` ```suggestion ```` patches and runnable `pytest` tests.

---

## Architecture

```mermaid
flowchart LR
    Input["Local Git Diff / GitHub PR / Webhook"] --> Filter["Diff Parser, Ignore Globs & Size Budget"]
    Policy[".pr-auditor.yml Policy"] --> Filter
    Filter --> Sec["Security Agent"]
    Filter --> Log["Logic Agent"]
    Filter --> Tst["Tests Agent"]
    Tools["Read-Only Tools (search_symbol, read_file_lines, git_blame_or_log)"] <--> Sec
    Tools <--> Log
    Tools <--> Tst
    Sec --> Synth["Synthesizer + Deterministic Invariants"]
    Log --> Synth
    Tst --> Synth
    Synth --> Out["Rich CLI Report / Idempotent GitHub Inline Review"]
```

---

## Key Capabilities

- **Parallel Multi-Agent Auditing:**
  - **Security Agent:** Hunts for hardcoded secrets, SQL/command injection, unsafe `eval`/`pickle`/`subprocess(shell=True)`, path traversal, missing auth/HMAC checks, and SSRF while tracing untrusted inputs across callers.
  - **Logic Agent:** Detects off-by-one bugs, unhandled `None` dereferences, blocking I/O inside `async def`, unclosed resources, race conditions, and breaking signature changes (style nitpicks explicitly forbidden).
  - **Tests Agent:** Inspects existing `tests/` and `pyproject.toml` to emit copy-pasteable, behavioral `pytest` tests matching the repo's exact import conventions.
- **Plug-and-Play Multi-Provider Support:** Drop **any** LLM key into `.env` with `LLM_PROVIDER=auto`—automatically detects OpenAI/Codex, native Anthropic Claude Messages API, Google Gemini (`AIza` and `AQ.` keys), DeepSeek, OpenRouter, Azure OpenAI, corporate LiteLLM/vLLM gateways, or local Ollama.
- **Safe Read-Only Context Tools:** Strictly confined to `REPO_ROOT` with path, symlink, glob, and flag-injection traversal protection; 150-line read clamping; and bounded tool-call iterations.
- **Idempotent, Production-Safe GitHub Reviews:**
  - Hunk-aware inline comment partitioning (off-hunk findings move cleanly into the review summary instead of failing with HTTP `422`).
  - Invisible comment fingerprinting prevents duplicate inline comment spam across follow-up `synchronize` commits.
  - Automatic `COMMENT` fallback when GitHub Actions or self-review permissions disallow `APPROVE`/`REQUEST_CHANGES`.
- **Enterprise Scale & Cost Controls:**
  - Built-in lockfile, binary, and minified-asset filtering plus configurable per-file/total diff budgets (short-circuits with **0 LLM calls** on lockfile-only PRs).
  - Repo-level [`.pr-auditor.yml`](.pr-auditor.yml) for custom team rules, extra ignore globs, confidence thresholds, and blocking severities.
  - Per-agent latency, tool-call, and token-usage telemetry in both the CLI and a collapsed GitHub PR footer.

---

## Quick Start

### 1. Install Dependencies

```bash
cd pr-auditor
uv sync
cp .env.example .env
```

### 2. Configure Your LLM Key in `pr-auditor/.env`

With `LLM_PROVIDER=auto` (default), just paste your API key and optional model name:

| Provider | Minimal `.env` | Wire Protocol |
|---|---|---|
| **Spark by Elenjical** | `LLM_API_KEY=ej_...` (or `ELENJICAL_API_KEY=ej_...`) · `LLM_MODEL=ornith-1.5-35b` | Spark OpenAI-Compatible `/v1` + Ledger/Trace Headers |
| **OpenAI / Codex** | `LLM_API_KEY=sk-proj-...` · `LLM_MODEL=gpt-4.1` (or `o4-mini`) | OpenAI Chat Completions |
| **Anthropic Claude** | `LLM_API_KEY=sk-ant-...` · `LLM_MODEL=claude-sonnet-4-5` | Native Anthropic Messages API |
| **Google Gemini** | `LLM_API_KEY=AIza...` (or `AQ....`) · `LLM_MODEL=gemini-2.5-flash` | Google OpenAI-Compatible API |
| **DeepSeek** | `LLM_API_KEY=sk-...` · `LLM_MODEL=deepseek-chat` | DeepSeek API |
| **OpenRouter** | `LLM_API_KEY=sk-or-...` · `LLM_MODEL=anthropic/claude-sonnet-4.5` | OpenRouter API |
| **Azure OpenAI** | `LLM_PROVIDER=azure` · `LLM_API_KEY=...` · `LLM_BASE_URL=https://<res>.openai.azure.com` · `LLM_MODEL=<deployment>` | Azure OpenAI API |
| **Enterprise Gateway** | `LLM_PROVIDER=openai` · `LLM_API_KEY=...` · `LLM_BASE_URL=https://gateway/v1` · `LLM_MODEL=...` | OpenAI-Compatible API |
| **Local Ollama** | `LLM_PROVIDER=ollama` · `LLM_MODEL=qwen2.5-coder:14b` | Local OpenAI-Compatible API |

Standard vendor environment variables (`ELENJICAL_API_KEY`, `SPARK_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `AZURE_OPENAI_API_KEY`) are also automatically picked up if `LLM_API_KEY` is unset.

#### Using Spark by Elenjical (Private On-Prem / VPN)

Drop a Spark API key from **Settings → API keys** into `pr-auditor/.env`:

```env
ELENJICAL_API_KEY=ej_your_spark_api_key
# Optional overrides (defaults: https://spark.elenjical.ai/v1 and ornith-1.5-35b):
# ELENJICAL_API_URL=http://localhost:3001
# LLM_MODEL=ornith-1.5-35b
# LLM_REASONING_EFFORT=medium
# LLM_TIMEOUT_SECONDS=120
```

- Every audit automatically sends `X-Elenjical-Client`, `X-Elenjical-Prompt` (`pr-auditor:<stage>`), and a shared `X-Elenjical-Trace` ID so all 4 stages group cleanly inside Spark's Admin **Usage** and **Traces** dashboards.
- Because `spark.elenjical.ai` is private to the office network / company VPN, use **Local CLI** (`cli.py local` / `cli.py pr`) or an internal **FastAPI webhook server** directly on the network, or point GitHub Actions `runs-on` at a self-hosted runner inside the VPC.

---

## Usage Modes

### Mode 1: Local Git Diff Audit (No GitHub Needed)

Audit your current branch against `main` right in your terminal with Rich tables, syntax-highlighted patches, generated tests, and telemetry:

```bash
cd pr-auditor
uv run python cli.py local --base main --repo-root /path/to/your/repo
```

### Mode 2: Audit a Live GitHub PR via CLI

Set `GITHUB_TOKEN` in `pr-auditor/.env`, then run:

```bash
cd pr-auditor

# Dry-run in terminal
uv run python cli.py pr --owner <owner> --repo <repo> --number 42

# Post inline review comments + suggestion patches back to GitHub
uv run python cli.py pr --owner <owner> --repo <repo> --number 42 --post
```

### Mode 3: Autonomous GitHub Actions CI (Zero Server Hosting)

This repository includes [`.github/workflows/pr-audit.yml`](.github/workflows/pr-audit.yml), which automatically reviews every PR on `opened`, `synchronize`, and `reopened`:

1. Add repository secret **`LLM_API_KEY`** (Settings → Secrets and variables → Actions → Secrets).
2. Optionally add repository variables **`LLM_MODEL`**, **`LLM_PROVIDER`**, or **`LLM_BASE_URL`** under Actions → Variables.
3. Open a PR—`github-actions[bot]` posts inline comments, one-click suggestions, runnable tests, and telemetry automatically using the built-in `GITHUB_TOKEN`.

### Mode 4: FastAPI Webhook Server

For self-hosted webhook deployments:

```bash
cd pr-auditor
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **Health check:** `GET /health` → `{"status": "ok"}`
- **Webhook endpoint:** `POST /webhook/github` — validates `X-Hub-Signature-256` with constant-time `hmac.compare_digest`, filters `pull_request` (`opened`/`synchronize`), enqueues the audit pipeline in `BackgroundTasks`, and returns `202 Accepted`.

---

## Repository Policy (`.pr-auditor.yml`)

Drop a `.pr-auditor.yml` file in the root of any audited repository to customize behavior per repo (see [`.pr-auditor.yml`](.pr-auditor.yml)):

```yaml
ignore_paths:
  - "docs/assets/**"
  - "generated/**"

custom_rules:
  - "Never use blocking synchronous I/O (requests, time.sleep) inside async def functions."
  - "Always use yaml.safe_load instead of yaml.load."

block_on_severities:
  - critical
  - high

min_confidence_threshold: 0.75
max_diff_chars: 60000
max_file_diff_chars: 15000
```

---

## Repository Structure

```text
Autonomous_PR_Auditor/
├── README.md
├── .pr-auditor.yml                   # Repo-level audit policy & custom rules
├── .github/
│   └── workflows/
│       └── pr-audit.yml              # Zero-server GitHub Actions PR auditor
└── pr-auditor/
    ├── pyproject.toml
    ├── uv.lock
    ├── .env.example
    ├── cli.py                        # Typer + Rich local & PR CLI
    ├── app/
    │   ├── config.py                 # Multi-provider auto-detection & policy loader
    │   ├── schemas.py                # Strict Pydantic v2 models & telemetry
    │   ├── tools.py                  # Read-only REPO_ROOT-confined codebase tools
    │   ├── llm_client.py             # Async OpenAI / Anthropic / Azure tool-calling client
    │   ├── orchestrator.py           # Diff budgeter, parallel runner & Synthesizer node
    │   ├── github_client.py          # Hunk-aware, idempotent GitHub PR review client
    │   ├── main.py                   # FastAPI webhook server with HMAC verification
    │   └── agents/
    │       ├── security.py           # Security vulnerability & secret scanner
    │       ├── logic.py              # Correctness, concurrency & breaking-change agent
    │       └── tests.py              # Behavioral pytest test-gap generator
    └── tests/
        ├── test_schemas.py
        ├── test_tools.py
        └── test_orchestrator.py
```

---

## Development, Testing & Benchmarking

```bash
cd pr-auditor
uv run pytest -v
uv run ruff check .
```

### Seeded PR Evaluation Suite

Benchmark defect recall, clean-PR false-positive rate, test-syntax validity, latency, and token spend across any LLM provider or model:

```bash
cd pr-auditor

# Run the full 6-case seeded benchmark suite
uv run python -m evals.runner

# Run specific cases, add a delay for low-RPM keys, and export a JSON scorecard
uv run python -m evals.runner --case sqli_cross_file --case clean_refactor_pr --delay 10 --output eval_report.json
```
