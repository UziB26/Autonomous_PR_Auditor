"""FastAPI webhook server with HMAC-SHA256 verification and background PR auditing."""

import hashlib
import hmac
import json
import logging
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, status

from app.config import Settings, get_settings
from app.github_client import fetch_pr_diff, post_pr_review
from app.orchestrator import audit_diff

logger = logging.getLogger(__name__)

ALLOWED_PR_ACTIONS = frozenset({"opened", "synchronize"})

app = FastAPI(
    title="Autonomous PR & Codebase Auditor",
    version="0.1.0",
)


def verify_github_signature(
    payload_body: bytes,
    signature_header: str | None,
    webhook_secret: str,
) -> bool:
    """Validate GitHub's X-Hub-Signature-256 header using constant-time HMAC comparison."""
    if not webhook_secret or not signature_header:
        return False
    if not signature_header.startswith("sha256="):
        return False

    expected_digest = hmac.new(
        webhook_secret.encode("utf-8"),
        msg=payload_body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    expected_signature = f"sha256={expected_digest}"
    return hmac.compare_digest(expected_signature, signature_header)


async def run_pr_audit_pipeline(
    owner: str,
    repo: str,
    pr_number: int,
    settings: Settings | None = None,
) -> None:
    """Execute the end-to-end fetch -> audit_diff -> post_pr_review background pipeline."""
    cfg = settings or get_settings()
    try:
        logger.info("Starting audit pipeline for %s/%s#%d", owner, repo, pr_number)
        diff_text, commit_sha = await fetch_pr_diff(owner, repo, pr_number, settings=cfg)
        review = await audit_diff(diff_text, settings=cfg)
        await post_pr_review(
            owner,
            repo,
            pr_number,
            commit_sha,
            review,
            diff_text=diff_text,
            settings=cfg,
        )
        logger.info(
            "Posted audit review for %s/%s#%d (findings=%d, approve=%s)",
            owner,
            repo,
            pr_number,
            len(review.inline_findings),
            review.approve_recommended,
        )
    except Exception:
        logger.exception("PR audit pipeline failed for %s/%s#%d", owner, repo, pr_number)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness health-check endpoint."""
    return {"status": "ok"}


@app.post("/webhook/github", status_code=status.HTTP_202_ACCEPTED)
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_github_event: str | None = Header(default=None, alias="X-GitHub-Event"),
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
) -> dict[str, Any]:
    """Receive GitHub webhook events, verify HMAC signature, and enqueue PR audits."""
    cfg = get_settings()
    raw_body = await request.body()

    if not verify_github_signature(raw_body, x_hub_signature_256, cfg.GITHUB_WEBHOOK_SECRET):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Hub-Signature-256 signature.",
        )

    if x_github_event != "pull_request":
        return {"status": "ignored", "reason": f"Unhandled event: {x_github_event}"}

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON payload.",
        ) from exc

    action = payload.get("action")
    if action not in ALLOWED_PR_ACTIONS:
        return {"status": "ignored", "reason": f"Unhandled pull_request action: {action}"}

    try:
        repository = payload["repository"]
        owner = repository["owner"]["login"]
        repo = repository["name"]
        pr_number = int(payload["pull_request"]["number"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required pull_request repository metadata.",
        ) from exc

    background_tasks.add_task(run_pr_audit_pipeline, owner, repo, pr_number, cfg)
    return {
        "status": "accepted",
        "owner": owner,
        "repo": repo,
        "pr_number": pr_number,
        "action": action,
    }
