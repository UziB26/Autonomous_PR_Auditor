"""Unit tests for orchestrator, Synthesizer deduplication, LLM retry, and webhook HMAC."""

import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.config import Settings
from app.llm_client import run_agent_with_tools
from app.main import app, verify_github_signature
from app.orchestrator import audit_diff, extract_changed_files
from app.schemas import (
    AgentCategory,
    AgentReport,
    AuditFinding,
    Severity,
    SynthesizedReview,
    TestGapItem,
)

SAMPLE_DIFF = """diff --git a/app/payments.py b/app/payments.py
index 1111111..2222222 100644
--- a/app/payments.py
+++ b/app/payments.py
@@ -10,4 +10,7 @@ def charge(user_id: str, amount: int) -> bool:
+    api_key = "sk_live_hardcoded_secret"
+    if amount <= 0:
+        return False
     return True
diff --git a/app/deleted.py b/app/deleted.py
deleted file mode 100644
--- a/app/deleted.py
+++ /dev/null
@@ -1 +0,0 @@
-old = 1
"""


def _sign_payload(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def test_extract_changed_files_parses_unified_diff() -> None:
    files = extract_changed_files(SAMPLE_DIFF)
    assert files == ["app/payments.py"]


def test_verify_github_signature_valid_and_invalid() -> None:
    secret = "super-secret-webhook-key"
    body = b'{"action":"opened","pull_request":{"number":7}}'
    valid_sig = _sign_payload(body, secret)

    assert verify_github_signature(body, valid_sig, secret) is True
    assert verify_github_signature(body, "sha256=deadbeef", secret) is False
    assert verify_github_signature(body, None, secret) is False
    assert verify_github_signature(body, valid_sig, "") is False
    assert verify_github_signature(body + b" ", valid_sig, secret) is False


async def test_webhook_endpoint_hmac_and_background_enqueue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_settings = Settings(
        LLM_API_KEY="test-key",
        GITHUB_WEBHOOK_SECRET="webhook-secret-123",
    )
    monkeypatch.setattr("app.main.get_settings", lambda: test_settings)

    payload = {
        "action": "opened",
        "repository": {"owner": {"login": "octocat"}, "name": "hello-world"},
        "pull_request": {"number": 42},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    valid_sig = _sign_payload(raw_body, test_settings.GITHUB_WEBHOOK_SECRET)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        # Invalid HMAC must be rejected with 401.
        bad_resp = await client.post(
            "/webhook/github",
            content=raw_body,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-Hub-Signature-256": "sha256=invalid",
            },
        )
        assert bad_resp.status_code == 401

        # Valid HMAC + allowed PR action must return 202 and run background pipeline.
        with patch("app.main.run_pr_audit_pipeline", new_callable=AsyncMock) as mock_pipeline:
            ok_resp = await client.post(
                "/webhook/github",
                content=raw_body,
                headers={
                    "X-GitHub-Event": "pull_request",
                    "X-Hub-Signature-256": valid_sig,
                },
            )
            assert ok_resp.status_code == 202
            assert ok_resp.json()["status"] == "accepted"
            mock_pipeline.assert_awaited_once_with("octocat", "hello-world", 42, test_settings)

        # Unhandled pull_request action (e.g., closed) must be ignored without running pipeline.
        closed_body = json.dumps({**payload, "action": "closed"}).encode("utf-8")
        closed_sig = _sign_payload(closed_body, test_settings.GITHUB_WEBHOOK_SECRET)
        with patch("app.main.run_pr_audit_pipeline", new_callable=AsyncMock) as mock_pipeline:
            ignored_resp = await client.post(
                "/webhook/github",
                content=closed_body,
                headers={
                    "X-GitHub-Event": "pull_request",
                    "X-Hub-Signature-256": closed_sig,
                },
            )
            assert ignored_resp.status_code == 202
            assert ignored_resp.json()["status"] == "ignored"
            mock_pipeline.assert_not_awaited()


async def test_orchestrator_deduplicates_filters_confidence_and_blocks_high_severity(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        LLM_API_KEY="test-key",
        REPO_ROOT=tmp_path,
        MIN_CONFIDENCE_THRESHOLD=0.75,
    )

    sec_finding_critical = AuditFinding(
        file_path="app/payments.py",
        line_start=11,
        line_end=11,
        severity=Severity.CRITICAL,
        category=AgentCategory.SECURITY,
        confidence=0.96,
        title="Hardcoded live secret key",
        explanation="Production secret key is hardcoded in source.",
        suggestion_patch='    api_key = os.environ["STRIPE_API_KEY"]',
    )
    overlapping_medium = AuditFinding(
        file_path="app/payments.py",
        line_start=10,
        line_end=12,
        severity=Severity.MEDIUM,
        category=AgentCategory.LOGIC,
        confidence=0.82,
        title="Static credential assignment",
        explanation="Overlapping lower-severity note on the same lines.",
        suggestion_patch=None,
    )
    low_confidence_noise = AuditFinding(
        file_path="app/payments.py",
        line_start=14,
        line_end=14,
        severity=Severity.HIGH,
        category=AgentCategory.LOGIC,
        confidence=0.40,
        title="Speculative low-confidence warning",
        explanation="Should be dropped because confidence < 0.75.",
    )
    generated_test = TestGapItem(
        target_file="app/payments.py",
        target_symbol="charge",
        missing_scenario="Rejects non-positive payment amounts",
        test_code="def test_charge_rejects_zero():\n    assert charge('u1', 0) is False\n",
    )

    sec_report = AgentReport(agent_name="security_agent", findings=[sec_finding_critical])
    logic_report = AgentReport(
        agent_name="logic_agent",
        findings=[overlapping_medium, low_confidence_noise],
    )
    tests_report = AgentReport(agent_name="tests_agent", findings=[], test_gaps=[generated_test])

    # Deliberately return an imperfectly filtered Synthesizer LLM output (with overlap,
    # low-confidence finding, and wrong approve_recommended=True) to verify our
    # Synthesizer + invariant enforcement guarantees strict correctness.
    raw_llm_synthesized = SynthesizedReview(
        summary_markdown="## Audit Summary\nDetected a critical hardcoded secret.",
        inline_findings=[overlapping_medium, sec_finding_critical, low_confidence_noise],
        suggested_tests=[generated_test, generated_test],
        approve_recommended=True,
    )

    with (
        patch("app.orchestrator.security.analyze", new=AsyncMock(return_value=sec_report)),
        patch("app.orchestrator.logic.analyze", new=AsyncMock(return_value=logic_report)),
        patch("app.orchestrator.tests.analyze", new=AsyncMock(return_value=tests_report)),
        patch(
            "app.orchestrator.run_agent_with_tools",
            new=AsyncMock(return_value=raw_llm_synthesized),
        ),
    ):
        review = await audit_diff(SAMPLE_DIFF, repo_root=tmp_path, settings=cfg)

    assert len(review.inline_findings) == 1
    assert review.inline_findings[0].severity == Severity.CRITICAL
    assert review.inline_findings[0].title == "Hardcoded live secret key"
    assert len(review.suggested_tests) == 1
    assert review.approve_recommended is False


async def test_orchestrator_approves_when_only_medium_or_low_findings_remain(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        LLM_API_KEY="test-key",
        REPO_ROOT=tmp_path,
        MIN_CONFIDENCE_THRESHOLD=0.75,
    )
    medium_finding = AuditFinding(
        file_path="app/payments.py",
        line_start=12,
        line_end=13,
        severity=Severity.MEDIUM,
        category=AgentCategory.LOGIC,
        confidence=0.88,
        title="Minor boundary condition",
        explanation="Consider logging rejected non-positive amounts.",
    )
    low_conf_critical = AuditFinding(
        file_path="app/payments.py",
        line_start=11,
        line_end=11,
        severity=Severity.CRITICAL,
        category=AgentCategory.SECURITY,
        confidence=0.50,
        title="Unverified secret suspicion",
        explanation="Below threshold; must be filtered before approval check.",
    )
    synthesized_from_llm = SynthesizedReview(
        summary_markdown="Only a medium finding remains.",
        inline_findings=[medium_finding, low_conf_critical],
        suggested_tests=[],
        approve_recommended=False,
    )

    with (
        patch(
            "app.orchestrator.security.analyze",
            new=AsyncMock(return_value=AgentReport(agent_name="security_agent", findings=[])),
        ),
        patch(
            "app.orchestrator.logic.analyze",
            new=AsyncMock(
                return_value=AgentReport(agent_name="logic_agent", findings=[medium_finding])
            ),
        ),
        patch(
            "app.orchestrator.tests.analyze",
            new=AsyncMock(return_value=AgentReport(agent_name="tests_agent", findings=[])),
        ),
        patch(
            "app.orchestrator.run_agent_with_tools",
            new=AsyncMock(return_value=synthesized_from_llm),
        ),
    ):
        review = await audit_diff(SAMPLE_DIFF, repo_root=tmp_path, settings=cfg)

    assert len(review.inline_findings) == 1
    assert review.inline_findings[0].severity == Severity.MEDIUM
    assert review.approve_recommended is True


async def test_llm_client_retries_once_on_invalid_json() -> None:
    bad_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"bad": true}', tool_calls=None))]
    )
    valid_payload = AgentReport(
        agent_name="logic_agent",
        findings=[],
        test_gaps=[],
    ).model_dump_json()
    good_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=valid_payload, tool_calls=None))]
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(side_effect=[bad_response, good_response])
            )
        )
    )
    cfg = Settings(LLM_API_KEY="test-key", MAX_TOOL_ITERATIONS=2)

    report = await run_agent_with_tools(
        system_prompt="Return an AgentReport.",
        user_prompt="Analyze empty diff.",
        response_model=AgentReport,
        tools=None,
        settings=cfg,
        client=fake_client,  # type: ignore[arg-type]
    )
    assert report.agent_name == "logic_agent"
    assert fake_client.chat.completions.create.await_count == 2
