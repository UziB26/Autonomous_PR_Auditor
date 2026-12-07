"""Unit tests for orchestrator, Synthesizer deduplication, LLM retry, and webhook HMAC."""

import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.config import RepoAuditPolicy, Settings, load_repo_policy
from app.llm_client import run_agent_with_tools
from app.main import app, verify_github_signature
from app.orchestrator import (
    audit_diff,
    extract_changed_files,
    filter_and_budget_diff,
    parse_diff,
)
from app.schemas import (
    AgentCategory,
    AgentReport,
    AgentTelemetry,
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
        category=AgentCategory.SECURITY,
        confidence=0.82,
        title="Static credential assignment",
        explanation="Overlapping lower-severity duplicate security note on the same lines.",
        suggestion_patch=None,
    )
    distinct_logic_same_lines = AuditFinding(
        file_path="app/payments.py",
        line_start=10,
        line_end=12,
        severity=Severity.HIGH,
        category=AgentCategory.LOGIC,
        confidence=0.90,
        title="Unclosed payment client session",
        explanation="Distinct logic resource leak overlapping the same function lines.",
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

    sec_report = AgentReport(
        agent_name="security_agent",
        findings=[sec_finding_critical, overlapping_medium],
    )
    logic_report = AgentReport(
        agent_name="logic_agent",
        findings=[distinct_logic_same_lines, low_confidence_noise],
    )
    tests_report = AgentReport(agent_name="tests_agent", findings=[], test_gaps=[generated_test])

    # Deliberately return an imperfectly filtered Synthesizer LLM output (with same-category
    # overlap, distinct cross-category finding on overlapping lines, low-confidence finding,
    # and wrong approve_recommended=True) to verify invariant enforcement.
    raw_llm_synthesized = SynthesizedReview(
        summary_markdown="## Audit Summary\nDetected a critical hardcoded secret.",
        inline_findings=[
            overlapping_medium,
            sec_finding_critical,
            distinct_logic_same_lines,
            low_confidence_noise,
        ],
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

    # Same-category security overlap collapsed to CRITICAL; distinct logic finding preserved!
    assert len(review.inline_findings) == 2
    assert review.inline_findings[0].severity == Severity.CRITICAL
    assert review.inline_findings[0].category == AgentCategory.SECURITY
    assert review.inline_findings[0].title == "Hardcoded live secret key"
    assert review.inline_findings[1].category == AgentCategory.LOGIC
    assert review.inline_findings[1].title == "Unclosed payment client session"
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


def test_provider_auto_detection_from_keys_models_and_urls() -> None:
    # Anthropic via key prefix
    ant = Settings(_env_file=None, LLM_API_KEY="sk-ant-test-123").resolve_llm_config()
    assert ant.provider == "anthropic"
    assert ant.protocol == "anthropic"
    assert ant.model.startswith("claude")

    # Gemini via AI Studio (AIza) or Cloud/Express (AQ.) key prefix
    gem = Settings(_env_file=None, LLM_API_KEY="AIzaSyTestKey").resolve_llm_config()
    assert gem.provider == "gemini"
    assert gem.protocol == "openai_compat"
    assert gem.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"

    gem_aq = Settings(_env_file=None, LLM_API_KEY="AQ.TestKey123").resolve_llm_config()
    assert gem_aq.provider == "gemini"
    assert gem_aq.protocol == "openai_compat"
    assert gem_aq.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"

    # OpenAI via key prefix
    oai = Settings(_env_file=None, LLM_API_KEY="sk-proj-test-key").resolve_llm_config()
    assert oai.provider == "openai"
    assert oai.protocol == "openai_compat"
    assert oai.base_url == "https://api.openai.com/v1"

    # OpenRouter via model slug
    or_cfg = Settings(
        _env_file=None,
        LLM_API_KEY="sk-or-v1-test",
        LLM_MODEL="anthropic/claude-sonnet-4.5",
    ).resolve_llm_config()
    assert or_cfg.provider == "openrouter"
    assert or_cfg.base_url == "https://openrouter.ai/api/v1"

    # Azure via endpoint URL
    az = Settings(
        _env_file=None,
        LLM_API_KEY="azure-secret",
        LLM_BASE_URL="https://corp-ai.openai.azure.com",
        LLM_MODEL="gpt-4o-deploy",
    ).resolve_llm_config()
    assert az.provider == "azure"
    assert az.protocol == "azure"

    # Vendor fallback env var (ANTHROPIC_API_KEY without LLM_API_KEY)
    vendor = Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-vendor").resolve_llm_config()
    assert vendor.provider == "anthropic"
    assert vendor.api_key == "sk-ant-vendor"

    # Ollama needs no API key
    ollama = Settings(_env_file=None, LLM_PROVIDER="ollama").resolve_llm_config()
    assert ollama.provider == "ollama"
    assert ollama.api_key == "ollama"
    assert ollama.base_url == "http://localhost:11434/v1"

    # Spark by Elenjical via ej_ key prefix
    spark = Settings(_env_file=None, LLM_API_KEY="ej_live_secret").resolve_llm_config()
    assert spark.provider == "spark"
    assert spark.protocol == "openai_compat"
    assert spark.base_url == "https://spark.elenjical.ai/v1"
    assert spark.model == "ornith-1.5-35b"

    # Spark via ELENJICAL_API_KEY + ELENJICAL_API_URL without /v1 + elenjical/ model prefix
    spark_local = Settings(
        _env_file=None,
        ELENJICAL_API_KEY="ej_dev_key",
        ELENJICAL_API_URL="http://localhost:3001",
        LLM_MODEL="elenjical/ornith-1.5-35b",
        LLM_REASONING_EFFORT="medium",
    ).resolve_llm_config()
    assert spark_local.provider == "spark"
    assert spark_local.api_key == "ej_dev_key"
    assert spark_local.base_url == "http://localhost:3001/v1"
    assert spark_local.model == "ornith-1.5-35b"
    assert spark_local.reasoning_effort == "medium"


async def test_openai_tool_loop_executes_tools_and_omits_temp_for_reasoning_models(
    tmp_path: Path,
) -> None:
    from app.tools import ToolRegistry

    (tmp_path / "demo.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    registry = ToolRegistry(repo_root=tmp_path)

    tool_call_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="tc_1",
                            function=SimpleNamespace(
                                name="read_file_lines",
                                arguments=json.dumps(
                                    {"file_path": "demo.py", "start_line": 1, "end_line": 2}
                                ),
                            ),
                        )
                    ],
                )
            )
        ]
    )
    final_json = AgentReport(
        agent_name="security_agent",
        findings=[],
        test_gaps=[],
    ).model_dump_json()
    final_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=final_json, tool_calls=None))]
    )

    create_mock = AsyncMock(side_effect=[tool_call_resp, final_resp])
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
    )
    cfg = Settings(_env_file=None, LLM_API_KEY="sk-proj-x", LLM_MODEL="o4-mini")

    report = await run_agent_with_tools(
        system_prompt="Audit",
        user_prompt="Inspect demo.py",
        response_model=AgentReport,
        tools=registry,
        settings=cfg,
        client=fake_client,
    )
    assert report.agent_name == "security_agent"
    assert create_mock.await_count == 2

    # Reasoning model o4-mini must NOT receive temperature parameter.
    for call in create_mock.await_args_list:
        assert "temperature" not in call.kwargs

    # Second request messages must contain the tool result from reading demo.py.
    second_messages = create_mock.await_args_list[1].kwargs["messages"]
    tool_msgs = [m for m in second_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "1: def greet():" in tool_msgs[0]["content"]


async def test_anthropic_native_tool_loop_and_validation_retry(tmp_path: Path) -> None:
    from app.tools import ToolRegistry

    (tmp_path / "mod.py").write_text("SECRET = 'abc'\n", encoding="utf-8")
    registry = ToolRegistry(repo_root=tmp_path)

    tool_turn = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Let me inspect mod.py."),
            SimpleNamespace(
                type="tool_use",
                id="toolu_01",
                name="read_file_lines",
                input={"file_path": "mod.py", "start_line": 1, "end_line": 5},
            ),
        ]
    )
    bad_json_turn = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"unexpected": 1}')]
    )
    valid_json = AgentReport(
        agent_name="security_agent",
        findings=[],
        test_gaps=[],
    ).model_dump_json()
    good_json_turn = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text=f"Here is the report:\n```json\n{valid_json}\n```")
        ]
    )

    create_mock = AsyncMock(side_effect=[tool_turn, bad_json_turn, good_json_turn])
    fake_anthropic = SimpleNamespace(messages=SimpleNamespace(create=create_mock))
    cfg = Settings(_env_file=None, LLM_API_KEY="sk-ant-test", LLM_MODEL="claude-sonnet-4-5")

    report = await run_agent_with_tools(
        system_prompt="Audit security.",
        user_prompt="Check mod.py",
        response_model=AgentReport,
        tools=registry,
        settings=cfg,
        client=fake_anthropic,
    )
    assert report.agent_name == "security_agent"
    assert create_mock.await_count == 3

    # Verify Anthropic tool_result block was sent back after tool_use.
    second_messages = create_mock.await_args_list[1].kwargs["messages"]
    tool_result_blocks = second_messages[-1]["content"]
    assert tool_result_blocks[0]["type"] == "tool_result"
    assert tool_result_blocks[0]["tool_use_id"] == "toolu_01"
    assert "1: SECRET = 'abc'" in tool_result_blocks[0]["content"]


def test_load_repo_policy_reads_yaml_and_validates(tmp_path: Path) -> None:
    # Default policy when no file exists.
    default_policy = load_repo_policy(tmp_path)
    assert default_policy.custom_rules == []
    assert default_policy.block_on_severities == [Severity.CRITICAL, Severity.HIGH]

    # Valid .pr-auditor.yml.
    (tmp_path / ".pr-auditor.yml").write_text(
        "ignore_paths:\n  - 'generated/**'\n"
        "custom_rules:\n  - 'Use httpx instead of requests'\n"
        "block_on_severities:\n  - critical\n"
        "min_confidence_threshold: 0.8\n"
        "max_diff_chars: 10000\n",
        encoding="utf-8",
    )
    loaded = load_repo_policy(tmp_path)
    assert loaded.ignore_paths == ["generated/**"]
    assert loaded.custom_rules == ["Use httpx instead of requests"]
    assert loaded.block_on_severities == [Severity.CRITICAL]
    assert loaded.min_confidence_threshold == 0.8
    assert loaded.max_diff_chars == 10_000

    # Invalid top-level YAML list raises ValueError.
    (tmp_path / ".pr-auditor.yml").write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_repo_policy(tmp_path)


def test_filter_and_budget_diff_skips_lockfiles_and_truncates_large_files() -> None:
    big_added = "\n".join(f"+line_{i} = {i}" for i in range(400))
    diff_text = (
        "diff --git a/uv.lock b/uv.lock\n"
        "--- a/uv.lock\n+++ b/uv.lock\n@@ -1 +1,2 @@\n+version = 2\n"
        "diff --git a/generated/client.py b/generated/client.py\n"
        "--- a/generated/client.py\n+++ b/generated/client.py\n@@ -1 +1,2 @@\n+auto = 1\n"
        "diff --git a/app/large.py b/app/large.py\n"
        f"--- a/app/large.py\n+++ b/app/large.py\n@@ -1 +1,400 @@\n{big_added}\n"
    )
    policy = RepoAuditPolicy(
        ignore_paths=["generated/**"],
        max_file_diff_chars=1_200,
        max_diff_chars=5_000,
    )
    filtered = filter_and_budget_diff(parse_diff(diff_text), policy)
    assert filtered.skipped_files == ["uv.lock", "generated/client.py"]
    assert filtered.changed_files == ["app/large.py"]
    assert filtered.truncated_files == ["app/large.py"]
    assert "file diff truncated at 1200 chars" in filtered.diff_text


async def test_audit_diff_skips_llm_when_only_lockfiles_changed(tmp_path: Path) -> None:
    lock_only_diff = (
        "diff --git a/package-lock.json b/package-lock.json\n"
        "--- a/package-lock.json\n"
        "+++ b/package-lock.json\n"
        "@@ -1 +1,2 @@\n"
        '+  "lockfileVersion": 3\n'
    )
    cfg = Settings(_env_file=None, LLM_API_KEY="test-key", REPO_ROOT=tmp_path)
    with patch("app.orchestrator.security.analyze", new_callable=AsyncMock) as mock_sec:
        review = await audit_diff(lock_only_diff, repo_root=tmp_path, settings=cfg)

    mock_sec.assert_not_awaited()
    assert review.approve_recommended is True
    assert review.metrics is not None
    assert review.metrics.skipped_files == ["package-lock.json"]


async def test_audit_diff_respects_policy_block_severities_and_captures_telemetry(
    tmp_path: Path,
) -> None:
    cfg = Settings(_env_file=None, LLM_API_KEY="sk-proj-test", REPO_ROOT=tmp_path)
    policy = RepoAuditPolicy(block_on_severities=[Severity.CRITICAL])

    high_finding = AuditFinding(
        file_path="app/payments.py",
        line_start=11,
        line_end=11,
        severity=Severity.HIGH,
        category=AgentCategory.LOGIC,
        confidence=0.90,
        title="High severity non-blocking under critical-only policy",
        explanation="Policy only blocks merge on critical severity.",
    )
    synth_payload = SynthesizedReview(
        summary_markdown="High finding detected, but policy only blocks on critical.",
        inline_findings=[high_finding],
        suggested_tests=[],
        approve_recommended=False,
    ).model_dump_json()

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=synth_payload, tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=320, completion_tokens=80),
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=fake_resp)))
    )

    telemetry_sink: list[AgentTelemetry] = []
    report = await run_agent_with_tools(
        system_prompt="Synthesize",
        user_prompt="Run",
        response_model=SynthesizedReview,
        tools=None,
        settings=cfg,
        client=fake_client,
        telemetry_stage="synthesizer",
        telemetry_sink=telemetry_sink,
    )
    assert len(telemetry_sink) == 1
    assert telemetry_sink[0].stage == "synthesizer"
    assert telemetry_sink[0].input_tokens == 320
    assert telemetry_sink[0].output_tokens == 80
    assert telemetry_sink[0].total_tokens == 400
    assert telemetry_sink[0].llm_calls == 1

    # Verify policy block_on_severities=[CRITICAL] overrides approve_recommended to True for HIGH.
    with (
        patch(
            "app.orchestrator.security.analyze",
            new=AsyncMock(return_value=AgentReport(agent_name="security_agent", findings=[])),
        ),
        patch(
            "app.orchestrator.logic.analyze",
            new=AsyncMock(
                return_value=AgentReport(agent_name="logic_agent", findings=[high_finding])
            ),
        ),
        patch(
            "app.orchestrator.tests.analyze",
            new=AsyncMock(return_value=AgentReport(agent_name="tests_agent", findings=[])),
        ),
        patch("app.orchestrator.run_agent_with_tools", new=AsyncMock(return_value=report)),
    ):
        final_review = await audit_diff(
            SAMPLE_DIFF,
            repo_root=tmp_path,
            settings=cfg,
            policy=policy,
        )

    assert final_review.approve_recommended is True
    assert final_review.metrics is not None


async def test_llm_client_retries_transient_429_errors_with_backoff() -> None:
    from openai import RateLimitError

    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    rate_limit_resp = httpx.Response(429, request=req, headers={"Retry-After": "0"})
    err = RateLimitError("Rate limited", response=rate_limit_resp, body=None)

    valid_json = AgentReport(
        agent_name="logic_agent",
        findings=[],
        test_gaps=[],
    ).model_dump_json()
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=valid_json, tool_calls=None))]
    )

    create_mock = AsyncMock(side_effect=[err, err, ok_resp])
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
    )
    cfg = Settings(
        _env_file=None,
        LLM_API_KEY="sk-proj-test",
        LLM_MAX_RETRIES=3,
        LLM_RETRY_BASE_DELAY=0.0,
    )

    report = await run_agent_with_tools(
        system_prompt="Audit",
        user_prompt="Diff",
        response_model=AgentReport,
        tools=None,
        settings=cfg,
        client=fake_client,
    )
    assert report.agent_name == "logic_agent"
    assert create_mock.await_count == 3


async def test_orchestrator_degrades_gracefully_on_single_agent_failure(
    tmp_path: Path,
) -> None:
    cfg = Settings(_env_file=None, LLM_API_KEY="test-key", REPO_ROOT=tmp_path)
    clean_synth = SynthesizedReview(
        summary_markdown="Logic and tests agents found no defects.",
        inline_findings=[],
        suggested_tests=[],
        approve_recommended=True,
    )

    with (
        patch(
            "app.orchestrator.security.analyze",
            new=AsyncMock(side_effect=RuntimeError("Upstream 503 outage")),
        ),
        patch(
            "app.orchestrator.logic.analyze",
            new=AsyncMock(return_value=AgentReport(agent_name="logic_agent", findings=[])),
        ),
        patch(
            "app.orchestrator.tests.analyze",
            new=AsyncMock(return_value=AgentReport(agent_name="tests_agent", findings=[])),
        ),
        patch("app.orchestrator.run_agent_with_tools", new=AsyncMock(return_value=clean_synth)),
    ):
        review = await audit_diff(SAMPLE_DIFF, repo_root=tmp_path, settings=cfg)

    # Fail-safe: partial audit must disable auto-approval and warn clearly.
    assert review.approve_recommended is False
    assert "Partial audit" in review.summary_markdown
    assert review.metrics is not None
    assert len(review.metrics.failed_agents) == 1
    assert "security_agent" in review.metrics.failed_agents[0]


async def test_orchestrator_raises_when_all_agents_fail(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, LLM_API_KEY="test-key", REPO_ROOT=tmp_path)
    boom = AsyncMock(side_effect=RuntimeError("Total outage"))
    with (
        patch("app.orchestrator.security.analyze", new=boom),
        patch("app.orchestrator.logic.analyze", new=boom),
        patch("app.orchestrator.tests.analyze", new=boom),
        pytest.raises(RuntimeError, match="All specialist audit agents failed"),
    ):
        await audit_diff(SAMPLE_DIFF, repo_root=tmp_path, settings=cfg)


async def test_spark_provider_sends_elenjical_trace_headers_and_reasoning_effort() -> None:
    valid_json = AgentReport(
        agent_name="security_agent",
        findings=[],
        test_gaps=[],
    ).model_dump_json()
    ok_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=valid_json,
                    reasoning_content="Checked SQL query safety.",
                    tool_calls=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50),
    )

    create_mock = AsyncMock(return_value=ok_resp)
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
    )
    cfg = Settings(
        _env_file=None,
        ELENJICAL_API_KEY="ej_test_123",
        LLM_REASONING_EFFORT="high",
    )

    report = await run_agent_with_tools(
        system_prompt="Audit security.",
        user_prompt="Inspect diff.",
        response_model=AgentReport,
        tools=None,
        settings=cfg,
        client=fake_client,
        telemetry_stage="security_agent",
        trace_id="trace-abc-999",
    )
    assert report.agent_name == "security_agent"
    call_kwargs = create_mock.await_args.kwargs
    assert call_kwargs["model"] == "ornith-1.5-35b"
    assert call_kwargs["extra_body"] == {"reasoning_effort": "high"}
    assert call_kwargs["extra_headers"] == {
        "X-Elenjical-Client": "pr-auditor/0.1.0",
        "X-Elenjical-Prompt-Version": "0.1.0",
        "X-Elenjical-Prompt": "pr-auditor:security_agent",
        "X-Elenjical-Trace": "trace-abc-999",
    }


def test_extract_json_payload_ignores_braces_in_leading_prose() -> None:
    from app.llm_client import _extract_json_payload

    raw = (
        "Checked f'{currency} {total:.2f}' formatting and confirmed no security issues.\n"
        '{"agent_name": "security_agent", "findings": [], "test_gaps": []}'
    )
    extracted = _extract_json_payload(raw)
    report = AgentReport.model_validate_json(extracted)
    assert report.agent_name == "security_agent"


async def test_spark_sse_streaming_reassembles_tool_calls_and_usage(tmp_path: Path) -> None:
    from app.tools import ToolRegistry

    (tmp_path / "sample.py").write_text("x = 1\n", encoding="utf-8")
    registry = ToolRegistry(repo_root=tmp_path)

    async def tool_call_stream():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        reasoning_content="Checking sample.py.",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_sse_1",
                                function=SimpleNamespace(name="read_file_", arguments='{"file_'),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        reasoning_content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(
                                    name="lines",
                                    arguments='path": "sample.py", "start_line": 1, "end_line": 2}',
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    final_json = AgentReport(
        agent_name="logic_agent",
        findings=[],
        test_gaps=[],
    ).model_dump_json()

    async def final_stream():
        mid = len(final_json) // 2
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=final_json[:mid]))],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=final_json[mid:]))],
            usage=SimpleNamespace(prompt_tokens=150, completion_tokens=30),
        )

    create_mock = AsyncMock(side_effect=[tool_call_stream(), final_stream()])
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
    )
    cfg = Settings(_env_file=None, ELENJICAL_API_KEY="ej_stream_test")
    telemetry_sink: list[AgentTelemetry] = []

    report = await run_agent_with_tools(
        system_prompt="Audit",
        user_prompt="Inspect sample.py",
        response_model=AgentReport,
        tools=registry,
        settings=cfg,
        client=fake_client,
        telemetry_stage="logic_agent",
        telemetry_sink=telemetry_sink,
    )
    assert report.agent_name == "logic_agent"
    assert create_mock.await_count == 2
    assert create_mock.await_args_list[0].kwargs["stream"] is True
    assert telemetry_sink[0].input_tokens == 250
    assert telemetry_sink[0].output_tokens == 50
    assert telemetry_sink[0].tool_calls == 1
