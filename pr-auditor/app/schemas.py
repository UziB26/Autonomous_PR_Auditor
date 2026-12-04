"""Strict Pydantic v2 schemas for diffs, tool calls, findings, and reviews."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class Severity(StrEnum):
    """Severity level for an audit finding."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class AgentCategory(StrEnum):
    """Specialist domain category for an audit finding."""

    SECURITY = "security"
    LOGIC = "logic"
    TEST_GAP = "test_gap"


class DiffFile(BaseModel):
    """Parsed metadata for a single file modified in a unified diff."""

    path: str
    old_path: str | None = None
    added_lines: list[int] = Field(default_factory=list)
    diff_lines: list[int] = Field(default_factory=list)
    diff_hunk: str = ""


class ParsedDiff(BaseModel):
    """Structured representation of a unified git diff."""

    raw_diff: str
    changed_files: list[str] = Field(default_factory=list)
    files: list[DiffFile] = Field(default_factory=list)


class ToolCallRequest(BaseModel):
    """Structured LLM tool invocation request."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    """Result returned by executing a registered codebase tool."""

    tool_call_id: str
    name: str
    output: str
    is_error: bool = False


class AuditFinding(BaseModel):
    """A single actionable defect discovered during PR auditing."""

    file_path: str = Field(..., min_length=1)
    line_start: int = Field(..., ge=1)
    line_end: int = Field(..., ge=1)
    severity: Severity
    category: AgentCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    title: str = Field(..., min_length=1, max_length=200)
    explanation: str = Field(..., min_length=1)
    suggestion_patch: str | None = None

    @model_validator(mode="after")
    def validate_line_range(self) -> "AuditFinding":
        """Ensure line_end is never less than line_start."""
        if self.line_end < self.line_start:
            raise ValueError(
                f"line_end ({self.line_end}) must be greater than or equal to "
                f"line_start ({self.line_start})"
            )
        return self


class TestGapItem(BaseModel):
    """A missing test scenario paired with a runnable unit test snippet."""

    __test__ = False

    target_file: str = Field(..., min_length=1)
    target_symbol: str = Field(..., min_length=1)
    missing_scenario: str = Field(..., min_length=1)
    test_code: str = Field(..., min_length=1)


class AgentReport(BaseModel):
    """Structured output emitted by an individual specialist agent."""

    agent_name: str = Field(..., min_length=1)
    findings: list[AuditFinding] = Field(default_factory=list)
    test_gaps: list[TestGapItem] = Field(default_factory=list)


class AgentTelemetry(BaseModel):
    """Runtime latency, call count, and token usage for one agent or synthesizer stage."""

    stage: str = Field(..., min_length=1)
    provider: str = ""
    model: str = ""
    duration_seconds: float = Field(default=0.0, ge=0.0)
    llm_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """Return combined input and output token count."""
        return self.input_tokens + self.output_tokens


class AuditMetrics(BaseModel):
    """Aggregate audit execution telemetry and diff-budget statistics."""

    total_duration_seconds: float = Field(default=0.0, ge=0.0)
    skipped_files: list[str] = Field(default_factory=list)
    truncated_files: list[str] = Field(default_factory=list)
    failed_agents: list[str] = Field(default_factory=list)
    agents: list[AgentTelemetry] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        """Total prompt/input tokens across all stages."""
        return sum(item.input_tokens for item in self.agents)

    @property
    def total_output_tokens(self) -> int:
        """Total completion/output tokens across all stages."""
        return sum(item.output_tokens for item in self.agents)

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed across all stages."""
        return self.total_input_tokens + self.total_output_tokens


class SynthesizedReview(BaseModel):
    """Final deduplicated and threshold-filtered PR audit review."""

    summary_markdown: str = Field(..., min_length=1)
    inline_findings: list[AuditFinding] = Field(default_factory=list)
    suggested_tests: list[TestGapItem] = Field(default_factory=list)
    approve_recommended: bool
    metrics: AuditMetrics | None = None
