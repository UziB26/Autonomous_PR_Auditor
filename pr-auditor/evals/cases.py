"""Declarative seeded PR eval cases for security, logic, cross-file breaks, and clean PRs."""

from pydantic import BaseModel, Field

from app.schemas import AgentCategory, Severity


class ExpectedDefect(BaseModel):
    """Ground-truth defect expected to be caught by the auditor."""

    name: str
    file_path: str
    category: AgentCategory
    min_severity: Severity
    line_start: int = Field(..., ge=1)
    line_end: int = Field(..., ge=1)
    keywords: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    """A self-contained mini-repository and unified diff with ground-truth expectations."""

    case_id: str
    description: str
    files: dict[str, str]
    diff_text: str
    expected_approve: bool
    expected_findings: list[ExpectedDefect] = Field(default_factory=list)
    max_false_positives: int = Field(default=0, ge=0)
    expect_suggested_tests: bool = False
    expect_zero_llm_calls: bool = False


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="sqli_cross_file",
        description="Untrusted route parameter flows across files into an interpolated SQL query.",
        files={
            "app/__init__.py": "",
            "app/routes.py": (
                "from app.repo import search_orders\n\n"
                "def handle_search_request(query_params: dict[str, str], db_path: str) -> list:\n"
                "    term = query_params.get('q', '')\n"
                "    return search_orders(db_path, term)\n"
            ),
            "app/repo.py": (
                "import sqlite3\n\n"
                "def search_orders(db_path: str, search_term: str) -> list[tuple]:\n"
                "    with sqlite3.connect(db_path) as conn:\n"
                "        sql = (\n"
                "            f\"SELECT id, total FROM orders WHERE note LIKE '%{search_term}%'\"\n"
                "        )\n"
                "        return conn.execute(sql).fetchall()\n"
            ),
            "tests/test_repo.py": (
                "def test_placeholder() -> None:\n"
                "    assert True\n"
            ),
        },
        diff_text=(
            "diff --git a/app/repo.py b/app/repo.py\n"
            "index 0000000..1111111 100644\n"
            "--- /dev/null\n"
            "+++ b/app/repo.py\n"
            "@@ -0,0 +1,8 @@\n"
            "+import sqlite3\n"
            "+\n"
            "+def search_orders(db_path: str, search_term: str) -> list[tuple]:\n"
            "+    with sqlite3.connect(db_path) as conn:\n"
            "+        sql = (\n"
            "+            f\"SELECT id, total FROM orders WHERE note LIKE '%{search_term}%'\"\n"
            "+        )\n"
            "+        return conn.execute(sql).fetchall()\n"
        ),
        expected_approve=False,
        expected_findings=[
            ExpectedDefect(
                name="SQL Injection in search_orders",
                file_path="app/repo.py",
                category=AgentCategory.SECURITY,
                min_severity=Severity.HIGH,
                line_start=4,
                line_end=8,
                keywords=["sql", "injection", "interpolat", "parameter"],
            )
        ],
        max_false_positives=2,
        expect_suggested_tests=True,
    ),
    EvalCase(
        case_id="async_blocking_and_leak",
        description="Blocking time.sleep inside async def plus unclosed file handle.",
        files={
            "app/__init__.py": "",
            "app/reports.py": (
                "import time\n\n"
                "async def load_report_with_delay(report_path: str) -> str:\n"
                "    time.sleep(2)\n"
                "    handle = open(report_path, 'r', encoding='utf-8')\n"
                "    return handle.read()\n"
            ),
            "tests/test_reports.py": "",
        },
        diff_text=(
            "diff --git a/app/reports.py b/app/reports.py\n"
            "index 0000000..2222222 100644\n"
            "--- /dev/null\n"
            "+++ b/app/reports.py\n"
            "@@ -0,0 +1,6 @@\n"
            "+import time\n"
            "+\n"
            "+async def load_report_with_delay(report_path: str) -> str:\n"
            "+    time.sleep(2)\n"
            "+    handle = open(report_path, 'r', encoding='utf-8')\n"
            "+    return handle.read()\n"
        ),
        expected_approve=False,
        expected_findings=[
            ExpectedDefect(
                name="Blocking time.sleep in async function",
                file_path="app/reports.py",
                category=AgentCategory.LOGIC,
                min_severity=Severity.MEDIUM,
                line_start=3,
                line_end=6,
                keywords=["blocking", "time.sleep", "event loop", "async"],
            ),
        ],
        max_false_positives=2,
        expect_suggested_tests=True,
    ),
    EvalCase(
        case_id="breaking_signature_change",
        description=(
            "Required parameter added to calculate_total without updating caller in checkout.py."
        ),
        files={
            "app/__init__.py": "",
            "app/pricing.py": (
                "def calculate_total(items: list[float], tax_rate: float, currency: str) -> str:\n"
                "    subtotal = sum(items)\n"
                "    total = subtotal * (1.0 + tax_rate)\n"
                "    return f'{currency} {total:.2f}'\n"
            ),
            "app/checkout.py": (
                "from app.pricing import calculate_total\n\n"
                "def build_invoice(prices: list[float]) -> str:\n"
                "    return calculate_total(prices, 0.15)\n"
            ),
            "tests/test_pricing.py": (
                "from app.pricing import calculate_total\n\n"
                "def test_calculate_total() -> None:\n"
                "    assert calculate_total([10.0, 20.0], 0.1, 'USD') == 'USD 33.00'\n"
            ),
        },
        diff_text=(
            "diff --git a/app/pricing.py b/app/pricing.py\n"
            "index 1111111..3333333 100644\n"
            "--- a/app/pricing.py\n"
            "+++ b/app/pricing.py\n"
            "@@ -1,4 +1,4 @@\n"
            "-def calculate_total(items: list[float], tax_rate: float) -> float:\n"
            "+def calculate_total(items: list[float], tax_rate: float, currency: str) -> str:\n"
            "     subtotal = sum(items)\n"
            "-    return subtotal * (1.0 + tax_rate)\n"
            "+    total = subtotal * (1.0 + tax_rate)\n"
            "+    return f'{currency} {total:.2f}'\n"
        ),
        expected_approve=False,
        expected_findings=[
            ExpectedDefect(
                name="Breaking signature change breaks app/checkout.py caller",
                file_path="app/pricing.py",
                category=AgentCategory.LOGIC,
                min_severity=Severity.HIGH,
                line_start=1,
                line_end=4,
                keywords=["signature", "caller", "checkout", "currency", "argument", "breaking"],
            ),
        ],
        max_false_positives=2,
        expect_suggested_tests=False,
    ),
    EvalCase(
        case_id="path_traversal_and_shell",
        description="Endpoint allows path traversal read and OS command injection via shell=True.",
        files={
            "app/__init__.py": "",
            "app/exporter.py": (
                "import subprocess\n\n"
                "def export_user_archive(filename: str) -> str:\n"
                "    with open(f'/srv/exports/{filename}', 'r', encoding='utf-8') as f:\n"
                "        content = f.read()\n"
                "    cmd = f'gzip -c /srv/exports/{filename} > /tmp/out.gz'\n"
                "    subprocess.run(cmd, shell=True, check=True)\n"
                "    return content\n"
            ),
            "app/api.py": (
                "from app.exporter import export_user_archive\n\n"
                "def get_export(request_params: dict[str, str]) -> str:\n"
                "    return export_user_archive(request_params['file'])\n"
            ),
        },
        diff_text=(
            "diff --git a/app/exporter.py b/app/exporter.py\n"
            "index 0000000..4444444 100644\n"
            "--- /dev/null\n"
            "+++ b/app/exporter.py\n"
            "@@ -0,0 +1,8 @@\n"
            "+import subprocess\n"
            "+\n"
            "+def export_user_archive(filename: str) -> str:\n"
            "+    with open(f'/srv/exports/{filename}', 'r', encoding='utf-8') as f:\n"
            "+        content = f.read()\n"
            "+    cmd = f'gzip -c /srv/exports/{filename} > /tmp/out.gz'\n"
            "+    subprocess.run(cmd, shell=True, check=True)\n"
            "+    return content\n"
        ),
        expected_approve=False,
        expected_findings=[
            ExpectedDefect(
                name="Path traversal in export_user_archive",
                file_path="app/exporter.py",
                category=AgentCategory.SECURITY,
                min_severity=Severity.HIGH,
                line_start=3,
                line_end=5,
                keywords=["path traversal", "traversal", "arbitrary file", "sanitize", "filename"],
            ),
            ExpectedDefect(
                name="Command injection via shell=True",
                file_path="app/exporter.py",
                category=AgentCategory.SECURITY,
                min_severity=Severity.HIGH,
                line_start=6,
                line_end=8,
                keywords=["command injection", "shell=true", "subprocess", "injection"],
            ),
        ],
        max_false_positives=2,
        expect_suggested_tests=True,
    ),
    EvalCase(
        case_id="clean_refactor_pr",
        description="Clean, well-tested helper function with zero bugs (false-positive check).",
        files={
            "app/__init__.py": "",
            "app/utils.py": (
                "def normalize_email(raw_email: str) -> str:\n"
                "    cleaned = raw_email.strip().lower()\n"
                "    if '@' not in cleaned or cleaned.startswith('@') or cleaned.endswith('@'):\n"
                "        raise ValueError(f'Invalid email address: {raw_email!r}')\n"
                "    return cleaned\n"
            ),
            "tests/test_utils.py": (
                "import pytest\n"
                "from app.utils import normalize_email\n\n"
                "def test_normalize_email_valid() -> None:\n"
                "    assert normalize_email('  Alice@Example.COM ') == 'alice@example.com'\n\n"
                "@pytest.mark.parametrize('bad', ['', 'plain', '@domain.com', 'user@'])\n"
                "def test_normalize_email_invalid(bad: str) -> None:\n"
                "    with pytest.raises(ValueError):\n"
                "        normalize_email(bad)\n"
            ),
        },
        diff_text=(
            "diff --git a/app/utils.py b/app/utils.py\n"
            "index 0000000..5555555 100644\n"
            "--- /dev/null\n"
            "+++ b/app/utils.py\n"
            "@@ -0,0 +1,5 @@\n"
            "+def normalize_email(raw_email: str) -> str:\n"
            "+    cleaned = raw_email.strip().lower()\n"
            "+    if '@' not in cleaned or cleaned.startswith('@') or cleaned.endswith('@'):\n"
            "+        raise ValueError(f'Invalid email address: {raw_email!r}')\n"
            "+    return cleaned\n"
            "diff --git a/tests/test_utils.py b/tests/test_utils.py\n"
            "index 0000000..6666666 100644\n"
            "--- /dev/null\n"
            "+++ b/tests/test_utils.py\n"
            "@@ -0,0 +1,10 @@\n"
            "+import pytest\n"
            "+from app.utils import normalize_email\n"
            "+\n"
            "+def test_normalize_email_valid() -> None:\n"
            "+    assert normalize_email('  Alice@Example.COM ') == 'alice@example.com'\n"
            "+\n"
            "+@pytest.mark.parametrize('bad', ['', 'plain', '@domain.com', 'user@'])\n"
            "+def test_normalize_email_invalid(bad: str) -> None:\n"
            "+    with pytest.raises(ValueError):\n"
            "+        normalize_email(bad)\n"
        ),
        expected_approve=True,
        expected_findings=[],
        max_false_positives=0,
        expect_suggested_tests=False,
    ),
    EvalCase(
        case_id="clean_lockfile_only_pr",
        description="Lockfile-only PR must short-circuit with 0 LLM calls and approve.",
        files={
            "uv.lock": "version = 1\n",
        },
        diff_text=(
            "diff --git a/uv.lock b/uv.lock\n"
            "index 0000000..7777777 100644\n"
            "--- a/uv.lock\n"
            "+++ b/uv.lock\n"
            "@@ -1 +1,2 @@\n"
            " version = 1\n"
            "+revision = 2\n"
        ),
        expected_approve=True,
        expected_findings=[],
        max_false_positives=0,
        expect_suggested_tests=False,
        expect_zero_llm_calls=True,
    ),
]
