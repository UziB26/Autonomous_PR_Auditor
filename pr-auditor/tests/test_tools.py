"""Unit tests for read-only codebase tools and path traversal protections."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.tools import ToolRegistry, git_blame_or_log, read_file_lines, search_symbol


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET_VALUE\n", encoding="utf-8")

    app_dir = repo / "app"
    app_dir.mkdir()
    (app_dir / "service.py").write_text(
        "\n".join(f"line_{i} = {i}" for i in range(1, 221)) + "\n",
        encoding="utf-8",
    )
    (app_dir / "helper.py").write_text(
        "def verify_token(token: str) -> bool:\n    return bool(token)\n",
        encoding="utf-8",
    )

    # Symlink inside repo pointing to a file outside REPO_ROOT.
    (repo / "evil_link.txt").symlink_to(outside)
    return repo


async def test_read_file_lines_reads_and_clamps_to_150_lines(sample_repo: Path) -> None:
    output = await read_file_lines("app/service.py", 1, 200, repo_root=sample_repo)
    lines = output.splitlines()
    assert lines[0] == "1: line_1 = 1"
    assert "150: line_150 = 150" in output
    assert "151: line_151 = 151" not in output
    assert "clamped to 150 lines" in output


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside_secret.txt",
        "app/../../outside_secret.txt",
        "/etc/passwd",
        "~/secret.txt",
        "evil_link.txt",
        "",
        "app/service.py\x00.txt",
    ],
)
async def test_read_file_lines_rejects_path_traversal(
    sample_repo: Path,
    bad_path: str,
) -> None:
    with pytest.raises(ValueError):
        await read_file_lines(bad_path, 1, 10, repo_root=sample_repo)


@pytest.mark.parametrize(
    "bad_glob",
    [
        "../outside*",
        "app/../../secret*.txt",
        "/etc/*",
        "~/*.py",
        "--pre=evil",
        "evil_link.txt",
    ],
)
async def test_search_symbol_rejects_path_traversal_and_flag_injection(
    sample_repo: Path,
    bad_glob: str,
) -> None:
    with pytest.raises(ValueError):
        await search_symbol("verify_token", file_glob=bad_glob, repo_root=sample_repo)


async def test_search_symbol_finds_matches_within_repo_root(sample_repo: Path) -> None:
    result = await search_symbol("verify_token", file_glob="*.py", repo_root=sample_repo)
    assert "app/helper.py:1:def verify_token" in result


async def test_search_symbol_invokes_rg_with_max_count_30_when_available(
    sample_repo: Path,
) -> None:
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"app/helper.py:1:def verify_token\n", b""))

    with (
        patch("app.tools.shutil.which", return_value="/usr/bin/rg"),
        patch("app.tools.asyncio.create_subprocess_exec", return_value=fake_proc) as mock_exec,
    ):
        result = await search_symbol("verify_token", file_glob="*.py", repo_root=sample_repo)

    assert "app/helper.py:1:def verify_token" in result
    args = mock_exec.call_args.args
    assert args[0] == "/usr/bin/rg"
    assert "-n" in args
    assert "--max-count" in args
    assert "30" in args
    assert "--glob" in args
    assert "*.py" in args
    assert args[-3:] == ("--", "verify_token", ".")


async def test_git_blame_or_log_rejects_path_traversal(sample_repo: Path) -> None:
    with pytest.raises(ValueError):
        await git_blame_or_log("../outside_secret.txt", limit=5, repo_root=sample_repo)


async def test_tool_registry_schemas_and_safe_execution(sample_repo: Path) -> None:
    registry = ToolRegistry(repo_root=sample_repo)
    schemas = registry.get_openai_schemas()
    names = {entry["function"]["name"] for entry in schemas}
    assert names == {"search_symbol", "read_file_lines", "git_blame_or_log"}

    anthropic_schemas = registry.get_anthropic_schemas()
    assert {entry["name"] for entry in anthropic_schemas} == names
    assert all("input_schema" in entry for entry in anthropic_schemas)

    ok_result = await registry.execute(
        tool_call_id="call_1",
        name="read_file_lines",
        arguments={"file_path": "app/helper.py", "start_line": 1, "end_line": 2},
    )
    assert ok_result.is_error is False
    assert "1: def verify_token" in ok_result.output

    err_result = await registry.execute(
        tool_call_id="call_2",
        name="read_file_lines",
        arguments={"file_path": "../outside_secret.txt", "start_line": 1, "end_line": 5},
    )
    assert err_result.is_error is True
    assert "ValueError" in err_result.output
