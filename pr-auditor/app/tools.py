"""Read-only local codebase context tools and OpenAI-compatible ToolRegistry."""

import asyncio
import fnmatch
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from app.config import get_settings
from app.schemas import ToolCallResult

MAX_READ_LINES = 150
MAX_SEARCH_MATCHES_PER_FILE = 30
MAX_OUTPUT_CHARS = 16_000
SUBPROCESS_TIMEOUT_SECONDS = 15.0
SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache"})

ToolCallable = Callable[..., Awaitable[str]]


def _get_repo_root(repo_root: Path | None = None) -> Path:
    """Resolve the repository root directory."""
    if repo_root is not None:
        return repo_root.expanduser().resolve()
    return get_settings().resolved_repo_root


def _resolve_safe_path(file_path: str, repo_root: Path) -> Path:
    """Resolve a relative file path strictly within repo_root.

    Raises ValueError on empty input, null bytes, absolute paths, home-relative paths,
    or any path/symlink that resolves outside repo_root.
    """
    if not file_path or not file_path.strip():
        raise ValueError("file_path must be a non-empty relative path.")
    if "\x00" in file_path:
        raise ValueError("file_path must not contain null bytes.")

    raw_path = Path(file_path)
    if raw_path.is_absolute() or file_path.startswith("~"):
        raise ValueError(f"Absolute or home-relative path rejected: {file_path!r}")

    base = repo_root.expanduser().resolve()
    candidate = (base / raw_path).resolve()

    if not candidate.is_relative_to(base):
        raise ValueError(
            f"Path traversal detected: {file_path!r} resolves outside REPO_ROOT ({base})."
        )
    return candidate


def _validate_file_glob(file_glob: str, repo_root: Path) -> str:
    """Validate a ripgrep file glob so it cannot traverse outside repo_root or inject flags."""
    if "\x00" in file_glob:
        raise ValueError("file_glob must not contain null bytes.")

    cleaned = file_glob.strip()
    if not cleaned:
        raise ValueError("file_glob must not be empty whitespace.")

    if cleaned.startswith("-"):
        raise ValueError(f"Invalid file_glob starting with option prefix '-': {file_glob!r}")

    normalized = cleaned.replace("\\", "/")
    if (
        normalized.startswith("/")
        or normalized.startswith("~")
        or re.match(r"^[A-Za-z]:", normalized)
    ):
        raise ValueError(f"Absolute or home-relative file_glob rejected: {file_glob!r}")

    posix_parts = PurePosixPath(normalized).parts
    if ".." in posix_parts:
        raise ValueError(f"Path traversal detected in file_glob: {file_glob!r}")

    # Verify any static directory prefix before wildcards resolves inside repo_root.
    static_parts: list[str] = []
    for part in posix_parts:
        if any(ch in part for ch in "*?[{"):
            break
        static_parts.append(part)
    if static_parts:
        static_prefix = "/".join(static_parts)
        _resolve_safe_path(static_prefix, repo_root)

    return cleaned


def _truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Bound tool output size to protect LLM context windows."""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n... [output truncated at {max_chars} chars]"


def _python_fallback_search(
    query: str,
    repo_root: Path,
    file_glob: str | None = None,
) -> str:
    """Safe pure-Python fallback when ripgrep (`rg`) is unavailable on PATH."""
    try:
        pattern = re.compile(query)
    except re.error:
        pattern = re.compile(re.escape(query))

    matches: list[str] = []
    total_cap = 200

    for current_dir, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        dir_path = Path(current_dir)

        for filename in sorted(filenames):
            full_path = dir_path / filename
            try:
                resolved = full_path.resolve()
                if not resolved.is_relative_to(repo_root) or not resolved.is_file():
                    continue
                rel_posix = resolved.relative_to(repo_root).as_posix()
            except OSError:
                continue

            if file_glob and not (
                fnmatch.fnmatch(rel_posix, file_glob) or fnmatch.fnmatch(filename, file_glob)
            ):
                continue

            try:
                with resolved.open("r", encoding="utf-8", errors="strict") as handle:
                    file_hits = 0
                    for line_no, line in enumerate(handle, start=1):
                        if pattern.search(line):
                            matches.append(f"{rel_posix}:{line_no}:{line.rstrip()}")
                            file_hits += 1
                            if file_hits >= MAX_SEARCH_MATCHES_PER_FILE:
                                break
                            if len(matches) >= total_cap:
                                return _truncate_output("\n".join(matches))
            except (UnicodeDecodeError, OSError):
                continue

    if not matches:
        return "No matches found."
    return _truncate_output("\n".join(matches))


async def search_symbol(
    query: str,
    file_glob: str | None = None,
    *,
    repo_root: Path | None = None,
) -> str:
    """Search for a symbol, function, class, or pattern inside REPO_ROOT using ripgrep.

    Runs `rg -n --max-count 30` inside REPO_ROOT (falling back to a bounded pure-Python
    search only if `rg` is not installed). Rejects any path traversal outside REPO_ROOT.
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if "\x00" in query:
        raise ValueError("query must not contain null bytes.")

    base = _get_repo_root(repo_root)
    validated_glob: str | None = None
    if file_glob is not None:
        validated_glob = _validate_file_glob(file_glob, base)

    rg_bin = shutil.which("rg")
    if rg_bin is None:
        return await asyncio.to_thread(_python_fallback_search, query, base, validated_glob)

    cmd: list[str] = [
        rg_bin,
        "-n",
        "--no-heading",
        "--color",
        "never",
        "--max-count",
        str(MAX_SEARCH_MATCHES_PER_FILE),
    ]
    if validated_glob is not None:
        cmd.extend(["--glob", validated_glob])
    cmd.extend(["--", query, "."])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(base),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return "Search timed out after 15 seconds."

    stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

    if proc.returncode == 0:
        return _truncate_output(stdout)
    if proc.returncode == 1:
        return "No matches found."
    return f"ripgrep error (exit {proc.returncode}): {stderr or stdout}"


def _read_lines_sync(target: Path, start_line: int, end_line: int) -> str:
    """Read and format a clamped line window from a validated file path."""
    if not target.exists():
        raise FileNotFoundError(f"File not found: {target.name}")
    if not target.is_file():
        raise ValueError(f"Target path is not a regular file: {target.name}")

    clamped_end = min(end_line, start_line + MAX_READ_LINES - 1)
    was_clamped = clamped_end < end_line

    output_lines: list[str] = []
    total_lines = 0
    with target.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, start=1):
            total_lines = line_no
            if line_no < start_line:
                continue
            if line_no > clamped_end:
                break
            output_lines.append(f"{line_no}: {line.rstrip()}")

    if not output_lines:
        return f"No lines in range {start_line}-{clamped_end} (file has {total_lines} lines)."

    result = "\n".join(output_lines)
    if was_clamped:
        result += (
            f"\n... [window clamped to {MAX_READ_LINES} lines: "
            f"showing {start_line}-{clamped_end} of requested {start_line}-{end_line}]"
        )
    return _truncate_output(result)


async def read_file_lines(
    file_path: str,
    start_line: int,
    end_line: int,
    *,
    repo_root: Path | None = None,
) -> str:
    """Read a bounded window of lines (max 150) from a file strictly inside REPO_ROOT."""
    if start_line < 1:
        raise ValueError(f"start_line must be >= 1, got {start_line}.")
    if end_line < start_line:
        raise ValueError(
            f"end_line ({end_line}) must be greater than or equal to start_line ({start_line})."
        )

    base = _get_repo_root(repo_root)
    target = _resolve_safe_path(file_path, base)
    return await asyncio.to_thread(_read_lines_sync, target, start_line, end_line)


async def git_blame_or_log(
    file_path: str,
    limit: int = 5,
    *,
    repo_root: Path | None = None,
) -> str:
    """Inspect recent git commit history for a file strictly inside REPO_ROOT."""
    base = _get_repo_root(repo_root)
    target = _resolve_safe_path(file_path, base)
    rel_path = target.relative_to(base).as_posix()
    bounded_limit = max(1, min(limit, 50))

    git_bin = shutil.which("git")
    if git_bin is None:
        return "git executable is not available in this environment."

    cmd = [git_bin, "log", "-n", str(bounded_limit), "--oneline", "--", rel_path]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(base),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return "git log timed out after 15 seconds."

    stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

    if proc.returncode != 0:
        return f"git log error (exit {proc.returncode}): {stderr or 'unknown error'}"
    return _truncate_output(stdout) if stdout else f"No git history found for {rel_path}."


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_symbol",
            "description": (
                "Search the local repository with ripgrep (max 30 hits/file) to find callers, "
                "definitions, usages, or references of functions, classes, or variables."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Symbol name or regex pattern to search for.",
                    },
                    "file_glob": {
                        "type": "string",
                        "description": (
                            "Optional relative glob filter (e.g. '*.py' or 'app/*.py'). "
                            "Must stay within REPO_ROOT."
                        ),
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_lines",
            "description": (
                "Read numbered lines from a file relative to REPO_ROOT (clamped to 150 lines "
                "per call) to inspect surrounding context, definitions, or existing tests."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path relative to REPO_ROOT (e.g. 'app/main.py').",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based inclusive starting line number.",
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "1-based inclusive ending line number (max 150-line window)."
                        ),
                    },
                },
                "required": ["file_path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_blame_or_log",
            "description": (
                "Fetch recent one-line git commit log entries for a file relative to REPO_ROOT "
                "to understand recent intent and historical context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path relative to REPO_ROOT.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 5,
                        "description": "Maximum number of recent commits to return (default 5).",
                    },
                },
                "required": ["file_path"],
                "additionalProperties": False,
            },
        },
    },
]


class ToolRegistry:
    """Registry mapping read-only codebase tools to async callables and JSON schemas."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = _get_repo_root(repo_root)
        self._tools: dict[str, ToolCallable] = {
            "search_symbol": partial(search_symbol, repo_root=self.repo_root),
            "read_file_lines": partial(read_file_lines, repo_root=self.repo_root),
            "git_blame_or_log": partial(git_blame_or_log, repo_root=self.repo_root),
        }

    @property
    def tool_names(self) -> list[str]:
        """Return registered tool names."""
        return list(self._tools.keys())

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        """Export OpenAI-compatible tool definitions."""
        return list(OPENAI_TOOL_SCHEMAS)

    def get_anthropic_schemas(self) -> list[dict[str, Any]]:
        """Export Anthropic Messages API tool definitions from the canonical schemas."""
        return [
            {
                "name": entry["function"]["name"],
                "description": entry["function"]["description"],
                "input_schema": entry["function"]["parameters"],
            }
            for entry in OPENAI_TOOL_SCHEMAS
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Invoke a registered tool directly by name, propagating validation errors."""
        func = self._tools.get(name)
        if func is None:
            raise KeyError(f"Unknown tool: {name!r}")
        return await func(**arguments)

    async def execute(
        self,
        tool_call_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolCallResult:
        """Execute a tool safely for LLM loops, returning errors as structured results."""
        try:
            output = await self.call_tool(name, arguments)
            return ToolCallResult(
                tool_call_id=tool_call_id,
                name=name,
                output=output,
                is_error=False,
            )
        except Exception as exc:
            return ToolCallResult(
                tool_call_id=tool_call_id,
                name=name,
                output=f"Tool execution error ({type(exc).__name__}): {exc}",
                is_error=True,
            )
