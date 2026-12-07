"""Sample module demonstrating fixes applied after Autonomous PR Auditor review."""

import asyncio
import os
import sqlite3
import subprocess
from contextlib import closing


def get_internal_api_secret() -> str | None:
    """Read the internal API secret from the environment rather than hardcoding it."""
    return os.environ.get("INTERNAL_API_SECRET")


def lookup_user(db_path: str, username: str) -> tuple[int, str] | None:
    """Fetch a user row by username using parameterized SQL and proper connection cleanup."""
    with closing(sqlite3.connect(db_path)) as conn, closing(conn.cursor()) as cursor:
        cursor.execute(
            "SELECT id, email FROM users WHERE username = ?",
            (username,),
        )
        return cursor.fetchone()


def run_diagnostics(host: str) -> str:
    """Run a single ping diagnostic safely without shell interpolation."""
    cleaned_host = host.strip()
    if not cleaned_host or cleaned_host.startswith("-"):
        raise ValueError(f"Invalid host value: {host!r}")
    return subprocess.check_output(
        ["ping", "-c", "1", "--", cleaned_host],
        text=True,
        timeout=10,
    )


async def sync_account_email(db_path: str, username: str) -> str | None:
    """Fetch a user's normalized email asynchronously without blocking the event loop."""
    await asyncio.sleep(2)
    row = await asyncio.to_thread(lookup_user, db_path, username)
    return row[1].lower() if row and row[1] else None
