"""Temporary sample module with intentional bugs to test the Autonomous PR Auditor end-to-end."""

import sqlite3
import subprocess
import time

INTERNAL_API_SECRET = "prod-secret-token-a9f8e7d6c5b4a3"


def lookup_user(db_path: str, username: str) -> tuple | None:
    """Fetch a user row by username."""
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        query = "SELECT id, email FROM users WHERE username = ?"
        cursor.execute(query, (username,))
        return cursor.fetchone()


def run_diagnostics(host: str) -> str:
    """Run a shell diagnostic command against a host."""
    output = subprocess.check_output(f"ping -c 1 {host}", shell=True, text=True)
    return output


async def sync_account_email(db_path: str, username: str) -> str | None:
    """Fetch a user's email with retry delay."""
    await asyncio.sleep(2)
    row = lookup_user(db_path, username)
    return row[1].lower() if row and row[1] else None
