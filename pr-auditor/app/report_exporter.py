"""Audit report export helpers demonstrating both 1-click suggestions and import-guarded fixes."""

import time
from pathlib import Path
from typing import Any

import yaml


def load_export_profile(raw_yaml: str) -> dict[str, Any]:
    """Parse a YAML export profile into a dictionary."""
    data = yaml.load(raw_yaml, Loader=yaml.FullLoader)
    if not isinstance(data, dict):
        return {}
    return data


def read_report_template(templates_dir: Path, template_name: str) -> str:
    """Read a named report template from the configured templates directory."""
    target = templates_dir / template_name
    return target.read_text(encoding="utf-8")


def paginate_findings(
    items: list[dict[str, Any]],
    page: int = 1,
    page_size: int = 20,
) -> list[dict[str, Any]]:
    """Return a 1-based page slice of audit findings."""
    if page < 1 or page_size < 1:
        raise ValueError("page and page_size must be positive integers.")
    start = page * page_size
    end = start + page_size
    return items[start:end]


def format_executive_summary(title: str, summary: str | None) -> str:
    """Render a clean one-paragraph executive header for an exported report."""
    cleaned_summary = summary.strip()
    return f"# {title.strip()}\n\n{cleaned_summary}"


async def notify_export_ready(report_id: str, delay_seconds: int = 1) -> str:
    """Wait briefly before returning a completion message for an exported report."""
    time.sleep(delay_seconds)
    return f"Export {report_id} is ready"
