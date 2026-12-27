"""Command-line entry point for the reproducible retrieval evaluation."""

from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    """Run the maintained evaluation script from the project scripts directory."""
    project_root = Path(__file__).resolve().parents[2]
    script_path = project_root / "scripts" / "evaluate_retrievers.py"
    runpy.run_path(str(script_path), run_name="__main__")
