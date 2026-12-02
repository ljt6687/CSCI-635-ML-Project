"""Squirrel detection experiment support and common evaluation tools."""
from pathlib import Path


def main() -> None:
    root = next((p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / "pyproject.toml").is_file()), None)
    print("Squirrel detection and species classification")
    print("Experiments: code/notebooks/; tests: python code/run_tests.py")
    print("Examiner guide: resources/docs/examiner_guide.md")
    if root:
        print(f"Repository: {root}")
