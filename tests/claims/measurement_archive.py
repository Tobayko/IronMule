"""Follow the README to the historical comparison tables under test."""

from pathlib import Path


def study_history(root: Path) -> str:
    location = "docs/MEASUREMENT_HISTORY.md"
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert f"]({location})" in readme, "The public measurement history is no longer linked"
    log = (root / location).read_text(encoding="utf-8")
    assert "](../README.md#how-much-faster)" in log
    return log
