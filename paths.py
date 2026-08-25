"""Shared paths for vessel_crossing notebooks and scripts."""

from __future__ import annotations

from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"
SCRATCH = BASE / "_scratch"

OUTPUT.mkdir(exist_ok=True)
SCRATCH.mkdir(exist_ok=True)


def find_base(start: Path | None = None) -> Path:
    """Locate vessel_crossing root from cwd or a notebook directory."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "paths.py").is_file():
            return candidate
    raise RuntimeError(
        "Could not find vessel_crossing root (no paths.py in cwd or parents)."
    )


def bootstrap(start: Path | None = None) -> Path:
    """Add vessel_crossing root to sys.path; return BASE (for notebooks)."""
    import sys

    root = find_base(start)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
