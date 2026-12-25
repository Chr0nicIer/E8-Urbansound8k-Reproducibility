"""Access to the pinned authors' code without modifying it."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensure_original_on_path() -> None:
    path = str(ROOT / "original")
    if path not in sys.path:
        sys.path.insert(0, path)


def parse_us8k_report_entries(text: str) -> list[tuple[int, float, str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    entries = []
    for index, line in enumerate(lines[:-1]):
        if line.startswith("US8K fold :"):
            fold = int(line.split(":")[-1])
            scores = ast.literal_eval(lines[index + 1])
            if not isinstance(scores, (list, tuple)) or not scores:
                raise ValueError(f"Invalid US8K report scores: {scores}")
            entries.append((fold, float(scores[0]), f"{line}\n{lines[index + 1]}\n"))
    return entries
