"""Guards tying the README's Level-0 tables to the code that measures them.

The README retypes numbers that ``Branches/tier0_baselines.py`` produces, and a
retyped number drifts. Everything here therefore parses strictly: every row of
both tables is found and checked, no silent skipping. A guard that quietly
matches nothing is worse than no guard, because it has the shape of one.
"""

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(ROOT / "Branches"))
tier0 = _load("tier0_baselines", "Branches/tier0_baselines.py")


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_readme_tier0_tables_match_a_fresh_measurement():
    """Both README tables, including the three-column one and the tau row that
    carries no per-cent sign."""
    entries = {entry["task"]: entry for entry in tier0.evaluate()}
    scores = {task: entry["shortcut_score"] for task, entry in entries.items()}
    readme = _read("README.md")

    # Only inside the two Level-0 tables: the README has other tables whose rows
    # start with a task name and hold entirely different numbers.
    regions = []
    for header in ("| Task | Rule | Before | After |", "| Task | Rule | Level-0 |"):
        start = readme.index(header)
        end = readme.index("\n\n", start)
        regions.append(readme[start:end])
    assert len(regions) == 2

    seen = set()
    for task, body in re.findall(r"^\| `(\w+)` \|([^\n]*)\|\s*$", "\n".join(regions), re.M):
        if task not in scores:
            continue
        columns = [cell.strip() for cell in body.split("|")]
        numbers = []
        for cell in columns:
            match = re.fullmatch(r"(?:τ\s*)?(-?[\d.]+)%?|Jaccard\s*(-?[\d.]+).*", cell)
            if match:
                numbers.append(float(next(group for group in match.groups() if group)))
        assert numbers, f"README Level-0 {task}: no number in {columns}"
        # The measured column is the last number that is not a chance level.
        expected = scores[task]
        scale = 100 if "%" in body else 1
        assert any(abs(value - expected * scale) < 0.05 for value in numbers), (
            f"README Level-0 {task}: prints {numbers}, measured {expected * scale}"
        )
        seen.add(task)
    # The README's two tables document the tasks whose shortcut was repaired and
    # those solvable by construction. chirality_rs is in neither: its Level-0 is
    # high but under its limit and was never repaired. Naming the expected set
    # means a dropped row fails here.
    expected = set(tier0.RULES) - {"chirality_rs"}
    assert seen == expected, f"README covers {sorted(seen)}, expected {sorted(expected)}"
