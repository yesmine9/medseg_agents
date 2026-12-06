"""Results tables: generator from a demo JSON, random / oracle selection (no data, no torch)."""
import json
from pathlib import Path

import numpy as np

from scripts.make_readme_tables import fill, main_table
from src.eval.selective import group_stats, oracle_selection, random_selection_stats

DEMO = json.loads(Path("tests/data/demo_v1_table.json").read_text())


def test_main_table_rows_and_sentence():
    md = main_table(DEMO, "test")
    lines = [l for l in md.splitlines() if l.startswith("| ")]
    assert len(lines) == 1 + 6                                   # header + 6 rows, no B3/B4 duplicate
    assert "| **Critic (B4), accepted** | 6 | 60% | 0.900 [0.880, 0.920] |" in md
    assert "| Oracle selection, same coverage | 6 | 60% | 0.950 |" in md
    assert "does not change the mean Dice" in md and "B3 equals B1" in md
    assert "B3 (agents" not in md.split("\n")[2]


def test_fill_replaces_only_marked_section():
    text = "a\n<!-- BEGIN:x -->\nold\n<!-- END:x -->\nb <!-- BEGIN:y -->\n<!-- END:y -->"
    out = fill(text, {"x": "new\n"})
    assert "new" in out and "old" not in out and out.startswith("a\n") and "BEGIN:y" in out


def test_oracle_and_random_selection():
    dice = np.array([0.9, 0.2, 0.8, 0.5, 0.95, 0.7])
    iou, hd = dice - 0.1, np.full(6, 10.0)
    m = oracle_selection(dice, 3)
    assert set(np.where(m)[0]) == {0, 2, 4}
    r = random_selection_stats(dice, iou, hd, 3, n_draws=500, seed=0)
    assert abs(r["dice"] - dice.mean()) < 0.02 and r["dice_ci95"][0] < r["dice"] < r["dice_ci95"][1]
    s = group_stats(dice, iou, hd, m)
    assert s["n"] == 3 and s["failure_rate"] == 0.0


def test_readme_is_up_to_date():
    from scripts.make_readme_tables import main
    main(["--check"])
