"""Results table of the frozen v1 rule, without duplicated rows (val and test).

Rows: accept all (B1 = B3), B2, critic accepted, critic escalated, random selection at the same coverage
(1000 draws), oracle selection at the same coverage. Computed from results/v1/*_per_image.csv only:
the model is not run and the v1 rule (tau) is unchanged.
Output: results/v1_table.json   Usage: python -m scripts.v1_table
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.selective import (FAIL_DICE, bootstrap_group, group_stats, oracle_selection,
                                random_selection_stats)

V1 = Path("results/v1")


def _ci_mean(x, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = [np.nanmean(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def table_for(df: pd.DataFrame, tau: float) -> dict:
    d = df[df["attempt"] == 0].reset_index(drop=True)
    dice, iou, hd, risk = (d[c].to_numpy(float) for c in ("dice", "iou", "hd95", "risk_v1"))
    n = len(d)
    acc = risk < tau
    k = int(acc.sum())
    rows = []
    allm = np.ones(n, bool)
    s = group_stats(dice, iou, hd, allm)
    rows.append({"row": "Accept all (B1 = B3)", **s, "coverage": 1.0, "dice_ci95": _ci_mean(dice)})
    b2 = d[["b2_dice", "b2_iou", "b2_hd95"]].to_numpy(float)
    s = group_stats(b2[:, 0], b2[:, 1], b2[:, 2], allm)
    rows.append({"row": "B2 fixed preprocessing + U-Net", **s, "coverage": 1.0, "dice_ci95": _ci_mean(b2[:, 0])})
    for side, m in (("accepted", acc), ("escalated", ~acc)):
        s = group_stats(dice, iou, hd, m)
        rows.append({"row": f"Critic (B4), {side}", **s, "coverage": float(m.mean()),
                     **bootstrap_group(dice, iou, hd, risk, tau, side)})
    r = random_selection_stats(dice, iou, hd, k)
    rows.append({"row": "Random selection, same coverage", **r, "coverage": k / n})
    s = group_stats(dice, iou, hd, oracle_selection(dice, k))
    rows.append({"row": "Oracle selection, same coverage", **s, "coverage": k / n})
    return {"n_images": n, "tau": tau, "n_failures": int((dice < FAIL_DICE).sum()), "rows": rows}


def main():
    cfg = json.loads((V1 / "critic_config_v1.json").read_text())
    out = {"rule": "v1 (single threshold, frozen)", "tau": cfg["tau_risk"], "failure_definition": f"Dice < {FAIL_DICE}",
           "note": "B3 (agents without critic) produces exactly the B1 masks: the 'base' strategy is the plain "
                   "U-Net pass, so they share one row.",
           "val": table_for(pd.read_csv(V1 / "val_per_image.csv"), cfg["tau_risk"]),
           "test": table_for(pd.read_csv(V1 / "test_per_image.csv"), cfg["tau_risk"])}
    Path("results/v1_table.json").write_text(json.dumps(out, indent=2))
    for split in ("val", "test"):
        print(split, [(r["row"], r["n"], round(r["dice"], 3)) for r in out[split]["rows"]])


if __name__ == "__main__":
    main()
