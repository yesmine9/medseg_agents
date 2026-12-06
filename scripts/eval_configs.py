"""Compare B1 / B2 / B3 / B4 on the VALIDATION split (definitions in src/eval/compare.py).

Input: the cache of `python -m scripts.collect_val` and the frozen `configs/critic.json`.
Outputs: results/val_configs.json, results/val_configs.md
Note: tau was chosen on this same split, so the B4 'accepted only' row is optimistic here;
the unbiased number comes from scripts/eval_test.py.
Usage: python -m scripts.eval_configs
"""
import json

import numpy as np
import pandas as pd

from src.agents.critic import load_critic_cfg
from src.eval.compare import markdown_table, per_image, summarize


def main():
    cfg = load_critic_cfg()
    att, img = pd.read_csv("reports/val_attempts.csv"), pd.read_csv("reports/val_images.csv")
    b1_eq = bool(img["b1_equals_attempt0"].all())
    if not b1_eq:
        raise SystemExit("B1 masks differ from attempt-0 masks: the 'base' strategy is not the U-Net alone.")
    tables = per_image(att, img, cfg)
    summary = summarize(tables)
    md = markdown_table(summary, "val")
    res = {"split": "val", "n_images": len(tables["B1"]), "b1_masks_equal_attempt0": b1_eq,
           "critic": {"risk_model": cfg["risk_model"], "tau_risk": cfg["tau_risk"],
                      "max_retries": cfg["max_retries"]},
           "note": "tau was selected on val: B4 accepted-only numbers are in-sample (optimistic).",
           "configs": summary,
           "paired_dice_diff_vs_B1": {k: float(np.nanmean(tables[k]["dice"].to_numpy() - tables["B1"]["dice"]
                                                          .to_numpy())) for k in ("B2", "B3", "B4")}}
    json.dump(res, open("results/val_configs.json", "w"), indent=2)
    open("results/val_configs.md", "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
