"""Selective-prediction metrics of the frozen critic and its competitors, from results/v1 per-image tables.

  --split val   -> results/selective_val.json, docs/figures/selective_val_curves.png   (used to decide)
  --split test  -> results/v1_1/selective_test.json, docs/figures/selective_test_curves.png
                   (report only; requires --confirmed-v1-1 because results/v1_1 is written only after the
                    v1.1 rule has been confirmed, see docs/protocol.md)
Nothing is fitted on the test split; the frozen v1 risk is the one stored in the per-image table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.critic import hand_risk
from src.eval.selective import aurc_summary, bootstrap, pct_ci, risk_coverage, selective_report

V1 = Path("results/v1")


def competitors(d: pd.DataFrame, cfg: dict) -> dict:
    """Risk scores, higher = less trusted. Ground truth is not used."""
    return {"frozen critic (unc_ratio)": d["risk_v1"].to_numpy(float),
            "uncertain_ratio": d["uncertain_ratio"].to_numpy(float),
            "entropy_fg": d["entropy_fg"].to_numpy(float),
            "std_mean_fg": d["std_mean_fg"].to_numpy(float),
            "flip inconsistency (1 - flip Dice)": 1.0 - d["flip_dice"].to_numpy(float),
            "n_components": d["n_components"].to_numpy(float),
            "hand-set risk (week 3)": np.array([hand_risk(r, cfg) for r in d.to_dict("records")])}


def run(split: str, n_boot: int = 2000) -> dict:
    cfg = json.loads((V1 / "critic_config_v1.json").read_text())
    d = pd.read_csv(V1 / f"{split}_per_image.csv")
    d = d[d["attempt"] == 0].reset_index(drop=True)
    dice = d["dice"].to_numpy(float)
    sig = competitors(d, cfg)
    ref = sig["frozen critic (unc_ratio)"]
    idx = bootstrap(lambda i: i, len(d), n_boot)
    out = {"split": split, "n_images": len(d), "loss": "1 - Dice", "signals": {}}
    for name, s in sig.items():
        rep = selective_report(s, dice, n_boot=n_boot)
        diff = [aurc_summary(s[i], dice[i])["aurc"] - aurc_summary(ref[i], dice[i])["aurc"] for i in idx]
        rep["aurc_minus_frozen"] = {"value": rep["aurc"]["aurc"]["value"] - aurc_summary(ref, dice)["aurc"],
                                    "ci95": pct_ci(diff)}
        out["signals"][name] = rep
    return out, sig, dice


def figure(sig, dice, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.calibrate_critic import _style
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7a5af5"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for (name, s), c in zip(sig.items(), cols):
        cov, r = risk_coverage(s, dice)
        ax.plot(cov * 100, r, color=c, lw=2.4 if name.startswith("frozen") else 1.3, label=name)
    cov, r = risk_coverage(-dice, dice)
    ax.plot(cov * 100, r, color="#8a8a8a", ls="--", lw=1.5, label="oracle")
    ax.axhline(np.mean(1 - dice), color="#8a8a8a", ls=":", lw=1, label="random")
    ax.set_xlabel("Coverage (% of images accepted)"); ax.set_ylabel("Selective risk = mean (1 - Dice) of accepted")
    ax.set_title(f"Risk-coverage curves ({split}, n={len(dice)}); lower is better", fontsize=10)
    ax.set_xlim(0, 100); ax.set_ylim(bottom=0); _style(ax); ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(f"docs/figures/selective_{split}_curves.png", dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--confirmed-v1-1", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.confirmed_v1_1:
        raise SystemExit("test metrics go to results/v1_1/, written only after the v1.1 rule is confirmed.")
    out, sig, dice = run(a.split)
    path = Path("results/selective_val.json") if a.split == "val" else Path("results/v1_1/selective_test.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    figure(sig, dice, a.split)
    print(f"{'signal':<38}{'AURC':>8}{'norm.gain':>10}{'AUROC<.7':>10}  minus frozen [CI]")
    for k, r in out["signals"].items():
        m = r["aurc_minus_frozen"]
        print(f"{k:<38}{r['aurc']['aurc']['value']:8.4f}{r['aurc']['normalized_gain']['value']:10.3f}"
              f"{r['auroc']['dice<0.7']['value']:10.3f}  {m['value']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]")
    print("frozen operating points:")
    for op in out["signals"]["frozen critic (unc_ratio)"]["operating_points"]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in op.items() if not k.endswith("ci95")})


if __name__ == "__main__":
    main()
