"""Calibration of the critic risk on VALIDATION: Brier score and reliability curve.

Question: can the risk be read as a probability, P(Dice < 0.7)? The rule below was written before computing:
the risk is labelled "P(Dice < 0.7)" only if, OUT OF FOLD on validation (same 1-feature logistic model refitted in
repeated stratified 5-fold CV, as in scripts/calibrate_critic.py):
  1. the Brier skill score against the base rate has a bootstrap 95% CI entirely above 0;
  2. the calibration slope CI contains 1 and the calibration-in-the-large (mean risk - failure rate) CI contains 0;
  3. in each of 5 equal-count bins of the risk, the mean risk lies inside the Wilson 95% CI of the observed
     failure rate.
Otherwise the app and the docs call it a "risk score". The in-sample values of the frozen v1 risk (fitted on these
same images) are reported for reference only: they are optimistic by construction.
No test data is read.

Input:  results/v1/val_per_image.csv (attempt 0)
Output: results/val_calibration.json, docs/figures/val_reliability.png
Usage:  python -m scripts.calibration_val
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from scripts.calibrate_critic import B, FAIL_DICE, SEED, oof_scores  # noqa: E402
from scripts.zones_val import wilson  # noqa: E402
from src.agents.critic import load_critic_cfg  # noqa: E402

OUT = Path("results/val_calibration.json")
FIG = Path("docs/figures/val_reliability.png")
N_BINS = 5
PROB_LABEL, SCORE_LABEL = "P(Dice < 0.7)", "risk score"


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_slope_intercept(p, y) -> tuple:
    """Logistic recalibration y ~ a + b * logit(p): slope b (1 = ideal), and a."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=np.inf, max_iter=1000).fit(np.log(p / (1 - p))[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def reliability_bins(p, y, n_bins: int = N_BINS) -> list:
    """Equal-count bins of the risk: mean risk, observed failure rate and its Wilson 95% CI."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    order = np.argsort(p, kind="stable")
    rows = []
    for idx in np.array_split(order, n_bins):
        k, n = int(y[idx].sum()), len(idx)
        lo, hi = (max(v, 0.0) for v in wilson(k, n))
        mp = float(p[idx].mean())
        rows.append({"n": n, "risk_min": float(p[idx].min()), "risk_max": float(p[idx].max()),
                     "mean_risk": mp, "failures": k, "observed_rate": k / n, "observed_ci95_wilson": [lo, hi],
                     "mean_risk_inside_ci": bool(lo <= mp <= hi)})
    return rows


def summary(p, y, rng=None, n_boot: int = B) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    base = y.mean()
    b, b0 = brier(p, y), brier(np.full_like(p, base), y)
    slope, inter = calibration_slope_intercept(p, y)
    out = {"n": len(y), "failures": int(y.sum()), "brier": b, "brier_base_rate": b0, "brier_skill": 1 - b / b0,
           "mean_risk": float(p.mean()), "failure_rate": float(base), "citl": float(p.mean() - base),
           "calibration_slope": slope, "calibration_intercept": inter,
           "ece": float(sum(r["n"] * abs(r["mean_risk"] - r["observed_rate"]) for r in reliability_bins(p, y))
                        / len(y)),
           "bins": reliability_bins(p, y)}
    if rng is not None:
        bss, sl, citl = [], [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if not 0 < y[i].sum() < len(y):
                continue
            bss.append(1 - brier(p[i], y[i]) / brier(np.full(len(i), y[i].mean()), y[i]))
            sl.append(calibration_slope_intercept(p[i], y[i])[0])
            citl.append(p[i].mean() - y[i].mean())
        pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        out.update({"brier_skill_ci95": pct(bss), "calibration_slope_ci95": pct(sl), "citl_ci95": pct(citl)})
    return out


def decide_label(oof: dict) -> dict:
    checks = {"brier_skill_ci_above_0": oof["brier_skill_ci95"][0] > 0,
              "slope_ci_contains_1": oof["calibration_slope_ci95"][0] <= 1 <= oof["calibration_slope_ci95"][1],
              "citl_ci_contains_0": oof["citl_ci95"][0] <= 0 <= oof["citl_ci95"][1],
              "all_bins_inside_wilson_ci": all(r["mean_risk_inside_ci"] for r in oof["bins"])}
    ok = all(checks.values())
    return {"checks": checks, "calibrated": ok, "label": PROB_LABEL if ok else SCORE_LABEL}


def figure(oof: dict, ins: dict, path: Path = FIG):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="#b0b0b0", lw=1, ls="--", label="perfect calibration")
    x = np.array([r["mean_risk"] for r in oof["bins"]])
    yv = np.array([r["observed_rate"] for r in oof["bins"]])
    lo = np.array([r["observed_ci95_wilson"][0] for r in oof["bins"]])
    hi = np.array([r["observed_ci95_wilson"][1] for r in oof["bins"]])
    ax.errorbar(x, yv, yerr=[yv - lo, hi - yv], fmt="o-", color="#257de0", lw=2, elinewidth=1, ms=7, capsize=3,
                mec="white", label=f"out of fold (5-fold CV), Brier {oof['brier']:.3f}")
    ax.plot([r["mean_risk"] for r in ins["bins"]], [r["observed_rate"] for r in ins["bins"]], "D", ms=5,
            mfc="none", mec="#8a8a8a", label=f"in sample (frozen v1, optimistic), Brier {ins['brier']:.3f}")
    m = max(max(r["observed_ci95_wilson"][1] for r in oof["bins"]), max(r["mean_risk"] for r in oof["bins"]))
    lim = min(1.0, m + 0.05)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Mean critic risk in the bin", fontsize=9)
    ax.set_ylabel("Observed failure rate (Dice < 0.7)", fontsize=9)
    ax.set_title(f"Validation reliability ({oof['n']} images, {N_BINS} equal-count bins)", fontsize=9)
    ax.tick_params(labelsize=8); ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    d = pd.read_csv("results/v1/val_per_image.csv")
    d = d[d["attempt"] == 0].reset_index(drop=True)
    y = (d["dice"].to_numpy(float) < FAIL_DICE).astype(int)
    cfg = load_critic_cfg()
    feats = cfg["logistic"]["features"]
    p_oof = oof_scores(d, feats, y)
    rng = np.random.default_rng(SEED)
    oof = summary(p_oof, y, rng)
    ins = summary(d["risk_v1"].to_numpy(float), y, rng)
    dec = decide_label(oof)
    res = {"split": "val", "failure_definition": f"Dice < {FAIL_DICE} at attempt 0", "features": feats,
           "rule": __doc__.split("Otherwise")[0].split("probability, P(Dice < 0.7)? ")[1].strip(),
           "out_of_fold": oof, "in_sample_frozen_v1": ins, **dec}
    OUT.write_text(json.dumps(res, indent=2))
    figure(oof, ins)
    print(json.dumps({"label": dec["label"], "checks": dec["checks"],
                      "oof": {k: oof[k] for k in ("brier", "brier_base_rate", "brier_skill", "brier_skill_ci95",
                                                   "calibration_slope", "calibration_slope_ci95", "citl", "citl_ci95",
                                                   "ece")},
                      "in_sample": {k: ins[k] for k in ("brier", "brier_skill", "calibration_slope", "ece")}},
                     indent=1))
    for r in oof["bins"]:
        print(f"  bin risk {r['risk_min']:.3f}-{r['risk_max']:.3f}: mean {r['mean_risk']:.3f}, observed "
              f"{r['failures']}/{r['n']} [{r['observed_ci95_wilson'][0]:.2f}, {r['observed_ci95_wilson'][1]:.2f}]")


if __name__ == "__main__":
    main()
