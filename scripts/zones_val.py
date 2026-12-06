"""Block C, VALIDATION ONLY: false alarms, normalisations of the uncertainty, three-zone rule.

1. False alarms of the v1 critic (good masks escalated) by ground-truth size tercile, number of components and
   image region of the predicted mask (Wilson 95% intervals; groups are small).
2. Normalisations of the uncertain-pixel count: / predicted area (v1), / perimeter, / sqrt(area), / image.
   Each is a single monotone signal (no fitting), compared with paired bootstrap on AUROC (Dice < 0.7) and on the
   false-alarm rate at the v1 coverage; 5-fold AUROC mean and sd are reported. A normalisation replaces v1 only if
   one of the two paired CIs excludes 0 in its favour and the other is not worse.
3. Three zones with tau_accept = v1 tau: accept / review / redo. Rule for tau_redo: the lowest risk threshold such
   that, on validation, at least 60% of the images with risk >= tau_redo are failures (Dice < 0.7) and the zone
   holds at least 5 images. Stability: the same rule re-applied on bootstrap resamples.
Inputs: results/v1/val_per_image.csv and reports/val_masks.npz (written by scripts.collect_val; val only).
Output: results/zones_val.json, docs/figures/zones_val.png
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from sklearn.model_selection import StratifiedKFold

from src.agents.analysis import analyze_mask
from src.eval.selective import auroc, bootstrap, operating_point, pct_ci

V1 = Path("results/v1")
FAIL = 0.7
REDO_PRECISION = 0.60
REDO_MIN_N = 5
H = W = 256


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def geometry(d: pd.DataFrame, masks_path: str) -> pd.DataFrame:
    M = np.load(masks_path)
    per, reg = [], []
    for s in d["stem"]:
        m = np.unpackbits(M[f"{s}__a0"])[: H * W].reshape(H, W).astype(bool)
        per.append(int((m & ~binary_erosion(m)).sum()))
        reg.append(analyze_mask(m, min_fragment_frac=0.0).get("grid_region", "empty"))   # as frozen in v1.1
    d = d.copy()
    d["perimeter_px"], d["region"] = per, reg
    d["area_px"] = np.rint(d["area_frac"] * H * W).astype(int)
    d["unc_px"] = np.rint(d["unc_ratio"] * np.maximum(d["area_px"], 1)).astype(int)
    return d


NORMALISATIONS = {
    "per predicted area (v1 unc_ratio)": lambda d: d["unc_px"] / np.maximum(d["area_px"], 1),
    "per perimeter": lambda d: d["unc_px"] / np.maximum(d["perimeter_px"], 1),
    "per sqrt(area)": lambda d: d["unc_px"] / np.sqrt(np.maximum(d["area_px"], 1)),
    "per image (unc_img)": lambda d: d["unc_px"] / (H * W),
}


def false_alarms(d, esc, fail) -> dict:
    ok = ~fail
    groups = {
        "gt_size_tercile": pd.qcut(d["gt_area_frac"], 3, labels=["small", "medium", "large"]).astype(str),
        "n_components": pd.cut(d["n_components"], [-1, 0, 1, 2, 99], labels=["0", "1", "2", "3+"]).astype(str),
        "image_row": d["region"].str.split("-").str[0],
    }
    out = {}
    for g, lab in groups.items():
        rows = []
        for v in sorted(lab.unique()):
            m = (lab == v).to_numpy()
            k, n = int((esc & ok & m).sum()), int((ok & m).sum())
            rows.append({"group": v, "n": int(m.sum()), "good_masks": n, "false_alarms": k,
                         "false_alarm_rate": k / n if n else float("nan"), "ci95_wilson": wilson(k, n),
                         "failures": int((fail & m).sum())})
        out[g] = rows
    return out


def compare_normalisations(d, fail, coverage) -> dict:
    y = fail.astype(int)
    sig = {k: f(d).to_numpy(float) for k, f in NORMALISATIONS.items()}
    ref = sig["per predicted area (v1 unc_ratio)"]
    idx = bootstrap(lambda i: i, len(d))
    dice = d["dice"].to_numpy(float)

    def fa(s, i):
        o = np.argsort(s[i], kind="stable")
        k = int(round(coverage * len(i)))
        esc = np.ones(len(i), bool); esc[o[:k]] = False
        ok = dice[i] >= FAIL
        return float(esc[ok].mean())

    out = {}
    for name, s in sig.items():
        folds = [auroc(s[te], fail[te]) for _, te in StratifiedKFold(5, shuffle=True, random_state=42).split(s, y)]
        d_auc = [auroc(s[i], fail[i]) - auroc(ref[i], fail[i]) for i in idx]
        d_fa = [fa(s, i) - fa(ref, i) for i in idx]
        out[name] = {"auroc": auroc(s, fail), "auroc_5fold_mean": float(np.mean(folds)),
                     "auroc_5fold_sd": float(np.std(folds)), "false_alarm_rate_at_v1_coverage": fa(s, np.arange(len(d))),
                     "auroc_minus_v1_ci95": pct_ci(d_auc), "false_alarm_minus_v1_ci95": pct_ci(d_fa)}
        better_auc, worse_auc = out[name]["auroc_minus_v1_ci95"][0] > 0, out[name]["auroc_minus_v1_ci95"][1] < 0
        better_fa, worse_fa = out[name]["false_alarm_minus_v1_ci95"][1] < 0, out[name]["false_alarm_minus_v1_ci95"][0] > 0
        out[name]["clearly_better_than_v1"] = bool((better_auc and not worse_fa) or (better_fa and not worse_auc))
    return out


def redo_threshold(risk, fail, tau_accept, precision=REDO_PRECISION, min_n=REDO_MIN_N):
    """Lowest t >= tau_accept with share of failures among {risk >= t} >= precision and at least min_n images."""
    for t in np.sort(np.unique(risk[risk >= tau_accept])):
        z = risk >= t
        if z.sum() < min_n:
            return None
        if fail[z].mean() >= precision:
            return float(t)
    return None


def zone_table(risk, dice, tau_a, tau_r) -> list:
    zones = np.where(risk < tau_a, "accept", np.where(risk >= tau_r, "redo", "review"))
    rows = []
    for z in ("accept", "review", "redo"):
        m = zones == z
        rows.append({"zone": z, "n": int(m.sum()), "share": float(m.mean()),
                     "failure_rate": float((dice[m] < FAIL).mean()) if m.any() else float("nan"),
                     "failure_rate_ci95_wilson": wilson(int((dice[m] < FAIL).sum()), int(m.sum())),
                     "dice": float(dice[m].mean()) if m.any() else float("nan"),
                     "share_dice_below_0.5": float((dice[m] < 0.5).mean()) if m.any() else float("nan")})
    return rows


def main():
    cfg = json.loads((V1 / "critic_config_v1.json").read_text())
    tau_a = cfg["tau_risk"]
    d = pd.read_csv(V1 / "val_per_image.csv")
    d = geometry(d[d["attempt"] == 0].reset_index(drop=True), "reports/val_masks.npz")
    risk, dice = d["risk_v1"].to_numpy(float), d["dice"].to_numpy(float)
    fail = dice < FAIL
    esc = risk >= tau_a
    coverage = float((~esc).mean())

    fa = false_alarms(d, esc, fail)
    norms = compare_normalisations(d, fail, coverage)
    keep_v1 = not any(v["clearly_better_than_v1"] for k, v in norms.items() if not k.startswith("per predicted"))

    tau_r = redo_threshold(risk, fail, tau_a)
    boots = [redo_threshold(risk[i], fail[i], tau_a) for i in bootstrap(lambda i: i, len(d), 1000)]
    bt = np.array([b for b in boots if b is not None])
    res = {
        "split": "val", "n_images": len(d), "failure_definition": f"Dice < {FAIL}",
        "v1": {"tau_accept": tau_a, "coverage": coverage, "escalated": int(esc.sum()),
               "good_masks_escalated": int((esc & ~fail).sum()), "false_alarm_rate": float(esc[~fail].mean())},
        "false_alarms": fa,
        "normalisations": norms, "decision_normalisation": "keep v1 (per predicted area)" if keep_v1 else "change",
        "redo_rule": f"lowest risk threshold >= tau_accept such that >= {REDO_PRECISION:.0%} of val images with "
                     f"risk >= tau_redo have Dice < {FAIL}, with at least {REDO_MIN_N} images in the zone",
        "tau_redo": tau_r,
        "tau_redo_bootstrap": {"found_in": float(len(bt) / len(boots)),
                               "median": float(np.median(bt)) if len(bt) else None,
                               "ci95": pct_ci(bt) if len(bt) else None},
        "zones": zone_table(risk, dice, tau_a, tau_r) if tau_r is not None else None,
        "v1_operating_point": operating_point(risk, dice, tau_a),
    }
    if tau_r is not None:
        z = res["zones"]
        res["human_load"] = {"look_share (review)": z[1]["share"], "redo_share": z[2]["share"],
                             "automatic_share (accept)": z[0]["share"]}
    Path("results/zones_val.json").write_text(json.dumps(res, indent=2))
    figure(risk, dice, tau_a, tau_r)
    print(json.dumps({k: res[k] for k in ("v1", "decision_normalisation", "tau_redo", "tau_redo_bootstrap",
                                          "zones", "human_load") if k in res}, indent=1))
    for k, v in norms.items():
        print(f"{k:<36} AUROC {v['auroc']:.3f} (5-fold {v['auroc_5fold_mean']:.3f}+-{v['auroc_5fold_sd']:.3f}) "
              f"FA {v['false_alarm_rate_at_v1_coverage']:.3f} dAUC {np.round(v['auroc_minus_v1_ci95'], 3)} "
              f"dFA {np.round(v['false_alarm_minus_v1_ci95'], 3)} better={v['clearly_better_than_v1']}")
    for g, rows in fa.items():
        print(g, [(r["group"], r["false_alarms"], r["good_masks"], round(r["false_alarm_rate"], 2)) for r in rows])


def figure(risk, dice, tau_a, tau_r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.calibrate_critic import _style
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    fail = dice < FAIL
    ax.scatter(risk[~fail], dice[~fail], s=18, color="#257de0", label=f"Dice >= {FAIL}", edgecolor="white", lw=0.5)
    ax.scatter(risk[fail], dice[fail], s=18, color="#f47230", label=f"Dice < {FAIL}", edgecolor="white", lw=0.5)
    for t, lab in ((tau_a, "tau_accept"), (tau_r, "tau_redo")):
        if t is not None:
            ax.axvline(t, color="black", ls="--", lw=1)
            ax.text(t, 0.02, f" {lab} = {t:.3f}", fontsize=8, rotation=90, va="bottom")
    ymax = 1.05
    for x0, x1, z in ((0, tau_a, "accept"), (tau_a, tau_r or 1, "review"), (tau_r or 1, 1, "redo")):
        if x1 > x0:
            ax.text((x0 + x1) / 2, ymax, z, ha="center", fontsize=9, color="#444")
    ax.set_xscale("symlog", linthresh=0.1); ax.set_xlim(0, 1); ax.set_ylim(0, 1.12)
    ax.set_xlabel("Critic risk (symlog scale)"); ax.set_ylabel("Dice vs ground truth")
    ax.set_title("Three zones on validation (thresholds chosen here)", fontsize=10)
    _style(ax); ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig("docs/figures/zones_val.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
