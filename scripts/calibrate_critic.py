"""Calibrate the critic on the VALIDATION split only (the test split is never touched here).

Input: the cache written by `python -m scripts.collect_val` (reports/val_*.csv, reports/val_masks.npz).
Steps
  1. failure detection (Dice < 0.7) at attempt 0: AUROC of the hand-set risk, of every signal alone, and of
     logistic regressions (5-fold stratified CV repeated 10 times, out-of-fold scores);
  2. model selection: the simplest candidate whose AUROC is not significantly below the best one
     (paired bootstrap 95% CI of the AUROC difference contains 0);
  3. small-polyp bias: metrics stratified by ground-truth polyp area (terciles);
  4. threshold rule (fixed here, before any test run): largest coverage such that the mean Dice of
     accepted images is >= TARGET_DICE; also estimated with the rule re-applied inside CV folds;
  5. retry loop: attempt 0 vs critic-driven retries vs oracle best attempt;
  6. bootstrap 95% CIs, figures in docs/figures/, results/val_critic.json, configs/critic.json updated.
Usage: python -m scripts.calibrate_critic
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.agents.critic import DEFAULT_CFG, FEATURE_NAMES, hand_risk, logistic_risk, transform_feature

SEED = 42
FAIL_DICE = 0.7
TARGET_DICE = 0.90      # threshold rule: max coverage s.t. mean Dice of accepted >= TARGET_DICE
B = 2000                # bootstrap resamples
HAND_TAU = 0.15          # provisional week-3 threshold of the hand-set critic (reference only)
MIN_COVERAGE_GAIN = 0.02  # retries are kept only if they add >= 2 points of coverage at the same tau
FIG = "docs/figures"
COL = {"sel": "#257de0", "hand": "#f47230", "alt": "#00b894", "alt2": "#f2a600", "grey": "#8a8a8a"}
# lower value = riskier for these signals
NEGATIVE = {"flip_dice", "area_frac"}

CANDIDATES = {   # name -> features of a logistic model (1 feature = signal alone, monotone)
    **{f"single:{f}": [f] for f in FEATURE_NAMES},
    "logit:3 original signals": ["unc_ratio", "flip_dice", "n_components"],
    "logit:unc+flip": ["unc_ratio", "flip_dice"],
    "logit:all": list(FEATURE_NAMES),
}


# ---------------------------------------------------------------- helpers
def X_of(df, feats):
    return np.array([[transform_feature(f, v) for f, v in zip(feats, row)] for row in df[feats].to_numpy()])


def fit_logit(X, y):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
    return sc, lr


def predict(sc, lr, X):
    return lr.predict_proba(sc.transform(X))[:, 1]


def oof_scores(df, feats, y, repeats=10):
    """Out-of-fold failure probability, averaged over repeated stratified 5-fold CV; also mean fold AUROC."""
    X = X_of(df, feats)
    acc, cnt, aucs = np.zeros(len(y)), np.zeros(len(y)), []
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED).split(X, y):
        p = predict(*fit_logit(X[tr], y[tr]), X[te])
        acc[te] += p; cnt[te] += 1
    return acc / cnt


def single_score(df, f):
    v = df[f].to_numpy(float)
    return -v if f in NEGATIVE else v


def boot_idx(n, rng):
    return [rng.integers(0, n, n) for _ in range(B)]


def ci(vals):
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def auc_safe(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def coverage_curve(risk, dice):
    o = np.argsort(risk, kind="stable")
    d = dice[o]
    cov = np.arange(1, len(d) + 1) / len(d)
    return cov, np.cumsum(d) / np.arange(1, len(d) + 1), o


def choose_tau(risk, dice, target=TARGET_DICE):
    """Largest coverage with mean accepted Dice >= target. Returns tau (accept iff risk < tau)."""
    cov, accd, o = coverage_curve(risk, dice)
    ok = np.where(accd >= target)[0]
    if len(ok) == 0:
        return float(np.min(risk))            # accept nothing
    k = ok.max()
    rs = risk[o]
    return float(rs[k] + 1e-9) if k == len(rs) - 1 else float((rs[k] + rs[k + 1]) / 2)


def operating(risk, dice, tau):
    acc = risk < tau
    return {"coverage": float(acc.mean()), "n_accepted": int(acc.sum()), "n_escalated": int((~acc).sum()),
            "dice_accepted": float(dice[acc].mean()) if acc.any() else float("nan"),
            "dice_escalated": float(dice[~acc].mean()) if (~acc).any() else float("nan")}


# ---------------------------------------------------------------- main analysis
def main():
    rng = np.random.default_rng(SEED)
    cfg = {**DEFAULT_CFG, **json.load(open("configs/critic.json"))}
    att = pd.read_csv("reports/val_attempts.csv")
    img = pd.read_csv("reports/val_images.csv")
    K = int(att["attempt"].max()) + 1
    a0 = att[att.attempt == 0].merge(img, on="stem").reset_index(drop=True)
    n = len(a0)
    y = (a0["dice"].to_numpy() < FAIL_DICE).astype(int)
    dice0 = a0["dice"].to_numpy()
    idx = boot_idx(n, rng)

    # 1. scores of every candidate ------------------------------------------------
    scores = {"hand-set risk (week 3)": np.array([hand_risk(r, cfg) for r in a0.to_dict("records")])}
    for name, feats in CANDIDATES.items():
        scores[name] = single_score(a0, feats[0]) if len(feats) == 1 else oof_scores(a0, feats, y)
    n_feats = {"hand-set risk (week 3)": 3, **{k: len(v) for k, v in CANDIDATES.items()}}
    aurocs = {k: auc_safe(y, s) for k, s in scores.items()}
    best = max(aurocs, key=aurocs.get)
    table = []
    for k, s in scores.items():
        b_auc = [auc_safe(y[i], s[i]) for i in idx]
        diff = [auc_safe(y[i], s[i]) - auc_safe(y[i], scores[best][i]) for i in idx]
        dci = ci(diff)
        table.append({"model": k, "n_features": n_feats[k], "auroc": float(aurocs[k]), "auroc_ci95": ci(b_auc),
                      "diff_vs_best_ci95": dci, "not_worse_than_best": bool(dci[1] >= 0),
                      "evaluation": "out-of-fold (5x10 CV)" if k.startswith("logit") else "no fitting (rank only)"})
    table.sort(key=lambda r: -r["auroc"])
    eligible = [r for r in table if r["not_worse_than_best"] and r["model"] != "hand-set risk (week 3)"]
    chosen = sorted(eligible, key=lambda r: (r["n_features"], -r["auroc"]))[0]
    chosen_feats = CANDIDATES[chosen["model"]]

    # 2. final model fitted on all of val; risk = predicted failure probability ---
    Xc = X_of(a0, chosen_feats)
    sc, lr = fit_logit(Xc, y)
    model = {"features": chosen_feats, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    risk_in = np.array([logistic_risk(r, model) for r in a0.to_dict("records")])
    assert np.allclose(risk_in, predict(sc, lr, Xc), atol=1e-6)   # config formula == sklearn
    # a 1-feature logistic model is monotone: its ranking is the raw signal's ranking (no CV needed)
    risk_oof = scores[chosen["model"]] if len(chosen_feats) == 1 else oof_scores(a0, chosen_feats, y)

    # 3. threshold rule -----------------------------------------------------------
    tau = choose_tau(risk_in, dice0)
    op_in = operating(risk_in, dice0, tau)
    # same rule re-applied inside 5-fold CV (fit + tau on 4 folds, apply on the 5th): honest estimate
    acc_cv = np.zeros(n, bool)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xc, y):
        s_, l_ = fit_logit(Xc[tr], y[tr])
        t_ = choose_tau(predict(s_, l_, Xc[tr]), dice0[tr])
        acc_cv[te] = predict(s_, l_, Xc[te]) < t_
    op_cv = {"coverage": float(acc_cv.mean()), "dice_accepted": float(dice0[acc_cv].mean()),
             "dice_escalated": float(dice0[~acc_cv].mean())}
    op_in["coverage_ci95"] = ci([np.mean(risk_in[i] < tau) for i in idx])
    op_in["dice_accepted_ci95"] = ci([dice0[i][risk_in[i] < tau].mean() if (risk_in[i] < tau).any()
                                      else np.nan for i in idx])
    acc = risk_in < tau
    op_in["failures_accepted"] = int((acc & (y == 1)).sum())
    op_in["failures_escalated"] = int((~acc & (y == 1)).sum())
    op_in["successes_escalated"] = int((~acc & (y == 0)).sum())
    # hand-set critic at its provisional tau, for reference
    op_hand = operating(scores["hand-set risk (week 3)"], dice0, HAND_TAU)

    # 4. small-polyp bias ---------------------------------------------------------
    a0["tercile"] = pd.qcut(a0["gt_area_frac"], 3, labels=["small", "medium", "large"])
    bias = []
    hand_s = scores["hand-set risk (week 3)"]
    hand_tau = HAND_TAU
    for t in ["small", "medium", "large"]:
        m = (a0["tercile"] == t).to_numpy()
        row = {"tercile": t, "n": int(m.sum()),
               "gt_area_pct_range": [round(100 * a0["gt_area_frac"][m].min(), 2),
                                     round(100 * a0["gt_area_frac"][m].max(), 2)],
               "failures": int(y[m].sum()), "dice_attempt0": float(dice0[m].mean()),
               "mean_unc_ratio": float(a0["unc_ratio"][m].mean())}
        for lab, s, t_ in [("chosen", risk_in, tau), ("hand", hand_s, hand_tau)]:
            esc = s[m] >= t_
            ok = y[m] == 0
            row[f"{lab}_auroc"] = float(auc_safe(y[m], s[m]))
            row[f"{lab}_escalation_rate"] = float(esc.mean())
            row[f"{lab}_false_alarm_rate"] = float(esc[ok].mean())     # good masks escalated anyway
            row[f"{lab}_missed_failures"] = int((~esc & (y[m] == 1)).sum())
        bias.append(row)

    # 5. retries ------------------------------------------------------------------
    D = att.pivot(index="stem", columns="attempt", values="dice").loc[a0["stem"]].to_numpy()
    R = np.stack([[logistic_risk(r, model) for r in att[att.attempt == k].set_index("stem")
                   .loc[a0["stem"]].reset_index().to_dict("records")] for k in range(K)], 1)
    strategies = att.drop_duplicates("attempt").sort_values("attempt")["strategy"].tolist()

    def policy(max_retries):
        fd, ac, retried = [], [], []
        for r, d in zip(R[:, :max_retries + 1], D[:, :max_retries + 1]):
            ok = np.where(r < tau)[0]
            if len(ok):
                fd.append(d[ok[0]]); ac.append(True); retried.append(ok[0] > 0)
            else:
                fd.append(d[np.argmin(r)]); ac.append(False); retried.append(False)
        fd, ac = np.array(fd), np.array(ac)
        return {"max_retries": max_retries, "coverage": float(ac.mean()), "dice_all": float(fd.mean()),
                "dice_accepted": float(fd[ac].mean()) if ac.any() else float("nan"),
                "accepted_after_retry": int(np.sum(retried)), "_final": fd}

    pols = [policy(m) for m in range(K)]
    p0 = pols[0]
    keep = max(pols[1:], key=lambda p: p["coverage"])
    use_retries = (keep["coverage"] - p0["coverage"] >= MIN_COVERAGE_GAIN
                   and keep["dice_accepted"] >= TARGET_DICE)
    max_retries = keep["max_retries"] if use_retries else 0
    min_risk_pick = D[np.arange(n), R.argmin(1)]
    retry = {
        "strategies": strategies,
        "dice_per_attempt": {s: float(D[:, k].mean()) for k, s in enumerate(strategies)},
        "dice_per_attempt_ci95": {s: ci([D[i, k].mean() for i in idx]) for k, s in enumerate(strategies)},
        "critic_min_risk_attempt_dice": float(min_risk_pick.mean()),
        "oracle_best_attempt_dice": float(D.max(1).mean()),
        "oracle_gain_ci95": ci([(D[i].max(1) - D[i, 0]).mean() for i in idx]),
        "critic_pick_gain_ci95": ci([(min_risk_pick[i] - D[i, 0]).mean() for i in idx]),
        "policies": [{k: v for k, v in p.items() if not k.startswith("_")} for p in pols],
        "decision_max_retries": max_retries,
        "decision_rule": f"keep retries only if they add >= {MIN_COVERAGE_GAIN:.0%} coverage at the same tau "
                         f"with accepted Dice >= {TARGET_DICE}",
    }

    # 6. outputs ------------------------------------------------------------------
    worst = a0.assign(risk=risk_in)[(risk_in < tau) & (y == 1)].sort_values("dice")
    res = {
        "split": "val", "n_images": n, "failure_definition": f"Dice < {FAIL_DICE} at attempt 0",
        "n_failures": int(y.sum()), "bootstrap_resamples": B, "seed": SEED,
        "b1_attempt0": {"dice": float(dice0.mean()), "dice_ci95": ci([dice0[i].mean() for i in idx]),
                        "iou": float(a0["iou"].mean()), "hd95": float(np.nanmean(a0["hd95"]))},
        "failure_detection": table,
        "chosen_model": {"name": chosen["model"], "features": chosen_feats, "auroc_oof": chosen["auroc"],
                         "auroc_in_sample": float(roc_auc_score(y, risk_in)),
                         "selection_rule": "fewest features among candidates whose paired-bootstrap AUROC "
                                           "difference to the best candidate has a 95% CI containing 0"},
        "threshold_rule": f"largest coverage such that mean Dice of accepted val images >= {TARGET_DICE}",
        "tau": tau, "operating_point_in_sample": op_in, "operating_point_cv_estimate": op_cv,
        "hand_set_critic_at_provisional_tau": {"tau": HAND_TAU, **op_hand},
        "small_polyp_bias": bias, "retries": retry,
        "wrongly_accepted_failures": worst[["stem", "dice", "risk", "gt_area_frac", "area_frac"]]
        .to_dict("records"),
    }
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/val_critic.json", "w"), indent=2)

    new_cfg = {**{k: cfg[k] for k in DEFAULT_CFG if k in cfg}, "risk_model": "logistic", "logistic": model,
               "tau_risk": tau, "max_retries": max_retries,
               "calibration": {"split": "val", "script": "scripts/calibrate_critic.py",
                               "threshold_rule": res["threshold_rule"], "target_dice": TARGET_DICE,
                               "failure_definition": res["failure_definition"],
                               "why": "risk = P(Dice < 0.7) from a logistic model chosen as the simplest "
                                      "candidate not significantly worse than the best (val, 5-fold CV); "
                                      "tau frozen on val before any test evaluation"}}
    new_cfg.update({k: cfg[k] for k in ("tau_redo", "zones") if k in cfg})   # v1.1 keys (scripts/zones_val.py)
    json.dump(new_cfg, open("configs/critic.json", "w"), indent=2)

    figures(a0, y, dice0, scores, risk_oof, risk_in, tau, chosen["model"], worst)
    report(res)


# ---------------------------------------------------------------- figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def figures(a0, y, dice0, scores, risk_oof, risk_in, tau, chosen_name, worst):
    os.makedirs(FIG, exist_ok=True)
    hand = scores["hand-set risk (week 3)"]
    # coverage-risk
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab, s, c, ls in [(f"chosen critic ({chosen_name})", risk_oof, COL["sel"], "-"),
                          ("hand-set critic (week 3)", hand, COL["hand"], "-"),
                          ("oracle (sorted by true Dice)", -dice0, COL["grey"], "--")]:
        cov, accd, _ = coverage_curve(s, dice0)
        ax.plot(cov * 100, accd, color=c, lw=2, ls=ls, label=lab)
    ax.axhline(dice0.mean(), color=COL["grey"], lw=1, ls=":", label=f"accept all (B1 = {dice0.mean():.3f})")
    op = operating(risk_in, dice0, tau)
    ax.plot(op["coverage"] * 100, op["dice_accepted"], "o", ms=8, color=COL["sel"], mec="white", mew=2)
    ax.annotate(f"operating point\n{op['coverage']:.0%} accepted, Dice {op['dice_accepted']:.3f}",
                (op["coverage"] * 100, op["dice_accepted"]), xytext=(20, -55), textcoords="offset points", fontsize=8,
                arrowprops={"arrowstyle": "-", "color": COL["grey"], "lw": 0.8})
    ax.set_xlabel("Coverage (% of images accepted)"); ax.set_ylabel("Mean Dice of accepted images")
    ax.set_title("Coverage vs. Dice of accepted masks (validation, n=150)", fontsize=10)
    ax.set_xlim(0, 100); _style(ax); ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{FIG}/val_coverage_risk.png", dpi=150); plt.close(fig)

    # ROC
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for lab, s, c in [(f"chosen ({chosen_name})", risk_oof, COL["sel"]), ("hand-set (week 3)", hand, COL["hand"]),
                      ("flip consistency alone", scores["single:flip_dice"], COL["alt"]),
                      ("n components alone", scores["single:n_components"], COL["alt2"])]:
        f, t, _ = roc_curve(y, s)
        ax.plot(f, t, lw=2, color=c, label=f"{lab}: AUROC {roc_auc_score(y, s):.3f}")
    ax.plot([0, 1], [0, 1], color=COL["grey"], lw=1, ls=":")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (failures caught)")
    ax.set_title(f"Failure detection (Dice < {FAIL_DICE}), validation", fontsize=10)
    _style(ax); ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{FIG}/val_roc.png", dpi=150); plt.close(fig)

    # risk histogram
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(0, 1, 26)
    ax.hist(risk_in[y == 0], bins=bins, color=COL["sel"], alpha=0.85, label=f"Dice >= {FAIL_DICE} (n={int((y == 0).sum())})",
            edgecolor="white", lw=1)
    ax.hist(risk_in[y == 1], bins=bins, color=COL["hand"], alpha=0.85, label=f"Dice < {FAIL_DICE} (n={int(y.sum())})",
            edgecolor="white", lw=1)
    ax.axvline(tau, color="black", lw=1.2, ls="--")
    ax.text(tau, ax.get_ylim()[1] * 0.92, f"  tau = {tau:.3f}\n  accept | escalate", fontsize=8, va="top")
    ax.set_xlabel("Critic risk = predicted P(failure)"); ax.set_ylabel("Images")
    ax.set_title("Risk distribution on validation (in-sample fit)", fontsize=10)
    _style(ax); ax.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.75))
    fig.tight_layout(); fig.savefig(f"{FIG}/val_risk_hist.png", dpi=150); plt.close(fig)

    # worst wrongly accepted cases
    if len(worst):
        from src.tools.dataset import KvasirSeg
        from src.tools.imgutils import tensor_to_uint8
        ds = KvasirSeg("val", 256)
        stems = [p[0].stem for p in ds.items]
        masks = np.load("reports/val_masks.npz")
        rows = worst.head(4)
        fig, axs = plt.subplots(len(rows), 3, figsize=(7.5, 2.6 * len(rows)), squeeze=False)
        for r, (_, w) in enumerate(rows.iterrows()):
            x, gt, _ = ds[stems.index(w["stem"])]
            im, gt = tensor_to_uint8(x), gt[0].numpy() > 0.5
            pr = np.unpackbits(masks[f"{w['stem']}__a0"])[: gt.size].reshape(gt.shape).astype(bool)
            for c, (title, m) in enumerate([("image", None), ("ground truth", gt), ("prediction", pr)]):
                ax = axs[r, c]; ax.imshow(im); ax.axis("off")
                if m is not None:
                    ax.contour(m, levels=[0.5], colors=[COL["alt"] if c == 1 else COL["hand"]], linewidths=1.5)
                ax.set_title(title if c else f"{w['stem']}\nDice {w['dice']:.2f}, risk {w['risk']:.2f}", fontsize=8)
        fig.suptitle("Failures (Dice < 0.7) accepted by the critic - validation", fontsize=10)
        fig.tight_layout(); fig.savefig(f"{FIG}/val_wrongly_accepted.png", dpi=130); plt.close(fig)


def report(res):
    print(f"B1 attempt 0 Dice {res['b1_attempt0']['dice']:.4f}  failures {res['n_failures']}/{res['n_images']}")
    print("\nFailure detection (AUROC, 95% CI):")
    for r in res["failure_detection"]:
        print(f"  {r['model']:<32} {r['auroc']:.3f} [{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}]"
              f"  {'ok' if r['not_worse_than_best'] else 'worse'}")
    print(f"\nChosen: {res['chosen_model']['name']}  tau={res['tau']:.4f}")
    print("Operating point (in-sample):", {k: v for k, v in res["operating_point_in_sample"].items()})
    print("Operating point (CV estimate):", res["operating_point_cv_estimate"])
    print("Hand-set critic at tau 0.15:", res["hand_set_critic_at_provisional_tau"])
    print("\nSmall-polyp bias:")
    print(pd.DataFrame(res["small_polyp_bias"]).round(3).to_string(index=False))
    print("\nRetries:", json.dumps({k: v for k, v in res["retries"].items() if k != "policies"}, indent=1))
    print(pd.DataFrame(res["retries"]["policies"]).round(4).to_string(index=False))
    print("\nWrongly accepted failures:", res["wrongly_accepted_failures"])


if __name__ == "__main__":
    main()
