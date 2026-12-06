"""Selective prediction metrics: what happens to the images a critic accepts.

All functions take per-image arrays (risk: higher = less trusted; dice: quality vs. ground truth) and are pure numpy.
"""
import numpy as np

FAIL_DICE = 0.7


def accept_mask(risk: np.ndarray, tau: float) -> np.ndarray:
    return np.asarray(risk) < tau


def group_stats(dice, iou, hd95, m, fail_dice: float = FAIL_DICE) -> dict:
    m = np.asarray(m, bool)
    if not m.any():
        return {"n": 0, "dice": float("nan"), "iou": float("nan"), "hd95": float("nan"), "failure_rate": float("nan")}
    return {"n": int(m.sum()), "dice": float(np.mean(dice[m])), "iou": float(np.mean(iou[m])),
            "hd95": float(np.nanmean(hd95[m])), "failure_rate": float(np.mean(dice[m] < fail_dice))}


def oracle_selection(dice: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k images with the highest true Dice (upper bound for any critic)."""
    m = np.zeros(len(dice), bool)
    m[np.argsort(-np.asarray(dice), kind="stable")[:k]] = True
    return m


def random_selection_stats(dice, iou, hd95, k: int, n_draws: int = 1000, seed: int = 42,
                           fail_dice: float = FAIL_DICE) -> dict:
    """Mean and 2.5-97.5 percentiles over n_draws random subsets of size k (what a useless critic achieves)."""
    rng = np.random.default_rng(seed)
    n = len(dice)
    draws = {"dice": [], "iou": [], "hd95": [], "failure_rate": []}
    for _ in range(n_draws):
        m = np.zeros(n, bool)
        m[rng.choice(n, k, replace=False)] = True
        s = group_stats(dice, iou, hd95, m, fail_dice)
        for key in draws:
            draws[key].append(s[key])
    out = {"n": int(k), "n_draws": n_draws}
    for key, v in draws.items():
        v = np.asarray(v, float)
        out[key] = float(np.nanmean(v))
        out[f"{key}_ci95"] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return out


# ---------------------------------------------------------------- coverage-risk curve and AURC
def risk_coverage(risk, dice):
    """Coverage k/n and selective risk (mean 1 - Dice of the k least risky images), k = 1..n."""
    loss = 1.0 - np.asarray(dice, float)[np.argsort(np.asarray(risk, float), kind="stable")]
    k = np.arange(1, len(loss) + 1)
    return k / len(loss), np.cumsum(loss) / k


def aurc(risk, dice) -> float:
    """Area under the risk-coverage curve (mean selective risk over all coverages; lower is better)."""
    return float(np.mean(risk_coverage(risk, dice)[1]))


def aurc_summary(risk, dice) -> dict:
    """AURC of the critic, of the oracle (sorted by true Dice) and of random selection (= mean loss)."""
    a, o = aurc(risk, dice), aurc(-np.asarray(dice, float), dice)
    rnd = float(np.mean(1.0 - np.asarray(dice, float)))
    return {"aurc": a, "aurc_oracle": o, "aurc_random": rnd, "excess_aurc_vs_oracle": a - o,
            "gain_vs_random": rnd - a,
            # 0 = random ranking, 1 = oracle ranking
            "normalized_gain": (rnd - a) / (rnd - o) if rnd > o else float("nan")}


# ---------------------------------------------------------------- failure detection
def auroc(score, y) -> float:
    """Mann-Whitney AUROC (ties count 1/2); score higher = more likely failure (y = 1)."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


# ---------------------------------------------------------------- operating points at fixed coverage
def tau_for_coverage(risk, coverage: float) -> float:
    """Threshold accepting round(coverage * n) images (accept iff risk < tau)."""
    r = np.sort(np.asarray(risk, float))
    k = int(round(coverage * len(r)))
    if k <= 0:
        return float(r[0])
    if k >= len(r):
        return float(r[-1] + 1e-9)
    return float((r[k - 1] + r[k]) / 2)


def operating_point(risk, dice, tau, fail_dice: float = FAIL_DICE) -> dict:
    risk, dice = np.asarray(risk, float), np.asarray(dice, float)
    acc, fail = risk < tau, dice < fail_dice
    return {"tau": float(tau), "coverage": float(acc.mean()),
            "dice_accepted": float(dice[acc].mean()) if acc.any() else float("nan"),
            "failures_detected": int((~acc & fail).sum()), "failures_missed": int((acc & fail).sum()),
            "escalation_rate": float((~acc).mean()),
            "false_alarm_rate": float((~acc)[~fail].mean()) if (~fail).any() else float("nan"),
            "failure_rate_accepted": float(fail[acc].mean()) if acc.any() else float("nan")}


def bootstrap(fn, n: int, n_boot: int = 2000, seed: int = 42):
    """Runs fn(idx) on n_boot resamples of range(n); returns the list of results."""
    rng = np.random.default_rng(seed)
    return [fn(rng.integers(0, n, n)) for _ in range(n_boot)]


def pct_ci(vals) -> list:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


def selective_report(risk, dice, coverages=(0.5, 0.62, 0.7, 0.8, 0.9), dice_thresholds=(0.5, 0.6, 0.7, 0.8),
                     n_boot: int = 2000, seed: int = 42) -> dict:
    """AURC family, AUROC at several failure definitions and operating points, all with bootstrap 95% CIs."""
    risk, dice = np.asarray(risk, float), np.asarray(dice, float)
    n = len(risk)
    idx = bootstrap(lambda i: i, n, n_boot, seed)
    out = {"aurc": {k: {"value": v} for k, v in aurc_summary(risk, dice).items()}}
    boots = [aurc_summary(risk[i], dice[i]) for i in idx]
    for k in out["aurc"]:
        out["aurc"][k]["ci95"] = pct_ci([b[k] for b in boots])
    out["auroc"] = {}
    for t in dice_thresholds:
        y = dice < t
        out["auroc"][f"dice<{t}"] = {"n_failures": int(y.sum()), "value": auroc(risk, y),
                                     "ci95": pct_ci([auroc(risk[i], y[i]) for i in idx])}
    out["operating_points"] = []
    for c in coverages:
        op = operating_point(risk, dice, tau_for_coverage(risk, c))
        bs = [operating_point(risk[i], dice[i], tau_for_coverage(risk[i], c)) for i in idx]
        op.update({f"{k}_ci95": pct_ci([b[k] for b in bs]) for k in
                   ("dice_accepted", "failures_detected", "failures_missed", "false_alarm_rate")})
        out["operating_points"].append({"target_coverage": c, **op})
    return out


def bootstrap_group(dice, iou, hd95, risk, tau, side: str, n_boot: int = 2000, seed: int = 42,
                    fail_dice: float = FAIL_DICE) -> dict:
    """Bootstrap CIs (images resampled, tau fixed) of the accepted (side='accepted') or escalated group."""
    rng = np.random.default_rng(seed)
    n = len(dice)
    sel = (lambda r: r < tau) if side == "accepted" else (lambda r: r >= tau)
    keys = ("dice", "iou", "hd95", "failure_rate")
    vals = {k: [] for k in keys}
    cov = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        m = sel(risk[i])
        cov.append(m.mean())
        s = group_stats(dice[i], iou[i], hd95[i], m, fail_dice)
        for k in keys:
            vals[k].append(s[k])
    out = {f"{k}_ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
           for k, v in vals.items()}
    out["share_ci95"] = [float(np.percentile(cov, 2.5)), float(np.percentile(cov, 97.5))]
    return out
