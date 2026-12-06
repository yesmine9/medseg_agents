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
