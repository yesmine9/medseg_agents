"""Critic: turns (un)certainty measurements into a risk score.

Pure numpy functions, easy to test and to calibrate on the validation split.
Two risk models are supported (selected by ``cfg["risk_model"]``):

* ``"hand"``     : hand-set weighted sum of three signals (the original week-3 critic);
* ``"logistic"`` : logistic regression over standardised features, fitted on val by
                   ``scripts/calibrate_critic.py``; the risk is then the predicted probability of failure.
"""
import math

import numpy as np
from scipy.ndimage import label

DEFAULT_CFG = {
    "mc_T": 10,              # MC-Dropout passes
    "std_thr": 0.10,         # a pixel is "uncertain" if its MC std exceeds this value
    "ratio_cap": 1.0,        # caps uncertain/predicted-area ratio (avoids blow-up on near-empty masks)
    "tiny_area_frac": 0.002, # mask < 0.2 % of the image => suspicious
    "max_components": 3,     # beyond this, fragmentation weighs fully
    "w_unc": 0.5, "w_flip": 0.3, "w_shape": 0.2,
    "risk_model": "hand",
    "tau_risk": 0.15,        # risk >= tau => the mask is not trusted
    "max_retries": 2,
}

FEATURE_NAMES = ["area_frac", "unc_ratio", "unc_img", "n_components", "flip_dice",
                 "uncertain_ratio", "std_mean_fg", "std_max", "entropy_fg"]


def dice_bool(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(a, b).sum() / s)


def critic_features(mask: np.ndarray, std: np.ndarray, flip_dice: float, cfg: dict,
                    mean_p: np.ndarray | None = None) -> dict:
    """Signals computed from the prediction only (never from the ground truth).

    mean_p: MC mean probability map; when absent, the band-based signals use ``mask`` as a 0/1 map.
    """
    h, w = mask.shape
    area = int(mask.sum())
    unc_px = int((std > cfg["std_thr"]).sum())
    p = np.asarray(mask, np.float32) if mean_p is None else np.asarray(mean_p, np.float32)
    if area > 0:
        pc = np.clip(p[mask], 1e-6, 1 - 1e-6)
        entropy_fg = float(np.mean(-(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))))
        std_mean_fg = float(std[mask].mean())
    else:
        entropy_fg, std_mean_fg = 1.0, float(std.mean())
    return {
        "area_frac": area / (h * w),
        "unc_ratio": unc_px / max(area, 1),   # relative to the predicted mask size
        "unc_img": unc_px / (h * w),          # relative to the image
        "n_components": int(label(mask)[1]),
        "flip_dice": float(flip_dice),        # agreement between plain and flipped prediction
        # pixels with 0.2 < p < 0.8 over predicted area (week-2 signal, val AUROC 0.892)
        "uncertain_ratio": float(((p > 0.2) & (p < 0.8)).sum() / max(area, 1)),
        "std_mean_fg": std_mean_fg,
        "std_max": float(std.max()),
        "entropy_fg": entropy_fg,
    }


def hand_risk(f: dict, cfg: dict) -> float:
    r_unc = min(f["unc_ratio"], cfg["ratio_cap"]) / cfg["ratio_cap"]
    r_flip = 1.0 - f["flip_dice"]
    if f["area_frac"] < cfg["tiny_area_frac"]:
        r_shape = 1.0
    else:
        r_shape = min(1.0, max(0, f["n_components"] - 1) / cfg["max_components"])
    return float(cfg["w_unc"] * r_unc + cfg["w_flip"] * r_flip + cfg["w_shape"] * r_shape)


def transform_feature(name: str, value: float) -> float:
    """Monotone transforms applied before the logistic model (heavy-tailed ratios -> log1p)."""
    if name in ("unc_ratio", "uncertain_ratio", "unc_img", "area_frac"):
        return math.log1p(max(value, 0.0) * 10.0)
    return float(value)


def logistic_risk(f: dict, model: dict) -> float:
    z = model["intercept"]
    for name, mu, sd, c in zip(model["features"], model["mean"], model["scale"], model["coef"]):
        z += c * (transform_feature(name, f[name]) - mu) / sd
    return float(1.0 / (1.0 + math.exp(-z)))


def risk_score(f: dict, cfg: dict) -> float:
    if cfg.get("risk_model", "hand") == "logistic":
        return logistic_risk(f, cfg["logistic"])
    return hand_risk(f, cfg)


def load_critic_cfg(path: str = "configs/critic.json") -> dict:
    """Frozen critic configuration (calibrated on val by scripts/calibrate_critic.py) merged over defaults."""
    import json
    from pathlib import Path
    p = Path(path)
    return {**DEFAULT_CFG, **(json.loads(p.read_text()) if p.exists() else {})}


def zone_of(risk: float, cfg: dict) -> str:
    """Three-zone triage (v1.1): accept (risk < tau_accept), redo (risk >= tau_redo), review otherwise.

    tau_accept is the v1 tau_risk; without tau_redo every non-accepted case is 'review'."""
    if risk < cfg["tau_risk"]:
        return "accept"
    tr = cfg.get("tau_redo")
    return "redo" if tr is not None and risk >= tr else "review"
