"""Critic unit tests: pure numpy, no torch, no GPU."""
import math

import numpy as np

from scripts.calibrate_critic import choose_tau, operating
from src.agents.critic import (DEFAULT_CFG, FEATURE_NAMES, critic_features, hand_risk, load_critic_cfg,
                               logistic_risk, risk_score, transform_feature)
from src.agents.graph import build_graph, run_one
from tests.test_graph import FakeSeg, _contrasted


def _mask():
    m = np.zeros((64, 64), bool); m[20:44, 20:44] = True
    return m


def test_features_complete_and_ratios():
    m = _mask()
    std = np.zeros((64, 64), np.float32); std[20:32, 20:44] = 0.3          # half the mask is uncertain
    p = np.where(m, 0.9, 0.0).astype(np.float32); p[20:26, 20:44] = 0.5      # a quarter in the 0.2-0.8 band
    f = critic_features(m, std, 0.95, DEFAULT_CFG, p)
    assert set(FEATURE_NAMES) <= set(f)
    assert math.isclose(f["unc_ratio"], 0.5) and math.isclose(f["uncertain_ratio"], 0.25)
    assert f["n_components"] == 1 and math.isclose(f["area_frac"], 576 / 4096)


def test_empty_mask_is_risky_and_finite():
    f = critic_features(np.zeros((64, 64), bool), np.full((64, 64), 0.2, np.float32), 1.0, DEFAULT_CFG)
    assert np.isfinite(list(f.values())).all()
    assert hand_risk(f, DEFAULT_CFG) >= DEFAULT_CFG["w_unc"] + DEFAULT_CFG["w_shape"]


def test_logistic_risk_matches_formula_and_is_monotone():
    model = {"features": ["unc_ratio"], "mean": [1.0], "scale": [0.5], "coef": [2.0], "intercept": -1.0}
    cfg = {**DEFAULT_CFG, "risk_model": "logistic", "logistic": model}
    f = {"unc_ratio": 0.3}
    z = -1.0 + 2.0 * (transform_feature("unc_ratio", 0.3) - 1.0) / 0.5
    assert math.isclose(risk_score(f, cfg), 1 / (1 + math.exp(-z)))
    rs = [logistic_risk({"unc_ratio": u}, model) for u in (0.0, 0.2, 0.5, 2.0)]
    assert rs == sorted(rs) and all(0 < r < 1 for r in rs)


def test_choose_tau_reaches_target_with_max_coverage():
    risk = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    dice = np.array([0.95, 0.93, 0.90, 0.60, 0.95])
    tau = choose_tau(risk, dice, target=0.90)
    op = operating(risk, dice, tau)
    assert op["n_accepted"] == 3 and op["dice_accepted"] >= 0.90


def test_frozen_config_is_calibrated_and_usable():
    cfg = load_critic_cfg()
    assert cfg["risk_model"] in ("hand", "logistic")
    if cfg["risk_model"] == "logistic":
        assert cfg["calibration"]["split"] == "val"
        r = risk_score({k: 0.5 for k in FEATURE_NAMES}, cfg)
        assert 0 < r < 1


def test_no_retry_config_escalates_directly():
    class AlwaysBad(FakeSeg):
        def _ok(self, img): return False
    out = run_one(build_graph(AlwaysBad(), {"max_retries": 0}), _contrasted(), "z")
    assert out["status"] == "needs_human" and len(out["attempts"]) == 1
    assert out["final_std"] is not None
