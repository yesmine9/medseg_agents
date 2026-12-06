"""B1-B4 comparison logic on synthetic cached attempts (no torch, no data)."""
import numpy as np
import pandas as pd

from src.agents.critic import DEFAULT_CFG
from src.eval.compare import b4_decisions, markdown_table, per_image, summarize


def _cache():
    rows = []
    # img a: confident at attempt 0; img b: uncertain at attempt 0, confident at attempt 1
    for stem, risks, dices in [("a", [0.05, 0.5], [0.9, 0.8]), ("b", [0.6, 0.05], [0.4, 0.7])]:
        for k, (r, d) in enumerate(zip(risks, dices)):
            rows.append({"stem": stem, "attempt": k, "unc_ratio": r, "dice": d, "iou": d - 0.1, "hd95": 10.0})
    img = pd.DataFrame({"stem": ["a", "b"], "b2_dice": [0.5, 0.5], "b2_iou": [0.4, 0.4], "b2_hd95": [np.nan, 20.0]})
    return pd.DataFrame(rows), img


def _cfg(max_retries):
    # logistic with identity-like behaviour is overkill here: use the hand model on unc_ratio only
    return {**DEFAULT_CFG, "w_unc": 1.0, "w_flip": 0.0, "w_shape": 0.0, "tau_risk": 0.1,
            "max_retries": max_retries, "flip_dice": 1.0}


def _with_fields(att):
    return att.assign(flip_dice=1.0, area_frac=0.1, n_components=1)


def test_b4_without_retry_keeps_attempt0():
    att, _ = _cache()
    d = b4_decisions(_with_fields(att), _cfg(0)).set_index("stem")
    assert d.loc["a", "accepted"] and not d.loc["b", "accepted"]
    assert (d["attempt"] == 0).all()


def test_b4_with_retry_accepts_second_attempt():
    att, _ = _cache()
    d = b4_decisions(_with_fields(att), _cfg(1)).set_index("stem")
    assert d.loc["b", "accepted"] and d.loc["b", "attempt"] == 1 and d.loc["b", "dice"] == 0.7


def test_b3_equals_b1_and_summary_shapes():
    att, img = _cache()
    t = per_image(_with_fields(att), img, _cfg(0))
    assert t["B1"].equals(t["B3"])
    s = summarize(t, n_boot=50)
    assert s["B4/accepted"]["n"] == 1 and s["B4/all"]["escalation_rate"] == 0.5
    assert s["B2/all"]["hd95_undefined"] == 1 and s["B2/all"]["hd95"] == 20.0
    assert "B4 full system - accepted only" in markdown_table(s, "val")
