"""Smoke test of the demo without launching the Streamlit server (fake segmenter, no torch)."""
import ast
import json
from pathlib import Path

import numpy as np

from src.agents.graph import build_graph
from src.app_core import append_review, overlay, prepare_image, run_pipeline, uncertainty_map
from tests.test_graph import FakeSeg


class FakeSeg256(FakeSeg):
    def segment(self, img):
        p = np.zeros(img.shape[:2], np.float32); p[80:180, 80:180] = 0.95
        return p > 0.5, p

    def segment_mc(self, img, T):
        return None, None, np.zeros(img.shape[:2], np.float32)


def test_prepare_image_from_array_and_bytes(tmp_path):
    import cv2
    raw = (np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8)
    assert prepare_image(raw).shape == (256, 256, 3)
    ok, buf = cv2.imencode(".png", raw)
    img = prepare_image(buf.tobytes())
    assert img.shape == (256, 256, 3) and img.dtype == np.uint8


def test_pipeline_and_review_log(tmp_path):
    img = prepare_image((np.random.default_rng(1).random((256, 256, 3)) * 255).astype(np.uint8))
    res = run_pipeline(build_graph(FakeSeg256()), img, "demo")
    assert res["status"] == "accepted" and res["report"]["validated"]
    assert overlay(img, res["mask"]).shape == img.shape and uncertainty_map(res["std"]).shape == img.shape
    log = tmp_path / "reviews.jsonl"
    append_review(res, "reject", " wrong region ", "tester", tau=0.1, path=log)
    append_review(res, "accept", "", path=log)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["verdict"] for r in recs] == ["reject", "accept"] and recs[0]["comment"] == "wrong region"


def test_app_file_parses_and_shows_disclaimer():
    src = Path("app/streamlit_app.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "not a medical device" in src


# ---------------------------------------------------------------- iteration 2 (block D)
from src.agents.critic import DEFAULT_CFG  # noqa: E402
from src.app_core import (contours_overlay, coverage_at, decide, decision_reasons, read_mask_png,  # noqa: E402
                          review_error, save_correction, save_upload, unc_ratio_at_risk)

LOGIT = {**DEFAULT_CFG, "risk_model": "logistic", "tau_risk": 0.1, "tau_redo": 0.5,
         "logistic": {"features": ["unc_ratio"], "mean": [1.0], "scale": [0.5], "coef": [1.5], "intercept": -2.0}}


def test_review_requires_verdict_and_reject_comment():
    assert review_error(None, "x") and review_error("reject", "  ")
    assert review_error("accept", "") is None and review_error("reject", "misses a part") is None
    import pytest
    with pytest.raises(ValueError):
        append_review({"image_id": "x", "status": "needs_human", "risk": 0.5}, "reject", "", path=Path("unused"))


def test_decide_and_slider_without_rerun():
    assert decide(0.05, LOGIT) == {"status": "accepted", "zone": "accept"}
    assert decide(0.3, LOGIT)["zone"] == "review" and decide(0.7, LOGIT)["zone"] == "redo"
    assert decide(0.3, LOGIT, tau=0.4)["zone"] == "accept"
    assert decide(0.7, LOGIT, tau=0.8)["zone"] == "accept" and decide(0.9, LOGIT, tau=0.6)["zone"] == "review"
    cov, d = coverage_at([0.1, 0.2, 0.9], [0.9, 0.8, 0.1], 0.5)
    assert cov == 2 / 3 and abs(d - 0.85) < 1e-9


def test_reasons_are_built_from_signals():
    from src.agents.critic import risk_score
    u = unc_ratio_at_risk(LOGIT, 0.1)
    assert abs(risk_score({"unc_ratio": u}, LOGIT) - 0.1) < 1e-9
    feats = {"unc_ratio": 2.0, "n_components": 3, "area_frac": 0.001}
    lines = decision_reasons(feats, {"contour_uncertainty_mean_std": 0.27}, 0.8, LOGIT, 0.1)
    text = " ".join(lines)
    assert "above" in text and "3 separate regions" in text and "tiny" in text and "0.27" in text
    assert unc_ratio_at_risk(DEFAULT_CFG, 0.1) is None


def test_corrections_and_uploads(tmp_path):
    import cv2
    from scripts.export_corrections import build_manifest
    m = np.zeros((300, 300), np.uint8); m[50:150, 50:150] = 255
    fm = read_mask_png(cv2.imencode(".png", m)[1].tobytes())
    assert fm.shape == (256, 256) and fm.dtype == bool and fm.any()
    res = {"stem": "s1", "image_id": "abc", "risk": 0.6, "zone": "redo"}
    save_correction(res, fm, "me", root=tmp_path)                                   # image not saved
    save_correction(res, fm, "me", image=np.zeros((256, 256, 3), np.uint8), root=tmp_path)
    man = build_manifest(tmp_path)
    assert man["n_items"] == 2 and man["n_with_image"] == 1 and man["not_for_evaluation"]
    assert Path(save_upload(np.zeros((256, 256, 3), np.uint8), tmp_path / "up")).exists()
    img = np.zeros((256, 256, 3), np.uint8)
    assert contours_overlay(img, fm, ~fm).shape == img.shape


def test_logs_are_git_ignored():
    assert "logs/" in Path(".gitignore").read_text()


# ---------------------------------------------------------------- app fixes (reasons, slider, label, hardware)
from src.agents.critic import load_critic_cfg  # noqa: E402
from src.app_core import hardware_label, passes_label, risk_label, tau_slider_bounds  # noqa: E402

FROZEN = load_critic_cfg("configs/critic.json")


def test_reasons_are_non_empty_strings_on_the_real_config():
    res = run_pipeline(build_graph(FakeSeg256(), FROZEN), prepare_image(np.zeros((256, 256, 3), np.uint8)), "x")
    for tau in (FROZEN["tau_risk"], 0.3):
        lines = decision_reasons(res["features"], res["measurements"], res["risk"], FROZEN, tau)
        assert len(lines) >= 3 and all(isinstance(t, str) and t.strip() for t in lines)
    assert decision_reasons({}, {}, 0.5, FROZEN, 0.1)[0].strip()         # broken input: still one line


def test_tau_slider_default_is_exact_and_below_redo():
    b = tau_slider_bounds(FROZEN)
    assert b["value"] == FROZEN["tau_risk"]                                # exact, not rounded to 0.108
    assert b["min_value"] <= b["value"] < b["max_value"] < FROZEN["tau_redo"]
    assert abs(round((b["value"] - b["min_value"]) / b["step"]) * b["step"] - (b["value"] - b["min_value"])) < 1e-9
    assert decide(b["max_value"], FROZEN, b["max_value"] + 1e-9)["zone"] == "accept"
    assert decide(FROZEN["tau_redo"], FROZEN, b["max_value"])["zone"] == "redo"   # redo zone never swallowed
    assert tau_slider_bounds({"tau_risk": 0.2})["max_value"] <= 0.95


def test_risk_label_follows_validation_calibration(tmp_path):
    f = tmp_path / "cal.json"
    assert risk_label(f) == "risk score"                                   # no evidence -> no probability claim
    f.write_text(json.dumps({"label": "P(Dice < 0.7)"}))
    assert risk_label(f) == "P(Dice < 0.7)"


def test_forward_passes_and_hardware_labels():
    res = run_pipeline(build_graph(FakeSeg256(), FROZEN), prepare_image(np.zeros((256, 256, 3), np.uint8)), "x")
    assert res["forward_passes"] == FROZEN["mc_T"] + 2
    assert passes_label(res["forward_passes"], FROZEN) == "12 forward passes (1 plain + 1 flipped + 10 MC-Dropout)"
    assert hardware_label("cpu") == "CPU"


def test_streamlit_app_smoke():
    """Runs the real app headless (needs streamlit, torch, the checkpoint and the local validation data)."""
    import pytest
    pytest.importorskip("streamlit"); pytest.importorskip("torch")
    if not Path("data/splits.json").exists() or not Path("data/raw/kvasir-seg/images").exists():
        pytest.skip("Kvasir-SEG not present locally")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path("app/streamlit_app.py").resolve()), default_timeout=180)
    at.run()
    assert not at.exception
    why = [e for e in at.expander if e.label == "Why this decision"][0]
    assert why.markdown and all(line.strip("- ").strip() for line in why.markdown[0].value.splitlines())
    sl = at.slider[0]
    assert sl.value == FROZEN["tau_risk"] and sl.max < FROZEN["tau_redo"]
    assert any("forward passes" in c.value for c in at.caption)
