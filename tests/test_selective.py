"""Selective metrics on synthetic critics: perfect, random, inverted."""
import numpy as np
import pytest

from src.eval.selective import (aurc, aurc_summary, auroc, operating_point, risk_coverage, selective_report,
                                tau_for_coverage)

RNG = np.random.default_rng(0)
DICE = np.clip(RNG.beta(5, 1.2, 200), 0, 1)


def test_perfect_critic_matches_oracle():
    s = aurc_summary(-DICE, DICE)
    assert s["excess_aurc_vs_oracle"] == pytest.approx(0) and s["normalized_gain"] == pytest.approx(1)
    assert auroc(-DICE, DICE < 0.7) == 1.0


def test_random_critic_close_to_random_baseline():
    gains = [aurc_summary(RNG.random(200), DICE)["normalized_gain"] for _ in range(200)]
    assert abs(np.mean(gains)) < 0.05
    assert abs(auroc(RNG.random(5000), RNG.random(5000) < 0.3) - 0.5) < 0.03


def test_inverted_critic_is_worse_than_random():
    s = aurc_summary(DICE, DICE)
    assert s["aurc"] > s["aurc_random"] > s["aurc_oracle"] and s["normalized_gain"] < -0.5
    assert auroc(DICE, DICE < 0.7) == 0.0


def test_curve_ends_at_mean_loss_and_auroc_ties():
    cov, r = risk_coverage(RNG.random(200), DICE)
    assert cov[-1] == 1 and r[-1] == pytest.approx(np.mean(1 - DICE))
    assert auroc(np.ones(4), np.array([1, 0, 1, 0], bool)) == 0.5
    assert aurc(-DICE, DICE) <= aurc(RNG.random(200), DICE)


def test_operating_point_counts():
    risk = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    dice = np.array([0.9, 0.5, 0.9, 0.9, 0.4, 0.9])
    tau = tau_for_coverage(risk, 0.5)
    op = operating_point(risk, dice, tau)
    assert op["coverage"] == 0.5 and op["failures_missed"] == 1 and op["failures_detected"] == 1
    assert op["false_alarm_rate"] == pytest.approx(2 / 4)


def test_report_has_cis():
    rep = selective_report(-DICE + RNG.normal(0, 0.05, 200), DICE, n_boot=50)
    assert rep["aurc"]["aurc"]["ci95"][0] <= rep["aurc"]["aurc"]["value"] <= rep["aurc"]["aurc"]["ci95"][1]
    assert set(rep["auroc"]) == {"dice<0.5", "dice<0.6", "dice<0.7", "dice<0.8"}
    assert [o["target_coverage"] for o in rep["operating_points"]] == [0.5, 0.62, 0.7, 0.8, 0.9]


def test_test_split_needs_confirmation():
    from scripts.selective_eval import main
    with pytest.raises(SystemExit, match="confirmed"):
        main(["--split", "test"])
