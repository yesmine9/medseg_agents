"""Three-zone triage (v1.1) with a fake segmenter; statuses stay as in v1."""
from src.agents.critic import DEFAULT_CFG, load_critic_cfg, zone_of
from src.agents.graph import build_graph, run_one
from tests.test_graph import FakeSeg, _contrasted


class AlwaysBad(FakeSeg):
    def _ok(self, img):
        return False


def test_zone_of_boundaries():
    cfg = {**DEFAULT_CFG, "tau_risk": 0.1, "tau_redo": 0.5}
    assert [zone_of(r, cfg) for r in (0.0, 0.0999, 0.1, 0.4999, 0.5, 1.0)] == \
        ["accept", "accept", "review", "review", "redo", "redo"]
    assert zone_of(0.9, {**DEFAULT_CFG, "tau_risk": 0.1}) == "review"       # no tau_redo -> never redo


def test_three_zones_in_graph_status_unchanged():
    base = {"max_retries": 0}
    acc = run_one(build_graph(FakeSeg(), {**base, "tau_redo": 0.5}), _contrasted(), "a")
    redo = run_one(build_graph(AlwaysBad(), {**base, "tau_redo": 0.5}), _contrasted(), "b")
    rev = run_one(build_graph(AlwaysBad(), {**base, "tau_redo": 1.01}), _contrasted(), "c")   # fake risk is 1.0
    assert (acc["zone"], acc["status"]) == ("accept", "accepted")
    assert (redo["zone"], redo["status"]) == ("redo", "needs_human")
    assert (rev["zone"], rev["status"]) == ("review", "needs_human")
    assert any("zone -> redo" in h for h in redo["history"])


def test_frozen_config_has_ordered_zones():
    cfg = load_critic_cfg()
    assert cfg["tau_risk"] < cfg["tau_redo"] < 1 and cfg["zones"]["version"] == "v1.1"


def test_v1_1_eval_guards():
    import pytest
    from scripts.eval_v1_1 import main
    with pytest.raises(SystemExit, match="confirmed"):
        main([])
    with pytest.raises(SystemExit, match="evaluated once"):
        main(["--confirmed-v1-1"])
