"""Analysis agent on synthetic masks (no torch)."""
import math

import numpy as np

from src.agents.analysis import analyze_mask, grid_region
from src.agents.graph import build_graph, run_one
from tests.test_graph import FakeSeg, _contrasted


def test_square_measurements():
    m = np.zeros((100, 100), bool); m[10:30, 60:80] = True            # 20x20 square, upper-right
    a = analyze_mask(m)
    assert a["area_px"] == 400 and a["area_pct"] == 4.0
    assert a["equivalent_diameter_px"] == round(math.sqrt(1600 / math.pi), 1)
    assert a["bbox_px"] == {"x": 60, "y": 10, "width": 20, "height": 20}
    assert a["centroid_norm"] == {"x": 0.7, "y": 0.2}
    assert a["grid_region"] == "upper-right"
    assert a["solidity"] == 1.0 and a["eccentricity"] < 0.05 and a["n_regions"] == 1
    assert a["n_tiny_fragments"] == 0 and a["n_components_predicted"] == 1


def test_elongated_and_fragmented():
    m = np.zeros((100, 100), bool); m[48:52, 5:95] = True; m[80:85, 80:85] = True
    a = analyze_mask(m)
    assert a["n_regions"] == 2 and a["eccentricity"] > 0.95       # 25 px = 7% of the bar: kept
    assert a["largest_component_pct_of_mask"] > 90


def test_empty_mask():
    a = analyze_mask(np.zeros((32, 32), bool))
    assert a["empty"] and a["area_px"] == 0 and a["n_regions"] == 0


def test_contour_uncertainty():
    m = np.zeros((50, 50), bool); m[10:40, 10:40] = True
    std = np.zeros((50, 50), np.float32); std[m & ~np.pad(np.ones((28, 28), bool), 11)] = 0.4   # ring = contour
    a = analyze_mask(m, std)
    assert a["contour_uncertainty_mean_std"] == 0.4 and a["mask_uncertainty_mean_std"] < 0.4


def test_grid_and_no_physical_units():
    assert grid_region(0.5, 0.5) == "middle-center" and grid_region(0.99, 0.99) == "lower-right"
    a = analyze_mask(np.ones((10, 10), bool))
    assert not any(u in str(a) for u in ("mm", "cm"))


def test_graph_runs_analysis_for_accepted_and_escalated():
    class AlwaysBad(FakeSeg):
        def _ok(self, img): return False
    for seg in (FakeSeg(), AlwaysBad()):
        out = run_one(build_graph(seg), _contrasted(), "x")
        assert "measurements" in out and any(h.startswith("[analysis]") for h in out["history"])


def test_tiny_fragments_are_left_out_of_measurements():
    m = np.zeros((100, 100), bool); m[20:70, 20:70] = True              # 2500 px main region
    m[90, 90] = True; m[5:7, 90:92] = True                                  # 1 px and 4 px: < 1% of 2500
    a = analyze_mask(m)
    assert a["n_components_predicted"] == 3 and a["n_regions"] == 1
    assert a["n_tiny_fragments"] == 2 and a["tiny_fragments_px"] == 5
    assert a["area_px"] == 2500 and a["bbox_px"] == {"x": 20, "y": 20, "width": 50, "height": 50}
    assert analyze_mask(m, min_fragment_frac=0.0)["n_regions"] == 3      # rule can be switched off
