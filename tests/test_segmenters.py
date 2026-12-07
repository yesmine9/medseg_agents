"""Second segmenter, mean ensemble, post-processing and the validation comparison scripts (fake models, no data)."""
import numpy as np
import pytest

from scripts.eval_postprocess import compare
from scripts.eval_segmenters import evaluate_segmenters
from src.tools.ensemble import MeanSegmenter
from src.tools.postprocess import fragment_stats, postprocess_mask


class Fixed:
    """Fake segmenter returning a fixed probability map and MC std."""
    def __init__(self, p, std=0.05):
        self.p, self.std = np.asarray(p, np.float32), std

    def segment(self, img):
        return self.p > 0.5, self.p

    def segment_mc(self, img, T=10):
        return self.p > 0.5, self.p, np.full_like(self.p, self.std)


def _square(lo=8, hi=24, n=32, v=0.9):
    p = np.zeros((n, n), np.float32); p[lo:hi, lo:hi] = v
    return p


def test_postprocess_removes_only_tiny_fragments():
    m = _square() > 0.5; m[0, 31] = True                     # 1 px vs 256 px: < 1%
    c, n, k, px = fragment_stats(m)
    assert (n, k, px) == (2, 1, 1) and not c[0, 31] and c[8:24, 8:24].all()
    assert np.array_equal(postprocess_mask(m), c) and not postprocess_mask(np.zeros((4, 4), bool)).any()


def test_postprocess_decision_rule():
    gts = [_square(8, 56, 64) > 0.5 for _ in range(20)]       # 2304 px: tiny = under 23 px
    clean = [g.copy() for g in gts]
    noisy = [g.copy() for g in gts]
    for m in noisy:                                            # 4 far 16-px false-positive specks -> HD95 worse
        m[0:4, 0:4] = m[0:4, 60:64] = m[60:64, 0:4] = m[60:64, 60:64] = True
    r = compare(noisy, gts, seed=0)
    assert r["images_changed"] == 20 and r["delta_hd95"] < 0 and r["apply_in_pipeline"]
    r0 = compare(clean, gts, seed=0)
    assert r0["images_changed"] == 0 and not r0["apply_in_pipeline"]


def test_mean_segmenter_mixture_std():
    a, b = Fixed(_square(v=0.9), 0.1), Fixed(_square(v=0.3), 0.1)
    m, p = MeanSegmenter(a, b).segment(None)
    assert np.isclose(p.max(), 0.6) and m.sum() == 256
    mask, mean, std = MeanSegmenter(a, b).segment_mc(None, 4)
    assert np.isclose(mean.max(), 0.6)
    assert np.isclose(std[10, 10], np.sqrt(0.01 + 0.3 ** 2)) and np.isclose(std[0, 0], 0.1)   # grows with disagreement


def test_evaluate_segmenters_with_fakes():
    gts = [_square() > 0.5 for _ in range(6)]
    good, bad = Fixed(_square()), Fixed(_square(8, 16))
    segs = {"A": bad, "B": good, "mean": MeanSegmenter(bad, good)}
    s, rows = evaluate_segmenters(segs, [None] * 6, gts, T=2, timing_n=2, seed=0)
    assert s["models"]["B"]["dice"] > 0.99 > s["models"]["A"]["dice"]
    d = s["paired_differences"]["B-A"]
    assert d["dice"] > 0 and d["wins"] == 6 and d["dice_ci95"][0] > 0
    assert "segment_ms" in s["models"]["A"] and s["models"]["A"]["n_params"] is None and len(rows) == 6


def test_pretrained_unet_interface(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    from src.tools.pretrained_unet import PretrainedUNet, PretrainedUNetSegmenter, checkpoint_dict
    net = PretrainedUNet(encoder_weights=None, p=0.2)
    assert isinstance(net.net.segmentation_head[0], torch.nn.Dropout2d)
    assert net(torch.rand(1, 3, 64, 64)).shape == (1, 1, 64, 64)
    ck = tmp_path / "b.pt"
    torch.save(checkpoint_dict(net, epoch=1), ck)
    seg = PretrainedUNetSegmenter(str(ck), device="cpu")
    img = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    m, p = seg.segment(img)
    assert m.shape == (256, 256) and m.dtype == bool and p.dtype == np.float32
    bn = [x for x in seg.model.modules() if isinstance(x, torch.nn.BatchNorm2d)][0]
    before = bn.running_mean.clone()
    out = seg.segment_mc(img, 3)
    assert out[-1].shape == (256, 256) and out[-1].max() > 0               # dropout active -> non-zero std
    assert torch.equal(before, bn.running_mean) and not bn.training         # BatchNorm frozen during MC passes
    assert seg.meta["encoder"] == "mobilenet_v2" and seg.meta["epoch"] == 1
