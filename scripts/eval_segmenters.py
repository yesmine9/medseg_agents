"""Compare the segmenters on VALIDATION: compact U-Net (A), pretrained-encoder U-Net (B), mean of both.

Per model: Dice, IoU, HD95 with bootstrap 95% CIs, paired differences (B - A, mean - A, mean - B) with paired
bootstrap CIs, latency (median ms per image for segment() and for segment_mc(T)), number of parameters, file size.
No test image is read.
Outputs: results/val_segmenters.json, reports/val_segmenters_per_image.csv
Usage:   python -m scripts.eval_segmenters [--ckpt-a models/unet_b1.pt] [--ckpt-b checkpoints/unet_pretrained.pt]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.eval.metrics import dice, hd95, iou
from src.tools.ensemble import MeanSegmenter

SEED, B_BOOT = 42, 2000
PAIRS = (("B", "A"), ("mean", "A"), ("mean", "B"))


def _ci(v, rng, n_boot=B_BOOT):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def n_params(seg) -> int | None:
    if isinstance(seg, MeanSegmenter):
        a, b = n_params(seg.a), n_params(seg.b)
        return a + b if a is not None and b is not None else None
    m = getattr(seg, "model", None)
    return int(sum(p.numel() for p in m.parameters())) if m is not None and hasattr(m, "parameters") else None


def latency_ms(seg, images, T: int, n: int, warmup: int = 3) -> dict:
    imgs = images[:max(n, 1)]
    for im in imgs[:warmup]:
        seg.segment(im)
        seg.segment_mc(im, T)
    t1, t2 = [], []
    for im in imgs:
        t = time.perf_counter(); seg.segment(im); t1.append(time.perf_counter() - t)
        t = time.perf_counter(); seg.segment_mc(im, T); t2.append(time.perf_counter() - t)
    return {"segment_ms": 1000 * float(np.median(t1)), f"segment_mc_T{T}_ms": 1000 * float(np.median(t2)),
            "n_images_timed": len(imgs)}


def evaluate_segmenters(segs: dict, images: list, gts: list, T: int = 10, timing_n: int = 30,
                        seed: int = SEED) -> tuple:
    """segs: name -> segmenter. Returns (summary dict, per-image rows)."""
    rows = []
    for i, (im, g) in enumerate(zip(images, gts)):
        r = {"i": i}
        for name, s in segs.items():
            m = np.asarray(s.segment(im)[0], bool)
            r.update({f"{name}_dice": dice(m, g), f"{name}_iou": iou(m, g), f"{name}_hd95": hd95(m, g)})
        rows.append(r)
    col = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    rng = np.random.default_rng(seed)
    models = {}
    for name, s in segs.items():
        models[name] = {"dice": float(col(f"{name}_dice").mean()), "dice_ci95": _ci(col(f"{name}_dice"), rng),
                        "iou": float(col(f"{name}_iou").mean()), "iou_ci95": _ci(col(f"{name}_iou"), rng),
                        "hd95": float(np.nanmean(col(f"{name}_hd95"))), "hd95_ci95": _ci(col(f"{name}_hd95"), rng),
                        "failures_dice_lt_0_7": int((col(f"{name}_dice") < 0.7).sum()),
                        "n_params": n_params(s), **(latency_ms(s, images, T, timing_n) if timing_n else {})}
    diffs = {}
    for x, y in PAIRS:
        if x in segs and y in segs:
            dd, dh = col(f"{x}_dice") - col(f"{y}_dice"), col(f"{x}_hd95") - col(f"{y}_hd95")
            diffs[f"{x}-{y}"] = {"dice": float(dd.mean()), "dice_ci95": _ci(dd, rng),
                                 "hd95": float(np.nanmean(dh)), "hd95_ci95": _ci(dh, rng),
                                 "wins": int((dd > 0).sum()), "losses": int((dd < 0).sum())}
    return {"n_images": len(rows), "mc_T": T, "models": models, "paired_differences": diffs}, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", default=None, help="compact U-Net (default: models/unet_b1.pt)")
    ap.add_argument("--ckpt-b", default="checkpoints/unet_pretrained.pt")
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--timing-n", type=int, default=30)
    ap.add_argument("--out", default="results/val_segmenters.json")
    a = ap.parse_args(argv)

    import hashlib
    import pandas as pd
    import torch
    from src.app_core import resolve_checkpoint
    from src.tools.dataset import KvasirSeg
    from src.tools.imgutils import tensor_to_uint8
    from src.tools.pretrained_unet import PretrainedUNetSegmenter
    from src.tools.unet_segmenter import UNetSegmenter

    ck_a = a.ckpt_a or resolve_checkpoint(".")
    A, B = UNetSegmenter(ck_a), PretrainedUNetSegmenter(a.ckpt_b)
    segs = {"A": A, "B": B, "mean": MeanSegmenter(A, B)}
    ds = KvasirSeg("val", 256)
    images, gts, stems = [], [], []
    for i in range(len(ds)):
        x, y, stem = ds[i]
        images.append(tensor_to_uint8(x)); gts.append(y[0].numpy() > 0.5); stems.append(stem)
    torch.manual_seed(SEED)
    summary, rows = evaluate_segmenters(segs, images, gts, a.T, a.timing_n)
    files = {"A": ck_a, "B": a.ckpt_b}
    for k, f in files.items():
        summary["models"][k].update({"checkpoint": str(f), "file_mb": round(Path(f).stat().st_size / 1e6, 2),
                                     "sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest()})
    summary["models"]["A"]["name"] = "compact U-Net (base 16, depth 4), trained from scratch"
    summary["models"]["B"]["name"] = f"U-Net, ImageNet-pretrained {B.meta.get('encoder')} encoder (smp)"
    summary["models"]["mean"]["name"] = "mean of the A and B probabilities"
    summary["device"] = torch.cuda.get_device_name() if A.device == "cuda" else "CPU"
    summary["split"] = "val"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=2))
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(rows).assign(stem=stems).to_csv("reports/val_segmenters_per_image.csv", index=False)
    for k, m in summary["models"].items():
        print(f"{k:5s} Dice {m['dice']:.4f} [{m['dice_ci95'][0]:.3f}, {m['dice_ci95'][1]:.3f}]  IoU {m['iou']:.4f}  "
              f"HD95 {m['hd95']:.1f}  fails {m['failures_dice_lt_0_7']}  {m.get('segment_ms', 0):.1f} ms / "
              f"{m.get(f'segment_mc_T{a.T}_ms', 0):.1f} ms MC  params {m['n_params']}")
    for k, d in summary["paired_differences"].items():
        print(f"{k:7s} dDice {d['dice']:+.4f} [{d['dice_ci95'][0]:+.4f}, {d['dice_ci95'][1]:+.4f}]  "
              f"dHD95 {d['hd95']:+.1f} [{d['hd95_ci95'][0]:+.1f}, {d['hd95_ci95'][1]:+.1f}]")


if __name__ == "__main__":
    main()
