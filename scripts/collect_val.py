"""Run every validation image through the agent graph once and cache everything needed for calibration.

Each image goes through all 3 attempts (tau forced to -1, so nothing is accepted early). For each attempt we
store the critic features and the Dice / IoU / HD95 against the ground truth. We also store B1 (direct
segmenter call), B2 (fixed preprocessing + U-Net) and the ground-truth polyp area. The ground truth is used ONLY here, after the
graph has returned: it never enters the agent state.

Outputs (scratch, git-ignored):
  reports/val_attempts.csv   one row per (image, attempt)
  reports/val_images.csv     one row per image (B2 metrics, ground-truth area)
  reports/val_masks.npz      masks of every attempt (packed bits) for later figures / config comparisons
Usage: python -m scripts.collect_val [--split val]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.agents.graph import STRATEGIES, build_graph, run_one
from src.eval.metrics import dice, hd95, iou
from src.seed import set_seed
from src.tools.dataset import KvasirSeg
from src.tools.imgutils import tensor_to_uint8
from src.tools.preprocess import FIXED_PIPELINE, apply_pipeline
from src.tools.unet_segmenter import UNetSegmenter

K = len(STRATEGIES)


def metrics(mask, gt):
    return {"dice": dice(mask, gt), "iou": iou(mask, gt), "hd95": hd95(mask, gt)}


def collect(split: str, out_prefix: str, _allow_test: bool = False):
    """_allow_test is only set by scripts/eval_test.py, after its --confirm-final / lock-file checks."""
    if split == "test" and not _allow_test:
        raise SystemExit("collect_val refuses the test split: use scripts/eval_test.py (run once).")
    set_seed(42)
    cfg = json.load(open("configs/critic.json"))
    seg = UNetSegmenter()
    graph = build_graph(seg, {**cfg, "tau_risk": -1.0, "max_retries": K - 1})
    ds = KvasirSeg(split, 256)
    att_rows, img_rows, masks = [], [], {}
    for i in range(len(ds)):
        x, y, stem = ds[i]
        img, gt = tensor_to_uint8(x), y[0].numpy() > 0.5
        out = run_one(graph, img, stem)
        for a in out["attempts"]:
            att_rows.append({"stem": stem, "attempt": a["attempt"], "strategy": a["strategy"],
                             **a["features"], **metrics(a["mask"], gt)})
            masks[f"{stem}__a{a['attempt']}"] = np.packbits(a["mask"])
        b1 = seg.segment(img)[0]                                   # B1: U-Net alone, direct call
        masks[f"{stem}__b1"] = np.packbits(b1)
        b2 = seg.segment(apply_pipeline(img, FIXED_PIPELINE))[0]
        masks[f"{stem}__b2"] = np.packbits(b2)
        img_rows.append({"stem": stem, "gt_area_frac": float(gt.mean()),
                         "b1_equals_attempt0": bool(np.array_equal(b1, out["attempts"][0]["mask"])),
                         **{f"b2_{k}": v for k, v in metrics(b2, gt).items()}})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(ds)}", flush=True)
    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(att_rows).to_csv(f"{out_prefix}_attempts.csv", index=False)
    pd.DataFrame(img_rows).to_csv(f"{out_prefix}_images.csv", index=False)
    np.savez_compressed(f"{out_prefix}_masks.npz", **masks)
    print(f"wrote {out_prefix}_attempts.csv, _images.csv, _masks.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    collect(a.split, f"reports/{a.split}")
