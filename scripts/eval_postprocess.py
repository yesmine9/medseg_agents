"""Does removing tiny fragments (components < 1% of the largest) help the SEGMENTATION? Validation only.

Rule fixed before computing: the clean-up is applied to the pipeline output only if, on the 150 validation images
(attempt-0 masks of the frozen U-Net, paired bootstrap 2000, seed 42),
  * the mean HD95 decreases with a 95% CI of the difference entirely below 0, or the mean Dice increases with a CI
    entirely above 0,
  * and neither Dice nor HD95 gets significantly worse (CI of the difference entirely on the wrong side).
Otherwise it stays limited to the analysis agent (measurements and report).

Input:  reports/val_masks.npz (written by scripts.collect_val), validation ground truth (local Kvasir-SEG)
Output: results/val_postprocess.json
Usage:  python -m scripts.eval_postprocess
"""
import json
from pathlib import Path

import numpy as np

from src.eval.metrics import dice, hd95, iou
from src.tools.postprocess import MIN_FRAGMENT_FRAC, fragment_stats

OUT = Path("results/val_postprocess.json")
SEED, B, H, W = 42, 2000, 256, 256


def paired_ci(diff, rng, n_boot: int = B) -> list:
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def compare(raw: list, gts: list, min_frac: float = MIN_FRAGMENT_FRAC, seed: int = SEED) -> dict:
    """Per-image metrics before / after the clean-up, paired bootstrap of the differences, decision."""
    rows = []
    for m, g in zip(raw, gts):
        c, n_pred, n_tiny, px = fragment_stats(m, min_frac)
        rows.append({"dice_raw": dice(m, g), "dice_clean": dice(c, g), "iou_raw": iou(m, g), "iou_clean": iou(c, g),
                     "hd95_raw": hd95(m, g), "hd95_clean": hd95(c, g), "n_tiny": n_tiny, "tiny_px": px})
    col = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    rng = np.random.default_rng(seed)
    dd, dh = col("dice_clean") - col("dice_raw"), col("hd95_clean") - col("hd95_raw")
    ci_d, ci_h = paired_ci(dd, rng), paired_ci(dh, rng)
    helps = ci_h[1] < 0 or ci_d[0] > 0
    hurts = ci_h[0] > 0 or ci_d[1] < 0
    changed = col("n_tiny") > 0
    return {"n_images": len(rows), "min_fragment_frac": min_frac, "images_changed": int(changed.sum()),
            "tiny_fragments_total": int(col("n_tiny").sum()), "tiny_px_total": int(col("tiny_px").sum()),
            "raw": {"dice": float(col("dice_raw").mean()), "iou": float(col("iou_raw").mean()),
                    "hd95": float(np.nanmean(col("hd95_raw")))},
            "clean": {"dice": float(col("dice_clean").mean()), "iou": float(col("iou_clean").mean()),
                      "hd95": float(np.nanmean(col("hd95_clean")))},
            "delta_dice": float(dd.mean()), "delta_dice_ci95": ci_d,
            "delta_hd95": float(np.nanmean(dh)), "delta_hd95_ci95": ci_h,
            "changed_images_only": {"n": int(changed.sum()),
                                    "delta_dice": float(dd[changed].mean()) if changed.any() else 0.0,
                                    "delta_hd95": float(np.nanmean(dh[changed])) if changed.any() else 0.0},
            "helps": bool(helps), "hurts": bool(hurts), "apply_in_pipeline": bool(helps and not hurts)}


def main():
    from src.tools.dataset import KvasirSeg         # torch only here
    import pandas as pd
    M = np.load("reports/val_masks.npz")
    ds = KvasirSeg("val", 256)
    raw, gts, stems = [], [], []
    for i in range(len(ds)):
        _, y, stem = ds[i]
        raw.append(np.unpackbits(M[f"{stem}__a0"])[: H * W].reshape(H, W).astype(bool))
        gts.append(y[0].numpy() > 0.5)
        stems.append(stem)
    res = compare(raw, gts)
    ref = pd.read_csv("results/v1/val_per_image.csv").query("attempt == 0").set_index("stem")["dice"]
    res["raw_reproduces_v1_val_dice"] = bool(abs(ref.loc[stems].mean() - res["raw"]["dice"]) < 1e-9)
    res["rule"] = __doc__.split("Rule fixed before computing: ")[1].split("Input:")[0].strip()
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    main()
