"""Shared mask post-processing: removal of tiny fragments.

A connected component smaller than `min_frac` (default 1%) of the largest component is a "tiny fragment".
Used by the analysis agent (measurements and report) only. Applying it to the segmentation output of the pipeline
was evaluated on validation (scripts/eval_postprocess.py -> results/val_postprocess.json): no significant change of
Dice or HD95, so the pipeline mask is left as the segmenter produced it.
"""
import numpy as np
from scipy.ndimage import label

MIN_FRAGMENT_FRAC = 0.01


def fragment_stats(mask: np.ndarray, min_frac: float = MIN_FRAGMENT_FRAC) -> tuple:
    """-> (cleaned mask, n_predicted_components, n_tiny_fragments, tiny_fragments_px)."""
    mask = np.asarray(mask, bool)
    lab, n = label(mask)
    if n == 0:
        return mask, 0, 0, 0
    sizes = np.bincount(lab.ravel())[1:]
    tiny = sizes < min_frac * sizes.max()
    keep = np.concatenate([[False], ~tiny])
    return keep[lab], int(n), int(tiny.sum()), int(sizes[tiny].sum())


def postprocess_mask(mask: np.ndarray, min_frac: float = MIN_FRAGMENT_FRAC) -> np.ndarray:
    """Mask without its tiny fragments (components < min_frac of the largest one)."""
    return fragment_stats(mask, min_frac)[0]
