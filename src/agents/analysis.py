"""Analysis agent: deterministic measurements of the final mask, computed by code only.

Kvasir-SEG has no pixel spacing, so every size is in pixels or in % of the image (never mm / cm).
Values are rounded here, once: the report agent and its number validator use exactly these values.
Connected components smaller than 1% of the largest one ("tiny fragments") are removed before measuring; they are
only counted. The final mask itself is not modified (it is what the segmenter produced and what is evaluated).
"""
import numpy as np
from scipy.ndimage import binary_erosion, label
from skimage.measure import regionprops

ROWS = ("upper", "middle", "lower")
COLS = ("left", "center", "right")
MIN_FRAGMENT_FRAC = 0.01     # a component < 1% of the largest one is a tiny fragment


def drop_tiny_fragments(mask: np.ndarray, min_frac: float = MIN_FRAGMENT_FRAC) -> tuple:
    """-> (cleaned mask, n_predicted_components, n_tiny_fragments, tiny_fragments_px)."""
    mask = np.asarray(mask, bool)
    lab, n = label(mask)
    if n == 0:
        return mask, 0, 0, 0
    sizes = np.bincount(lab.ravel())[1:]
    tiny = sizes < min_frac * sizes.max()
    keep = np.concatenate([[False], ~tiny])
    return keep[lab], int(n), int(tiny.sum()), int(sizes[tiny].sum())


def grid_region(cx: float, cy: float) -> str:
    """Normalised centroid (0..1) -> cell of a 3x3 grid, e.g. 'upper-left', 'middle-center'."""
    r = ROWS[min(int(cy * 3), 2)]
    c = COLS[min(int(cx * 3), 2)]
    return f"{r}-{c}"


def analyze_mask(mask: np.ndarray, std: np.ndarray | None = None, min_fragment_frac: float = MIN_FRAGMENT_FRAC) -> dict:
    mask, n_pred, n_tiny, tiny_px = drop_tiny_fragments(mask, min_fragment_frac)
    h, w = mask.shape
    lab, n = label(mask)
    out = {"image_size_px": [int(w), int(h)], "n_regions": int(n), "n_tiny_fragments": n_tiny,
           "tiny_fragments_px": tiny_px, "n_components_predicted": n_pred, "empty": n == 0}
    if n == 0:
        return {**out, "area_px": 0, "area_pct": 0.0}
    area = int(mask.sum())
    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean() + 0.5) / w, float(ys.mean() + 0.5) / h
    sizes = np.bincount(lab.ravel())[1:]
    main = regionprops((lab == (np.argmax(sizes) + 1)).astype(np.uint8))[0]
    out.update({
        "area_px": area,
        "area_pct": round(100.0 * area / (h * w), 2),
        "equivalent_diameter_px": round(float(np.sqrt(4.0 * area / np.pi)), 1),
        "bbox_px": {"x": int(xs.min()), "y": int(ys.min()),
                    "width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1)},
        "centroid_norm": {"x": round(cx, 3), "y": round(cy, 3)},
        "grid_region": grid_region(cx, cy),
        "largest_component_pct_of_mask": round(100.0 * sizes.max() / area, 1),
        # shape descriptors of the largest component
        "solidity": round(float(main.solidity), 3),
        "eccentricity": round(float(main.eccentricity), 3),
    })
    if std is not None:
        contour = mask & ~binary_erosion(mask)
        out["contour_uncertainty_mean_std"] = round(float(np.asarray(std)[contour].mean()), 3)
        out["mask_uncertainty_mean_std"] = round(float(np.asarray(std)[mask].mean()), 3)
    return out
