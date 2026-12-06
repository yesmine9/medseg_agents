"""UI-independent helpers for the Streamlit demo (importable and testable without a server or a GPU)."""
import hashlib
import math
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

SIZE = 256
REVIEW_LOG = Path("logs/reviews.jsonl")
DEFAULT_CKPTS = ("models/unet_b1.pt", "checkpoints/unet_b1.pt")


def resolve_checkpoint(root: str | Path = ".") -> str:
    """MEDSEG_CKPT if set, else the versioned models/unet_b1.pt, else checkpoints/unet_b1.pt."""
    env = os.environ.get("MEDSEG_CKPT")
    for p in ([env] if env else []) + [str(Path(root) / c) for c in DEFAULT_CKPTS]:
        if p and Path(p).exists():
            return p
    raise FileNotFoundError("No U-Net checkpoint found: set MEDSEG_CKPT or add models/unet_b1.pt")


def prepare_image(data) -> np.ndarray:
    """Bytes of an uploaded file, a path, or an RGB array -> 256x256 RGB uint8 (what the agents expect)."""
    if isinstance(data, (bytes, bytearray, io.BytesIO)):
        buf = np.frombuffer(data.getvalue() if isinstance(data, io.BytesIO) else data, np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("unreadable image file")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(data, (str, Path)):
        img = cv2.cvtColor(cv2.imread(str(data)), cv2.COLOR_BGR2RGB)
    else:
        img = np.asarray(data)
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        img = img[..., :3]
    img = img.astype(np.uint8) if img.dtype != np.uint8 else img
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def image_id(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()[:12]


def run_pipeline(graph, img: np.ndarray, stem: str = "") -> dict:
    """Runs the agent graph and keeps what the UI shows (arrays + JSON-friendly fields)."""
    t0 = time.perf_counter()
    out = graph.invoke({"image": img, "stem": stem, "attempt": 0, "history": [], "attempts": []})
    return {"stem": stem, "image_id": image_id(img), "status": out["status"], "risk": float(out["risk"]),
            "zone": out.get("zone"), "features": out["best"]["features"],
            "mask": out["final_mask"], "std": out.get("final_std"), "history": out["history"],
            "measurements": out["measurements"], "report": out["report"],
            "n_attempts": len(out["attempts"]), "forward_passes": out.get("forward_passes"),
            "seconds": time.perf_counter() - t0}


def hardware_label(device: str) -> str:
    """'GPU NVIDIA GeForce RTX 3050 ... (cuda)' or 'CPU', from the segmenter's torch device."""
    if str(device).startswith("cuda"):
        try:
            import torch
            return f"GPU {torch.cuda.get_device_name(torch.device(device))}"
        except Exception:               # noqa: BLE001  (label only, never blocks the app)
            return "GPU (cuda)"
    return "CPU"


def passes_label(n: int | None, cfg: dict, n_attempts: int = 1) -> str:
    if not n:
        return ""
    t = int(cfg["mc_T"])
    if n_attempts == 1 and n == t + 2:
        return f"{n} forward passes (1 plain + 1 flipped + {t} MC-Dropout)"
    return f"{n} forward passes over {n_attempts} attempt(s)"


# ---------------------------------------------------------------- tau slider and risk label
def tau_slider_bounds(cfg: dict, step: float = 0.001, lo: float = 0.01, hi: float = 0.95) -> dict:
    """Slider grid that contains the frozen tau EXACTLY (default value) and stays strictly below tau_redo,
    so that the accept zone can never overlap the redo zone."""
    tau = float(cfg["tau_risk"])
    top = min(hi, cfg["tau_redo"]) if cfg.get("tau_redo") is not None else hi
    k_lo = math.floor((tau - lo) / step + 1e-9)
    k_hi = math.ceil((top - tau) / step - 1e-9) - 1
    while k_hi > 0 and tau + k_hi * step >= top:
        k_hi -= 1
    return {"min_value": tau - k_lo * step, "max_value": tau + max(k_hi, 0) * step, "value": tau, "step": step}


def risk_label(path: str | Path = "results/val_calibration.json") -> str:
    """'P(Dice < 0.7)' only if the validation calibration check passed, else 'risk score'."""
    try:
        return json.loads(Path(path).read_text())["label"]
    except (FileNotFoundError, KeyError, ValueError):
        return "risk score"


def overlay(img: np.ndarray, mask: np.ndarray, color=(37, 125, 224), alpha=0.45) -> np.ndarray:
    """Mask fill + contour on the image (RGB uint8)."""
    out = img.astype(np.float32).copy()
    m = np.asarray(mask, bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, np.float32)
    out = out.astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, 1)
    return out


def uncertainty_map(std: np.ndarray | None, vmax: float = 0.3) -> np.ndarray:
    """MC-Dropout std -> RGB heat map (single-hue, light = certain, dark = uncertain)."""
    if std is None:
        return np.full((SIZE, SIZE, 3), 240, np.uint8)
    t = np.clip(np.asarray(std, np.float32) / vmax, 0, 1)[..., None]
    light, dark = np.array([235, 243, 253], np.float32), np.array([14, 61, 126], np.float32)
    return ((1 - t) * light + t * dark).astype(np.uint8)


def review_error(verdict: str | None, comment: str) -> str | None:
    """Why a review cannot be saved yet (None when it can): a verdict is required, a reject needs a comment."""
    if verdict not in ("accept", "reject"):
        return "Choose a verdict first."
    if verdict == "reject" and not comment.strip():
        return "A comment is required when the mask is rejected."
    return None


def append_review(result: dict, verdict: str, comment: str, reviewer: str = "",
                  tau: float | None = None, path: Path = REVIEW_LOG) -> dict:
    """Appends one human review to logs/reviews.jsonl (JSON lines, one record per decision)."""
    err = review_error(verdict, comment)
    if err:
        raise ValueError(err)
    rec = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stem": result.get("stem", ""), "image_id": result["image_id"], "status": result["status"],
           "critic_risk": round(result["risk"], 4), "tau_risk": tau, "zone": result.get("zone"), "verdict": verdict,
           "comment": comment.strip(), "reviewer": reviewer.strip()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


# ---------------------------------------------------------------- decision explanation (code, no LLM)
def unc_ratio_at_risk(cfg: dict, risk: float) -> float | None:
    """unc_ratio value at which the 1-feature logistic critic outputs `risk` (None for other critic models)."""
    m = cfg.get("logistic")
    if cfg.get("risk_model") != "logistic" or not m or m["features"] != ["unc_ratio"]:
        return None
    z = math.log(risk / (1 - risk))
    t = m["mean"][0] + m["scale"][0] * (z - m["intercept"]) / m["coef"][0]
    return max(math.expm1(t) / 10.0, 0.0)


def decision_reasons(features: dict, measurements: dict, risk: float, cfg: dict, tau: float) -> list:
    """Plain sentences explaining the decision, built from the critic signals only. Never empty."""
    try:
        out = [s.strip() for s in _reasons(features or {}, measurements or {}, risk, cfg, tau) if s and s.strip()]
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        out = [f"Detailed reasons unavailable ({type(e).__name__})."]
    return out or [f"Risk {risk:.3f} compared with tau = {tau:.3f}."]


def _reasons(features: dict, measurements: dict, risk: float, cfg: dict, tau: float) -> list:
    out = []
    u, u_tau = features["unc_ratio"], unc_ratio_at_risk(cfg, tau)
    if u_tau is not None:
        side = "above" if u >= u_tau else "below"
        out.append(f"Uncertain pixels (MC std > {cfg['std_thr']}) amount to {u:.2f} times the predicted area, "
                   f"{side} the {u_tau:.2f} that corresponds to the threshold tau = {tau:.3f}.")
    else:
        out.append(f"Uncertainty ratio of the mask: {u:.2f}.")
    n = features["n_components"]
    if n == 0:
        out.append("The model predicted no region at all.")
    elif n > 1:
        k = measurements.get("n_tiny_fragments", 0)
        tiny = (f" ({k} of them tiny fragment{'s' if k > 1 else ''}, under 1% of the largest, left out of the "
                "measurements)") if k else ""
        out.append(f"The mask is split into {n} separate regions{tiny}; fragmented masks fail more often on "
                   "validation.")
    else:
        out.append("The mask is a single connected region.")
    if "contour_uncertainty_mean_std" in measurements:
        out.append(f"Mean MC-Dropout standard deviation along the contour: "
                   f"{measurements['contour_uncertainty_mean_std']}.")
    a = features["area_frac"]
    if a < cfg.get("tiny_area_frac", 0.002):
        out.append(f"The predicted region is tiny ({100 * a:.2f}% of the image).")
    elif "area_pct" in measurements:                   # same number as the report (tiny fragments left out)
        out.append(f"The predicted region covers {measurements['area_pct']}% of the image.")
    else:
        out.append(f"The predicted region covers {100 * a:.1f}% of the image.")
    out.append(f"Resulting risk {risk:.3f} -> {'accepted' if risk < tau else 'sent to a human'}.")
    return out


def decide(risk: float, cfg: dict, tau: float | None = None) -> dict:
    """Decision and zone for a given risk, optionally with another tau_accept (no model re-run)."""
    from src.agents.critic import zone_of
    c = {**cfg, "tau_risk": cfg["tau_risk"] if tau is None else tau}
    if c.get("tau_redo") is not None and c["tau_redo"] <= c["tau_risk"]:
        c["tau_redo"] = None                            # slider above tau_redo: no separate redo zone
    zone = zone_of(risk, c)
    return {"status": "accepted" if zone == "accept" else "needs_human", "zone": zone}


def coverage_at(risk, dice, tau: float) -> tuple:
    """Validation coverage and mean Dice of accepted images at threshold tau."""
    risk, dice = np.asarray(risk, float), np.asarray(dice, float)
    acc = risk < tau
    return float(acc.mean()), float(dice[acc].mean()) if acc.any() else float("nan")


# ---------------------------------------------------------------- ground truth (validation examples only)
def load_gt_mask(mask_path) -> np.ndarray:
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127


def contours_overlay(img, pred, gt) -> np.ndarray:
    out = img.copy()
    for m, col in ((gt, (0, 184, 148)), (pred, (244, 114, 48))):
        cnts, _ = cv2.findContours(np.asarray(m, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, col, 2)
    return out


# ---------------------------------------------------------------- human corrections (never used to evaluate)
CORRECTIONS = Path("logs/corrections")


def read_mask_png(data: bytes) -> np.ndarray:
    m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError("unreadable mask file")
    return cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127


def save_correction(result: dict, mask: np.ndarray, reviewer: str, image: np.ndarray | None = None,
                    root: Path = CORRECTIONS) -> dict:
    """Stores a human-corrected mask (+ the image only if given, i.e. the user ticked 'save for review')."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{result.get('stem') or result['image_id']}_{ts}"
    cv2.imwrite(str(root / f"{name}_mask.png"), np.asarray(mask, np.uint8) * 255)
    img_file = None
    if image is not None:
        img_file = f"{name}_image.png"
        cv2.imwrite(str(root / img_file), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    rec = {"timestamp": ts, "stem": result.get("stem", ""), "image_id": result["image_id"],
           "critic_risk": round(result["risk"], 4), "zone": result.get("zone"), "reviewer": reviewer.strip(),
           "mask_file": f"{name}_mask.png", "image_file": img_file,
           "use": "human-corrected mask for future retraining; never used for evaluation"}
    with (root / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def save_upload(img: np.ndarray, root: Path = Path("logs/uploads")) -> str:
    """Saves an uploaded image only when the user asked for it ('save for review')."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    p = root / f"{image_id(img)}.png"
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return str(p)
