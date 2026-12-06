"""UI-independent helpers for the Streamlit demo (importable and testable without a server or a GPU)."""
import hashlib
import io
import json
import os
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
    out = graph.invoke({"image": img, "stem": stem, "attempt": 0, "history": [], "attempts": []})
    return {"stem": stem, "image_id": image_id(img), "status": out["status"], "risk": float(out["risk"]),
            "mask": out["final_mask"], "std": out.get("final_std"), "history": out["history"],
            "measurements": out["measurements"], "report": out["report"],
            "n_attempts": len(out["attempts"])}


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


def append_review(result: dict, verdict: str, comment: str, reviewer: str = "",
                  tau: float | None = None, path: Path = REVIEW_LOG) -> dict:
    """Appends one human review to logs/reviews.jsonl (JSON lines, one record per decision)."""
    if verdict not in ("accept", "reject"):
        raise ValueError("verdict must be 'accept' or 'reject'")
    rec = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stem": result.get("stem", ""), "image_id": result["image_id"], "status": result["status"],
           "critic_risk": round(result["risk"], 4), "tau_risk": tau, "verdict": verdict,
           "comment": comment.strip(), "reviewer": reviewer.strip()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec
