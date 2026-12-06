"""Freeze the v1 results in results/v1/ (copy + per-image tables + md5 manifest). Never overwrites.

Per-image tables come from the cache written by the single test run (reports/test_*.csv, see
results/test_final.lock); the script first checks that this cache reproduces results/test_final.json exactly,
so no model is re-run on the test split.
Usage: python -m scripts.freeze_v1
"""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from src.agents.critic import load_critic_cfg, risk_score

V1 = Path("results/v1")
COPY = ["test_final.json", "test_final.md", "test_final.lock", "val_critic.json", "val_configs.json",
        "val_configs.md"]
KEEP = ["stem", "attempt", "strategy", "dice", "iou", "hd95", "area_frac", "unc_ratio", "unc_img", "n_components",
        "flip_dice", "uncertain_ratio", "std_mean_fg", "std_max", "entropy_fg"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def per_image(split: str, cfg: dict) -> pd.DataFrame:
    att = pd.read_csv(f"reports/{split}_attempts.csv")[KEEP]
    img = pd.read_csv(f"reports/{split}_images.csv")
    att["risk_v1"] = [risk_score(r, cfg) for r in att.to_dict("records")]
    return att.merge(img, on="stem", how="left")


def check_test_cache(cfg: dict) -> None:
    from scripts.eval_test import analyse
    T = json.loads(Path("results/test_final.json").read_text())
    res, _, _ = analyse(pd.read_csv("reports/test_attempts.csv"), pd.read_csv("reports/test_images.csv"), cfg)
    keys = ["configs", "critic_auroc", "operating_point", "failures", "small_polyp_terciles"]
    if any(json.loads(json.dumps(res[k])) != T[k] for k in keys):
        raise SystemExit("reports/test_* cache does not reproduce results/test_final.json: stop.")


def main():
    if V1.exists() and any(V1.iterdir()):
        raise SystemExit(f"{V1} already exists: v1 is frozen and is never overwritten.")
    cfg = load_critic_cfg()
    check_test_cache(cfg)
    V1.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        shutil.copy2(Path("results") / f, V1 / f)
    shutil.copy2("configs/critic.json", V1 / "critic_config_v1.json")
    for split in ("val", "test"):
        per_image(split, cfg).to_csv(V1 / f"{split}_per_image.csv", index=False)
    manifest = {p.name: md5(p) for p in sorted(V1.iterdir()) if p.name != "MANIFEST.json"}
    (V1 / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
