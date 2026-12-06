"""FINAL, ONE-SHOT evaluation on the TEST split (150 images) with the frozen critic configuration.

Guards (rule 2 of CLAUDE.md):
  * refuses to run without --confirm-final;
  * refuses to run if results/test_final.json already exists, unless --force (a re-run must be justified
    in docs/decisions.md);
  * writes results/test_final.lock BEFORE touching the test images (config md5, checkpoint md5, git commit,
    time); the lock is committed so the single run is auditable.
Nothing is fitted here: the critic weights, tau and max_retries come from configs/critic.json (val only).

Outputs: results/test_final.json, results/test_final.md, docs/figures/test_coverage_risk.png,
         docs/figures/test_wrongly_accepted.png ; scratch cache in reports/test_*.
Usage:   python -m scripts.eval_test --confirm-final
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/test_final.json")
LOCK = Path("results/test_final.lock")
FAIL_DICE = 0.7
SIGNALS = ["unc_ratio", "uncertain_ratio", "flip_dice", "entropy_fg", "std_mean_fg", "n_components",
           "std_max", "unc_img", "area_frac"]
NEGATIVE = {"flip_dice", "area_frac"}


def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_guards(confirm: bool, force: bool, out: Path = OUT) -> None:
    if not confirm:
        raise SystemExit("Refusing to run: the test split is used ONCE. Re-run with --confirm-final "
                         "after freezing configs/critic.json.")
    if out.exists() and not force:
        raise SystemExit(f"Refusing to run: {out} already exists (the test evaluation was already done). "
                         "Use --force only with a written justification in docs/decisions.md.")


def write_lock(cfg_path: str, ckpt: str, force: bool, lock: Path = LOCK) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = "unknown"
    rec = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
           "critic_config_md5": md5(cfg_path), "checkpoint": ckpt, "checkpoint_md5": md5(ckpt), "forced": force}
    lock.parent.mkdir(parents=True, exist_ok=True)
    runs = json.loads(lock.read_text())["runs"] if lock.exists() else []
    lock.write_text(json.dumps({"runs": runs + [rec]}, indent=2))
    return rec


def analyse(att: pd.DataFrame, img: pd.DataFrame, cfg: dict, n_boot: int = 2000, seed: int = 42) -> tuple:
    from sklearn.metrics import roc_auc_score

    from scripts.calibrate_critic import coverage_curve
    from src.agents.critic import hand_risk, risk_score
    from src.eval.compare import markdown_table, per_image, summarize

    rng = np.random.default_rng(seed)
    tables = per_image(att, img, cfg)
    summary = summarize(tables, n_boot, seed)
    a0 = att[att.attempt == 0].merge(img, on="stem").reset_index(drop=True)
    n = len(a0)
    y = (a0["dice"].to_numpy() < FAIL_DICE).astype(int)
    dice0 = a0["dice"].to_numpy()
    risk = np.array([risk_score(r, cfg) for r in a0.to_dict("records")])
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]

    def auc_ci(s):
        vals = [roc_auc_score(y[i], s[i]) for i in idx if 0 < y[i].sum() < n]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    scores = {"frozen critic": risk, "hand-set risk (week 3)": np.array([hand_risk(r, cfg) for r in
                                                                         a0.to_dict("records")])}
    scores.update({f"single:{f}": (-a0[f] if f in NEGATIVE else a0[f]).to_numpy(float) for f in SIGNALS})
    ablation = [{"signal": k, "auroc": float(roc_auc_score(y, s)), "auroc_ci95": auc_ci(s)}
                for k, s in scores.items()] if 0 < y.sum() < n else []

    acc = risk < cfg["tau_risk"]
    cov, accd, _ = coverage_curve(risk, dice0)
    _, orad, _ = coverage_curve(-dice0, dice0)
    curve = {f"{int(c * 100)}%": {"critic": float(accd[int(round(c * n)) - 1]), "oracle": float(orad[int(round(c * n)) - 1])}
             for c in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
    a0["tercile"] = pd.qcut(a0["gt_area_frac"], 3, labels=["small", "medium", "large"])
    terciles = []
    for t in ["small", "medium", "large"]:
        m = (a0["tercile"] == t).to_numpy()
        terciles.append({"tercile": t, "n": int(m.sum()), "failures": int(y[m].sum()),
                         "dice_attempt0": float(dice0[m].mean()), "escalation_rate": float((~acc[m]).mean()),
                         "missed_failures": int((acc[m] & (y[m] == 1)).sum()),
                         "false_alarm_rate": float((~acc[m])[y[m] == 0].mean())})
    failures = a0.assign(risk=risk, accepted=acc)[y == 1].sort_values("dice")[
        ["stem", "dice", "risk", "accepted", "gt_area_frac", "area_frac", "n_components"]]
    res = {
        "split": "test", "n_images": n, "failure_definition": f"Dice < {FAIL_DICE}", "n_failures": int(y.sum()),
        "critic": {"risk_model": cfg["risk_model"], "tau_risk": cfg["tau_risk"],
                   "max_retries": cfg["max_retries"], "threshold_rule": cfg.get("calibration", {})
                   .get("threshold_rule")},
        "configs": summary,
        "critic_auroc": ablation[0] if ablation else None,
        "signal_ablation_auroc": ablation,
        "operating_point": {"coverage": float(acc.mean()), "escalation_rate": float((~acc).mean()),
                            "dice_accepted": float(dice0[acc].mean()) if acc.any() else float("nan"),
                            "dice_escalated": float(dice0[~acc].mean()) if (~acc).any() else float("nan"),
                            "failures_caught": int((~acc & (y == 1)).sum()),
                            "failures_accepted": int((acc & (y == 1)).sum()),
                            "good_masks_escalated": int((~acc & (y == 0)).sum()),
                            "val_target_dice_accepted": cfg.get("calibration", {}).get("target_dice")},
        "coverage_curve_dice_accepted": curve,
        "small_polyp_terciles": terciles,
        "failures": failures.to_dict("records"),
    }
    return res, markdown_table(summary, "test"), (risk, dice0, y, a0, acc)


def figures(risk, dice0, y, a0, acc, tau):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.calibrate_critic import COL, _style, coverage_curve
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab, s, c, ls in [("frozen critic", risk, COL["sel"], "-"), ("oracle (sorted by true Dice)", -dice0,
                                                                     COL["grey"], "--")]:
        cov, accd, _ = coverage_curve(s, dice0)
        ax.plot(cov * 100, accd, color=c, lw=2, ls=ls, label=lab)
    ax.axhline(dice0.mean(), color=COL["grey"], lw=1, ls=":", label=f"accept all (B1 = {dice0.mean():.3f})")
    if acc.any():
        ax.plot(acc.mean() * 100, dice0[acc].mean(), "o", ms=8, color=COL["sel"], mec="white", mew=2)
        ax.annotate(f"frozen tau: {acc.mean():.0%} accepted, Dice {dice0[acc].mean():.3f}",
                    (acc.mean() * 100, dice0[acc].mean()), xytext=(20, -55), textcoords="offset points",
                    fontsize=8, arrowprops={"arrowstyle": "-", "color": COL["grey"], "lw": 0.8})
    ax.set_xlabel("Coverage (% of images accepted)"); ax.set_ylabel("Mean Dice of accepted images")
    ax.set_title(f"Coverage vs. Dice of accepted masks (TEST, n={len(dice0)})", fontsize=10)
    ax.set_xlim(0, 100); _style(ax); ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig("docs/figures/test_coverage_risk.png", dpi=150); plt.close(fig)

    worst = a0.assign(risk=risk)[acc & (y == 1)].sort_values("dice").head(4)
    if len(worst):
        from src.tools.dataset import KvasirSeg
        from src.tools.imgutils import tensor_to_uint8
        ds = KvasirSeg("test", 256)
        stems = [p[0].stem for p in ds.items]
        masks = np.load("reports/test_masks.npz")
        fig, axs = plt.subplots(len(worst), 3, figsize=(7.5, 2.6 * len(worst)), squeeze=False)
        for r, (_, w) in enumerate(worst.iterrows()):
            x, gt, _ = ds[stems.index(w["stem"])]
            im, gt = tensor_to_uint8(x), gt[0].numpy() > 0.5
            pr = np.unpackbits(masks[f"{w['stem']}__a0"])[: gt.size].reshape(gt.shape).astype(bool)
            for c, (title, m) in enumerate([("image", None), ("ground truth", gt), ("prediction", pr)]):
                ax = axs[r, c]; ax.imshow(im); ax.axis("off")
                if m is not None:
                    ax.contour(m, levels=[0.5], colors=[COL["alt"] if c == 1 else COL["hand"]], linewidths=1.5)
                ax.set_title(title if c else f"{w['stem']}\nDice {w['dice']:.2f}, risk {w['risk']:.2f}", fontsize=8)
        fig.suptitle("Failures (Dice < 0.7) accepted by the critic - TEST", fontsize=10)
        fig.tight_layout(); fig.savefig("docs/figures/test_wrongly_accepted.png", dpi=130); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    check_guards(a.confirm_final, a.force)

    from scripts.collect_val import collect
    from src.agents.critic import load_critic_cfg
    from src.app_core import resolve_checkpoint
    cfg = load_critic_cfg()
    if cfg.get("calibration", {}).get("split") != "val":
        raise SystemExit("configs/critic.json is not a frozen val calibration.")
    lock = write_lock("configs/critic.json", resolve_checkpoint(), a.force)
    print("lock written:", lock)

    collect("test", "reports/test", _allow_test=True)
    att, img = pd.read_csv("reports/test_attempts.csv"), pd.read_csv("reports/test_images.csv")
    if not img["b1_equals_attempt0"].all():
        raise SystemExit("B1 masks differ from attempt-0 masks.")
    res, md, arrays = analyse(att, img, cfg)
    res["lock"] = lock
    OUT.write_text(json.dumps(res, indent=2))
    Path("results/test_final.md").write_text(md)
    figures(*arrays, cfg["tau_risk"])
    print(md)
    print(json.dumps({k: res[k] for k in ("critic_auroc", "operating_point", "coverage_curve_dice_accepted")},
                     indent=1))


if __name__ == "__main__":
    sys.exit(main())
