"""v1.1 evaluation on TEST of the three-zone rule (confirmed by the project owner, thresholds set on validation).

Reads results/v1/test_per_image.csv only (no model run on test). Refuses to overwrite existing v1.1 results.
Outputs: results/v1_1/zones_test.json, results/v1_1/summary.json, results/v1_1/readme_sections.json
Usage: python -m scripts.eval_v1_1 --confirmed-v1-1
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.zones_val import FAIL, wilson, zone_table
from src.agents.critic import load_critic_cfg, zone_of

OUT = Path("results/v1_1")
SENTENCE = ("v1 (single threshold) was evaluated first; the two-zone rule was added afterwards, "
            "with thresholds set on validation.")


def zones_for(d: pd.DataFrame, cfg: dict) -> dict:
    risk, dice = d["risk_v1"].to_numpy(float), d["dice"].to_numpy(float)
    rows = zone_table(risk, dice, cfg["tau_risk"], cfg["tau_redo"])
    z = np.array([zone_of(r, cfg) for r in risk])
    fail = dice < FAIL
    for r in rows:
        m = z == r["zone"]
        r["failures"] = int((fail & m).sum())
        r["good_masks"] = int((~fail & m).sum())
        r["iou"] = float(d["iou"][m].mean()) if m.any() else float("nan")
        r["hd95"] = float(np.nanmean(d["hd95"][m])) if m.any() else float("nan")
    return {"n_images": len(d), "n_failures": int(fail.sum()), "zones": rows,
            "human_load": {"automatic (accept)": rows[0]["share"], "quick look (review)": rows[1]["share"],
                           "full redo": rows[2]["share"]},
            "failures_in_redo_share": rows[2]["failures"] / max(int(fail.sum()), 1)}


def zone_markdown(val: dict, test: dict, tau_a: float, tau_r: float) -> str:
    lines = [f"> {SENTENCE} v1 numbers above are unchanged.", "",
             f"Zones: accept if risk < {tau_a:.3f} (v1 threshold), redo if risk >= {tau_r:.3f}, review in between.",
             "", "| Zone | Val N (share) | Val failure rate | Val Dice | Test N (share) | Test failure rate "
             "[Wilson 95% CI] | Test Dice |", "|---|---|---|---|---|---|---|"]
    for v, t in zip(val["zones"], test["zones"]):
        c = t["failure_rate_ci95_wilson"]
        lines.append(f"| {t['zone']} | {v['n']} ({v['share']:.0%}) | {v['failure_rate']:.1%} | {v['dice']:.3f} | "
                     f"{t['n']} ({t['share']:.0%}) | {t['failure_rate']:.1%} [{c[0]:.0%}, {c[1]:.0%}] | "
                     f"{t['dice']:.3f} |")
    hl = test["human_load"]
    lines += ["", f"Human load on test: {hl['quick look (review)']:.0%} of images need a quick look, "
                  f"{hl['full redo']:.0%} a full redo, {hl['automatic (accept)']:.0%} are automatic. "
                  f"The redo zone holds {test['zones'][2]['failures']} of the {test['n_failures']} test failures. "
                  "The redo threshold is unstable on validation (bootstrap), so the review / redo split is a "
                  "pragmatic triage, not a precise estimate."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmed-v1-1", action="store_true")
    a = ap.parse_args(argv)
    if not a.confirmed_v1_1:
        raise SystemExit("v1.1 must be confirmed by the project owner first (docs/protocol.md).")
    if (OUT / "zones_test.json").exists():
        raise SystemExit("results/v1_1/zones_test.json exists: v1.1 is evaluated once.")
    cfg = load_critic_cfg()
    if cfg.get("zones", {}).get("version") != "v1.1" or "tau_redo" not in cfg:
        raise SystemExit("configs/critic.json has no frozen v1.1 zone rule.")
    val = json.loads(Path("results/zones_val.json").read_text())
    d = pd.read_csv("results/v1/test_per_image.csv")
    d = d[d["attempt"] == 0].reset_index(drop=True)
    test = zones_for(d, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"version": "v1.1", "statement": SENTENCE,
           "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "critic_config_md5": hashlib.md5(Path("configs/critic.json").read_bytes()).hexdigest(),
           "tau_accept": cfg["tau_risk"], "tau_redo": cfg["tau_redo"], "rule_redo": cfg["zones"]["rule_redo"],
           "source": "results/v1/test_per_image.csv (no model run)",
           "val": {"zones": val["zones"], "human_load": val["human_load"]}, "test": test}
    (OUT / "zones_test.json").write_text(json.dumps(res, indent=2))
    md = zone_markdown({"zones": val["zones"]}, test, cfg["tau_risk"], cfg["tau_redo"])
    (OUT / "readme_sections.json").write_text(json.dumps({"v1-1-zones": md}, indent=2))
    from scripts.make_readme_tables import _ci  # noqa: F401  (keeps one formatting module)
    html = "<table><tr><th>Zone</th><th>Test N</th><th>Share</th><th>Failure rate</th><th>Dice</th></tr>" + "".join(
        f"<tr><td>{r['zone']}</td><td>{r['n']}</td><td>{r['share']:.0%}</td><td>{r['failure_rate']:.1%}</td>"
        f"<td>{r['dice']:.3f}</td></tr>" for r in test["zones"]) + "</table><img src='figures/zones_val.png'>"
    (OUT / "summary.json").write_text(json.dumps({"html": html}, indent=2))
    print(md)


if __name__ == "__main__":
    main()
