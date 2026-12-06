"""Generate every results table of README.md and CLAUDE.md from results/*.json (no number typed by hand).

Sections are replaced between markers  <!-- BEGIN:name -->  and  <!-- END:name -->.
Usage: python -m scripts.make_readme_tables [--check]   (--check fails if a file is out of date, for CI)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(".")
MARK = re.compile(r"(<!-- BEGIN:(?P<name>[\w-]+) -->\n)(.*?)(<!-- END:(?P=name) -->)", re.S)


def _ci(r, key, fmt="{:.3f}"):
    c = r.get(f"{key}_ci95")
    return f"{fmt.format(r[key])} [{fmt.format(c[0])}, {fmt.format(c[1])}]" if c else fmt.format(r[key])


def main_table(tbl: dict, split: str) -> str:
    t = tbl[split]
    lines = [f"| {split.capitalize()} ({t['n_images']} images) | N | Coverage | Dice [95% CI] | IoU | HD95 (px) "
             f"| Failure rate (Dice < 0.7) |",
             "|---|---|---|---|---|---|---|"]
    for r in t["rows"]:
        name = f"**{r['row']}**" if r["row"].startswith("Critic (B4), accepted") else r["row"]
        lines.append(f"| {name} | {r['n']} | {r['coverage']:.0%} | {_ci(r, 'dice')} | {r['iou']:.3f} | "
                     f"{r['hd95']:.1f} | {r['failure_rate']:.1%} |")
    rnd = next(r for r in t["rows"] if r["row"].startswith("Random"))
    lines.append("")
    lines.append(f"Threshold tau = {t['tau']:.3f} (v1, fixed on validation). {tbl['note']} "
                 f"Random selection: mean over {rnd['n_draws']} random subsets of the same size, interval = "
                 "2.5-97.5 percentiles of the draws. Oracle: the same number of images, picked by true Dice "
                 "(upper bound). **The critic does not change the mean Dice of the system; it makes what is "
                 "accepted more reliable.**")
    return "\n".join(lines) + "\n"


def claude_results(tbl: dict, test_final: dict, val_critic: dict) -> str:
    t = {r["row"]: r for r in tbl["test"]["rows"]}
    acc, esc = t["Critic (B4), accepted"], t["Critic (B4), escalated"]
    allr, b2 = t["Accept all (B1 = B3)"], t["B2 fixed preprocessing + U-Net"]
    op, au = test_final["operating_point"], test_final["critic_auroc"]
    ch = val_critic["chosen_model"]
    return "\n".join([
        f"- Frozen v1 critic: {', '.join(ch['features'])} (logistic), tau {tbl['tau']:.3f}, no retry; rule: "
        f"{val_critic['threshold_rule']}.",
        f"- Val: critic AUROC {ch['auroc_oof']:.3f}; accepted {val_critic['operating_point_in_sample']['coverage']:.0%}"
        f" with Dice {val_critic['operating_point_in_sample']['dice_accepted']:.3f}.",
        f"- Test ({tbl['test']['n_images']} images, {tbl['test']['n_failures']} failures): accept all Dice "
        f"{_ci(allr, 'dice')}, IoU {allr['iou']:.3f}, HD95 {allr['hd95']:.1f}; B2 Dice {b2['dice']:.3f}.",
        f"- Test critic accepted {acc['n']} ({acc['coverage']:.0%}): Dice {_ci(acc, 'dice')}, IoU {acc['iou']:.3f}, "
        f"HD95 {acc['hd95']:.1f}, failure rate {acc['failure_rate']:.1%}; escalated {esc['n']}: Dice "
        f"{esc['dice']:.3f}, failure rate {esc['failure_rate']:.1%}.",
        f"- Test failures escalated {op['failures_caught']}/{test_final['n_failures']}, accepted "
        f"{op['failures_accepted']}; good masks escalated {op['good_masks_escalated']}; AUROC {_ci(au, 'auroc')}.",
    ]) + "\n"


def negative_results(val_configs: dict, val_critic: dict) -> str:
    c, r = val_configs["configs"], val_critic["retries"]
    pa = r["dice_per_attempt"]
    ci = r["dice_per_attempt_ci95"]
    lines = ["| Validation (150 images) | Dice |", "|---|---|",
             f"| U-Net alone | {c['B1/all']['dice']:.3f} |",
             f"| Fixed preprocessing (denoise + CLAHE) + U-Net | {c['B2/all']['dice']:.3f} |"]
    for s in r["strategies"]:
        lines.append(f"| Re-segmentation strategy `{s}` alone | {pa[s]:.3f} [{ci[s][0]:.3f}, {ci[s][1]:.3f}] |")
    lines += [f"| Critic picks the lowest-risk of the {len(r['strategies'])} attempts | "
              f"{r['critic_min_risk_attempt_dice']:.3f} |",
              f"| Oracle picks the best attempt (uses ground truth) | {r['oracle_best_attempt_dice']:.3f} |"]
    return "\n".join(lines) + "\n"


def render_all() -> dict:
    tbl = json.loads((ROOT / "results/v1_table.json").read_text())
    tf = json.loads((ROOT / "results/v1/test_final.json").read_text())
    vc = json.loads((ROOT / "results/v1/val_critic.json").read_text())
    sections = {"v1-test-table": main_table(tbl, "test"), "v1-val-table": main_table(tbl, "val"),
                "claude-results": claude_results(tbl, tf, vc),
                "v1-negative": negative_results(json.loads((ROOT / "results/v1/val_configs.json").read_text()), vc)}
    extra = ROOT / "results/v1_1/readme_sections.json"         # written by later blocks, if present
    if extra.exists():
        sections.update(json.loads(extra.read_text()))
    return sections


def fill(text: str, sections: dict) -> str:
    def rep(m):
        name = m.group("name")
        return m.group(1) + sections[name] + m.group(4) if name in sections else m.group(0)
    return MARK.sub(rep, text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    sections = render_all()
    stale = []
    for f in (ROOT / "README.md", ROOT / "CLAUDE.md"):
        old = f.read_text(encoding="utf-8")
        new = fill(old, sections)
        if new != old:
            stale.append(f.name)
            if not a.check:
                f.write_text(new, encoding="utf-8")
    if a.check and stale:
        sys.exit(f"out of date: {stale} (run python -m scripts.make_readme_tables)")
    print("updated" if stale else "up to date", stale)


if __name__ == "__main__":
    main()
