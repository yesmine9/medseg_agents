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


def false_alarms_by_size(zones_val: dict, test_final: dict) -> str:
    from scripts.zones_val import wilson
    val = {r["group"]: r for r in zones_val["false_alarms"]["gt_size_tercile"]}
    test = {r["tercile"]: r for r in test_final["small_polyp_terciles"]}
    lines = ["| Ground-truth polyp size (tercile) | Val: good masks escalated | Test: good masks escalated |",
             "|---|---|---|"]
    for t in ("small", "medium", "large"):
        v, s = val[t], test[t]
        good = s["n"] - s["failures"]
        k = int(round(s["false_alarm_rate"] * good))
        cv, ct = v["ci95_wilson"], wilson(k, good)
        lines.append(f"| {t} | {v['false_alarms']}/{v['good_masks']} = {v['false_alarm_rate']:.0%} "
                     f"[{cv[0]:.0%}, {cv[1]:.0%}] | {k}/{good} = {k / good:.0%} [{ct[0]:.0%}, {ct[1]:.0%}] |")
    comp = {r["group"]: r for r in zones_val["false_alarms"]["n_components"]}
    parts = ", ".join(f"{g} component{'s' if g != '1' else ''}: {comp[g]['false_alarm_rate']:.0%}"
                      for g in ("1", "2", "3+") if g in comp)
    return "\n".join(lines) + (f"\n\nGroups hold about 40 good masks each (Wilson 95% intervals in brackets), so the "
                               f"size effect is uncertain. On validation, fragmentation is the stronger factor "
                               f"({parts}).\n")


ANNOTATION_NOTES = {   # qualitative observations from the figure; numbers below are generated
    "ck2bxiswtxuw80838qkisqjwz": "ground truth also covers the adjacent mucosal fold; the model segments the polyp "
                                 "head only (annotation ambiguity)",
    "cju7ey10f2rvf0871bwbi9x82": "the prediction includes the polyp stalk, the ground truth does not "
                                 "(annotation ambiguity)",
    "cju3xwpgviwlx0871rwm15q7v": "an extra region is segmented next to the polyp",
    "cju2uzabhs6er0993x3aaf87p": "only part of a two-lobed polyp is segmented",
}


def wrongly_accepted(test_final: dict) -> str:
    rows = [f for f in test_final["failures"] if f["accepted"]]
    lines = [f"Test failures accepted by the critic: {len(rows)} of {test_final['n_failures']}.", "",
             "| Image | Dice | Critic risk | Observation |", "|---|---|---|---|"]
    for f in sorted(rows, key=lambda r: r["dice"]):
        lines.append(f"| `{f['stem']}` | {f['dice']:.2f} | {f['risk']:.3f} | "
                     f"{ANNOTATION_NOTES.get(f['stem'], '')} |")
    return "\n".join(lines) + "\n"


def risk_calibration(cal: dict) -> str:
    o, i = cal["out_of_fold"], cal["in_sample_frozen_v1"]
    c = lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]"  # noqa: E731
    verdict = ("passes the calibration check fixed in advance, so the app shows it as P(Dice < 0.7)"
               if cal["calibrated"] else "fails the calibration check fixed in advance, so the app calls it a "
               "risk score, not a probability")
    return (f"Validation, out of fold ({o['n']} images, {o['failures']} failures): Brier score {o['brier']:.3f} vs "
            f"{o['brier_base_rate']:.3f} for the base rate (skill {o['brier_skill']:.2f} {c(o['brier_skill_ci95'])}), "
            f"calibration slope {o['calibration_slope']:.2f} {c(o['calibration_slope_ci95'])}, mean risk minus "
            f"failure rate {o['citl']:+.3f} {c(o['citl_ci95'])}, ECE {o['ece']:.3f} ({len(o['bins'])} equal-count "
            f"bins). In sample (frozen model, optimistic): Brier {i['brier']:.3f}. The risk {verdict}. With "
            f"{o['failures']} failures the intervals are wide: this does not show the risk is calibrated on new "
            "data, only that validation does not contradict it.\n")


def cv_bullets(tbl: dict, test_final: dict, zones: dict | None) -> str:
    t = {r["row"]: r for r in tbl["test"]["rows"]}
    acc, allr, rnd = t["Critic (B4), accepted"], t["Accept all (B1 = B3)"], t["Random selection, same coverage"]
    au, op = test_final["critic_auroc"], test_final["operating_point"]
    out = [
        "- Built a LangGraph multi-agent pipeline for colonoscopy polyp segmentation (Kvasir-SEG) in which a critic "
        "agent estimates, without ground truth, the probability that each mask is wrong (MC-Dropout uncertainty) "
        "and routes untrusted cases to human review (research prototype, not a medical device).",
        f"- On a held-out test set evaluated once (n = {tbl['test']['n_images']}), the critic accepted "
        f"{acc['coverage']:.0%} of images automatically with a mean Dice of {_ci(acc, 'dice')} and a failure rate "
        f"of {acc['failure_rate']:.1%}, versus Dice {_ci(allr, 'dice')} and {allr['failure_rate']:.1%} failures when "
        f"accepting everything (random selection of the same size: {rnd['dice']:.3f}). The critic does not raise "
        "the mean Dice; it makes the accepted masks more reliable.",
        f"- Failure detection (Dice < 0.7) on test: AUROC {_ci(au, 'auroc')}; {op['failures_caught']} of "
        f"{test_final['n_failures']} failures escalated. Critic signal and threshold chosen on validation with "
        "bootstrap CIs and 5-fold cross-validation; negative results (preprocessing, re-segmentation loop) kept "
        "and reported.",
    ]
    if zones:
        z = {r["zone"]: r for r in zones["test"]["zones"]}
        out.append(f"- Added a three-zone triage after the first test run (thresholds set on validation; v1.1): "
                   f"{z['review']['share']:.0%} of test images need a quick look and {z['redo']['share']:.0%} a full "
                   f"redo, the redo zone having a {z['redo']['failure_rate']:.0%} failure rate.")
    out.append("- Streamlit demo with human-in-the-loop review, code-built explanations, a report agent whose "
               "LLM output is rejected if any number is not in the measurements, CI on CPU with fake segmenters.")
    return "\n".join(out) + "\n"


def render_all() -> dict:
    tbl = json.loads((ROOT / "results/v1_table.json").read_text())
    tf = json.loads((ROOT / "results/v1/test_final.json").read_text())
    vc = json.loads((ROOT / "results/v1/val_critic.json").read_text())
    sections = {"v1-test-table": main_table(tbl, "test"), "v1-val-table": main_table(tbl, "val"),
                "claude-results": claude_results(tbl, tf, vc),
                "v1-negative": negative_results(json.loads((ROOT / "results/v1/val_configs.json").read_text()), vc)}
    zv = ROOT / "results/zones_val.json"
    if zv.exists():
        sections["false-alarms"] = false_alarms_by_size(json.loads(zv.read_text()), tf)
    sections["wrongly-accepted"] = wrongly_accepted(tf)
    cal = ROOT / "results/val_calibration.json"
    if cal.exists():
        sections["risk-calibration"] = risk_calibration(json.loads(cal.read_text()))
    zt = ROOT / "results/v1_1/zones_test.json"
    sections["cv-bullets"] = cv_bullets(tbl, tf, json.loads(zt.read_text()) if zt.exists() else None)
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
    for f in (ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "docs/cv_bullets.md"):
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
