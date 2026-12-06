"""B1-B4 comparison from cached per-attempt results (shared by eval_configs on val and eval_test on test).

B1: U-Net alone.                      B2: fixed preprocessing + U-Net.
B3: agent workflow without critic (orchestrator + segmentation, always accept) == attempt 0 ('base').
B4: full system: the critic accepts or escalates with the frozen config. The B4 mask of an escalated
    image is the best attempt (lowest risk); 'accepted only' rows show what the system lets through
    without a human.
"""
import warnings

import numpy as np
import pandas as pd

from src.agents.critic import risk_score

METRICS = ("dice", "iou", "hd95")


def b4_decisions(att: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Replays the critic on cached attempts: one row per image with accepted flag, chosen attempt, risk."""
    att = att.copy()
    att["risk"] = [risk_score(r, cfg) for r in att.to_dict("records")]
    rows = []
    for stem, g in att.groupby("stem", sort=False):
        g = g.sort_values("attempt").head(cfg["max_retries"] + 1)
        ok = g[g["risk"] < cfg["tau_risk"]]
        pick = ok.iloc[0] if len(ok) else g.loc[g["risk"].idxmin()]
        rows.append({"stem": stem, "accepted": bool(len(ok)), "attempt": int(pick["attempt"]),
                     "risk": float(pick["risk"]), **{m: float(pick[m]) for m in METRICS}})
    return pd.DataFrame(rows)


def per_image(att: pd.DataFrame, img: pd.DataFrame, cfg: dict) -> dict:
    a0 = att[att["attempt"] == 0].set_index("stem")
    im = img.set_index("stem").loc[a0.index]
    b4 = b4_decisions(att, cfg).set_index("stem").loc[a0.index]
    return {
        "B1": a0[list(METRICS)],
        "B2": im[[f"b2_{m}" for m in METRICS]].set_axis(list(METRICS), axis=1),
        "B3": a0[list(METRICS)],
        "B4": b4,
    }


def _ci(vals):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(tables: dict, n_boot: int = 2000, seed: int = 42) -> dict:
    """Mean metrics with 95% bootstrap CIs (images resampled). HD95 is NaN for empty masks: nan-mean + count."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN HD95 in a resample -> NaN, dropped by _ci
        return _summarize(tables, n_boot, seed)


def _summarize(tables: dict, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(tables["B1"])
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    out = {}
    for name, t in tables.items():
        subsets = {"all": np.ones(n, bool)}
        if "accepted" in t:
            subsets["accepted"] = t["accepted"].to_numpy(bool)
        for sub, m in subsets.items():
            row = {"n": int(m.sum())}
            for k in METRICS:
                v = t[k].to_numpy(float)
                row[k] = float(np.nanmean(v[m])) if m.any() else float("nan")
                row[f"{k}_ci95"] = _ci([np.nanmean(v[i][m[i]]) if m[i].any() else np.nan for i in idx])
            row["hd95_undefined"] = int(np.isnan(t["hd95"].to_numpy(float)[m]).sum())
            if "accepted" in t and sub == "all":
                acc = t["accepted"].to_numpy(bool)
                row["coverage"] = float(acc.mean())
                row["escalation_rate"] = float(1 - acc.mean())
                row["coverage_ci95"] = _ci([acc[i].mean() for i in idx])
            out[f"{name}/{sub}"] = row
    return out


def markdown_table(summary: dict, split: str) -> str:
    label = {"B1": "B1 U-Net alone", "B2": "B2 fixed preprocessing + U-Net",
             "B3": "B3 agents, no critic (always accept)", "B4": "B4 full system"}
    lines = [f"| Configuration ({split}) | Images | Dice [95% CI] | IoU [95% CI] | HD95 px [95% CI] | Escalated |",
             "|---|---|---|---|---|---|"]
    for key, r in summary.items():
        name, sub = key.split("/")
        title = label[name] + (" - accepted only" if sub == "accepted" else "")
        esc = f"{r['escalation_rate']:.1%}" if "escalation_rate" in r else "-"
        cells = [f"{r[k]:.3f} [{r[k + '_ci95'][0]:.3f}, {r[k + '_ci95'][1]:.3f}]" if k != "hd95" else
                 f"{r[k]:.1f} [{r[k + '_ci95'][0]:.1f}, {r[k + '_ci95'][1]:.1f}]" for k in METRICS]
        lines.append(f"| {title} | {r['n']} | " + " | ".join(cells) + f" | {esc} |")
    return "\n".join(lines) + "\n"
