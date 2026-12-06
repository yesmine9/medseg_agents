"""LangGraph workflow: orchestrator -> segment -> critic -> (accept | retry | human review) -> finalize -> analysis.

The segmenter is injected (duck typing). It must provide
  .segment(img)        -> (mask, proba)            proba: float HxW
  .segment_mc(img, T)  -> (mask, mean_p, std)      std is the LAST element (HxW); mean_p may be None
The ground truth never enters the state.
"""
import cv2
import numpy as np
from langgraph.graph import StateGraph, START, END

from .analysis import analyze_mask
from .report import build_report
from .critic import DEFAULT_CFG, critic_features, dice_bool, risk_score, zone_of
from .state import AgentState

STRATEGIES = ["base", "tta", "clahe"]   # one per attempt (0, 1, 2); base == U-Net alone


def _clahe_view(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _proba(seg, img):
    p = np.asarray(seg.segment(np.ascontiguousarray(img))[1], dtype=np.float32)
    return np.squeeze(p)


def run_attempt(seg, img, strategy, cfg):
    x = _clahe_view(img) if strategy == "clahe" else img
    p_plain = _proba(seg, x)
    p_h = np.flip(_proba(seg, np.flip(x, 1)), 1)
    if strategy == "tta":   # seule stratégie qui moyenne les vues ; base/clahe = passage simple (== U-Net seul)
        p_v = np.flip(_proba(seg, np.flip(x, 0)), 0)
        proba = np.mean([p_plain, p_h, p_v], axis=0)
    else:
        proba = p_plain
    mask = proba > 0.5
    mc = seg.segment_mc(np.ascontiguousarray(x), cfg["mc_T"])   # (mask, mean_p, std) ; std is always last
    std = np.squeeze(np.asarray(mc[-1], dtype=np.float32))
    mean_p = mc[1] if len(mc) >= 3 and mc[1] is not None else None
    mean_p = np.squeeze(np.asarray(mean_p, dtype=np.float32)) if mean_p is not None else proba
    flip_dice = dice_bool(p_plain > 0.5, p_h > 0.5)
    return mask, std, flip_dice, mean_p


def forward_passes(strategy: str, cfg: dict) -> int:
    """Network forward passes of one attempt: plain + horizontal flip (+ vertical flip for tta) + mc_T MC-Dropout."""
    return (3 if strategy == "tta" else 2) + int(cfg["mc_T"])


def build_graph(segmenter, cfg: dict | None = None, report_engine: str = "template", llm=None):
    """report_engine: 'template' (deterministic) or 'llm' (validated, falls back to the template)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}

    def orchestrator(s: AgentState):
        k = s.get("attempt", 0)
        strategy = STRATEGIES[min(k, len(STRATEGIES) - 1)]
        hist = s.get("history", []) + [f"[orchestrator] attempt {k} -> strategy '{strategy}'"]
        return {"attempt": k, "strategy": strategy, "history": hist}

    def segment(s: AgentState):
        mask, std, flip_dice, mean_p = run_attempt(segmenter, s["image"], s["strategy"], cfg)
        return {"mask": mask, "std": std, "features": critic_features(mask, std, flip_dice, cfg, mean_p)}

    def critic(s: AgentState):
        f, k = s["features"], s["attempt"]
        risk = risk_score(f, cfg)
        best = s.get("best")
        if best is None or risk < best["risk"]:
            best = {"risk": risk, "mask": s["mask"], "std": s.get("std"), "attempt": k, "features": f}
        if risk < cfg["tau_risk"]:
            decision = "accept"
        elif k < cfg["max_retries"]:
            decision = "retry"
        else:
            decision = "escalate"
        msg = (f"[critic] attempt {k}: risk={risk:.3f} (unc_ratio={f['unc_ratio']:.2f}, "
               f"flip={f['flip_dice']:.2f}, comp={f['n_components']}, area={f['area_frac']:.3f}) -> {decision}")
        att = s.get("attempts", []) + [{"attempt": k, "strategy": s["strategy"], "risk": risk,
                                        "features": f, "mask": s["mask"], "std": s.get("std")}]
        out = {"risk": risk, "decision": decision, "best": best, "attempts": att,
               "history": s["history"] + [msg]}
        if decision == "retry":
            out["attempt"] = k + 1
        return out

    def human_review(s: AgentState):
        return {"history": s["history"] + ["[human] escalated case: manual review required"]}

    def finalize(s: AgentState):
        b = s["best"]
        if s["decision"] == "escalate":
            status = "needs_human"
        else:
            status = "accepted" if b["attempt"] == 0 else "accepted_after_retry"
        zone = zone_of(b["risk"], cfg)
        n_fwd = sum(forward_passes(a["strategy"], cfg) for a in s["attempts"])
        return {"final_mask": b["mask"], "final_std": b.get("std"), "status": status, "risk": b["risk"],
                "zone": zone, "forward_passes": n_fwd, "history": s["history"] + [f"[triage] zone -> {zone}"]}

    def analysis(s: AgentState):
        m = analyze_mask(s["final_mask"], s.get("final_std"))
        msg = (f"[analysis] area {m['area_pct']}% of image, {m['n_regions']} region(s)"
               + (f" + {m['n_tiny_fragments']} tiny fragment(s) left out" if m["n_tiny_fragments"] else "")
               + (f", region {m['grid_region']}" if not m["empty"] else ", empty mask"))
        return {"measurements": m, "history": s["history"] + [msg]}

    def report(s: AgentState):
        r = build_report(s["measurements"], s["risk"], s["status"], report_engine, llm)
        msg = f"[report] engine={r['engine_used']}" + (
            f" (fallback: {r['reason']})" if r["engine_used"] != r["engine_requested"] else "")
        return {"report": r, "history": s["history"] + [msg]}

    g = StateGraph(AgentState)
    for name, fn in [("orchestrator", orchestrator), ("segment", segment), ("critic", critic),
                     ("human_review", human_review), ("finalize", finalize), ("analysis", analysis),
                     ("report", report)]:
        g.add_node(name, fn)
    g.add_edge(START, "orchestrator")
    g.add_edge("orchestrator", "segment")
    g.add_edge("segment", "critic")
    g.add_conditional_edges("critic", lambda s: s["decision"],
                            {"accept": "finalize", "retry": "orchestrator", "escalate": "human_review"})
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", "analysis")
    g.add_edge("analysis", "report")
    g.add_edge("report", END)
    return g.compile()


def run_one(graph, image: np.ndarray, stem: str = ""):
    return graph.invoke({"image": image, "stem": stem, "attempt": 0, "history": [], "attempts": []})
