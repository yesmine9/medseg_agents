"""MedSeg-Agents demo. Run from the repo root:  streamlit run app/streamlit_app.py

Research prototype, not a medical device. No diagnosis, no clinical claim.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.app_core import (append_review, contours_overlay, coverage_at, decide, decision_reasons,  # noqa: E402
                          hardware_label, load_gt_mask, overlay, passes_label, prepare_image, read_mask_png,
                          resolve_checkpoint, review_error, risk_label, run_pipeline, save_correction, save_upload,
                          tau_slider_bounds, uncertainty_map)
from src.eval.metrics import dice as dice_score  # noqa: E402

st.set_page_config(page_title="MedSeg-Agents", layout="wide")
DISCLAIMER = ("**Research prototype, not a medical device.** Outputs are not a diagnosis and must not be used "
              "for clinical decisions. Sizes are in pixels / % of the image (Kvasir-SEG has no pixel spacing).")
ZONE_TEXT = {"accept": ("Accept", "The critic trusts this mask (risk below tau)."),
             "review": ("Review", "Quick human check: confirm or correct the mask."),
             "redo": ("Redo", "Very high risk: the mask is probably unusable and should be redone by hand.")}
LOGS = ROOT / "logs"


@st.cache_resource(show_spinner="Loading U-Net and building the agent graph...")
def load(report_engine: str):
    from src.agents.critic import load_critic_cfg
    from src.agents.graph import build_graph
    from src.tools.unet_segmenter import UNetSegmenter
    cfg = load_critic_cfg(str(ROOT / "configs/critic.json"))
    seg = UNetSegmenter(ckpt=resolve_checkpoint(ROOT))
    return build_graph(seg, cfg, report_engine=report_engine), cfg, hardware_label(seg.device)


@st.cache_data(show_spinner=False)
def example_images():
    """Validation images and masks, only if the dataset is present locally (Kvasir-SEG is not redistributed)."""
    try:
        sp = json.loads((ROOT / "data/splits.json").read_text())["val"]
        base = ROOT / "data/raw/kvasir-seg"
        imgs = {p.stem: str(p) for p in (base / "images").iterdir()}
        msks = {p.stem: str(p) for p in (base / "masks").iterdir()}
        return {s: (imgs[s], msks.get(s)) for s in sp if s in imgs}
    except (FileNotFoundError, KeyError):
        return {}


@st.cache_data(show_spinner=False)
def val_curve():
    """Validation risk / Dice of the frozen critic (results/v1), for the coverage plot of the tau slider."""
    p = ROOT / "results/v1/val_per_image.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["attempt"] == 0]
    return d["risk_v1"].to_numpy(float), d["dice"].to_numpy(float)


def coverage_plot(risk, dice, tau):
    import matplotlib.pyplot as plt
    o = np.argsort(risk, kind="stable")
    k = np.arange(1, len(o) + 1)
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.plot(100 * k / len(o), np.cumsum(dice[o]) / k, color="#257de0", lw=1.8)
    cov, d_acc = coverage_at(risk, dice, tau)
    ax.plot(100 * cov, d_acc, "o", color="#f47230", ms=7, mec="white")
    ax.set_xlabel("Coverage (%)", fontsize=8); ax.set_ylabel("Dice of accepted", fontsize=8)
    ax.set_title(f"Validation: {cov:.0%} accepted, Dice {d_acc:.3f}", fontsize=8)
    ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


st.title("MedSeg-Agents: polyp segmentation with a self-checking critic")
st.warning(DISCLAIMER, icon="⚠️")
graph, cfg = None, None
RISK_LABEL = risk_label(ROOT / "results/val_calibration.json")

with st.sidebar:
    st.header("Input")
    examples = example_images()
    sources = (["Validation example"] if examples else []) + ["Upload an image"]
    source = st.radio("Image source", sources)
    img, stem, gt_path, save_ok = None, "", None, False
    if source == "Validation example":
        names = list(examples)
        wanted = st.query_params.get("stem")             # ?stem=<name> opens an image directly (demo)
        stem = st.selectbox("Validation image", names, index=names.index(wanted) if wanted in names else 0)
        img, gt_path = prepare_image(examples[stem][0]), examples[stem][1]
    else:
        up = st.file_uploader("Endoscopy image (JPG / PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            img, stem = prepare_image(up.getvalue()), Path(up.name).stem
        save_ok = st.checkbox("Save for review", value=False,
                              help="Uploaded images are kept in memory only. Tick to store the image in logs/ "
                                   "together with your review or correction.")
    engine = st.selectbox("Report engine", ["template", "llm"],
                          help="llm needs `pip install anthropic`, credentials and MEDSEG_LLM_MODEL; "
                               "any failure falls back to the template.")
    graph, cfg, hardware = load(engine)
    st.header("Decision threshold")
    tau = st.slider("tau (accept if risk < tau)", format="%.3f", **tau_slider_bounds(cfg),
                    help=f"Default: the frozen value {cfg['tau_risk']}. The maximum stays below the redo threshold "
                         f"({cfg.get('tau_redo', float('nan')):.3f}) so the zones never overlap. Changing tau does "
                         "not re-run the model.")
    curve = val_curve()
    if curve is not None:
        st.pyplot(coverage_plot(*curve, tau), clear_figure=True)
    st.caption(f"Zones: redo if risk >= {cfg.get('tau_redo', float('nan')):.3f} (fixed on validation). "
               "Images are resized to 256x256.")

if img is None:
    st.info("Choose or upload an image in the sidebar.")
    st.stop()

key = f"{engine}:{stem}:{hash(img.tobytes())}"
if st.session_state.get("key") != key:
    with st.spinner("Running orchestrator -> segmentation -> critic -> analysis -> report..."):
        st.session_state["result"] = run_pipeline(graph, img, stem)
        st.session_state["key"] = key
        for k in ("review_saved", "correction_saved", "verdict"):
            st.session_state.pop(k, None)
res = st.session_state["result"]
custom_tau = abs(tau - cfg["tau_risk"]) > 5e-4          # half a slider step: float noise of the grid
if not custom_tau:
    tau = cfg["tau_risk"]
dec = decide(res["risk"], cfg, tau)

show_gt = False
if gt_path:
    show_gt = st.toggle("Show ground truth (validation example only; never given to the agents)",
                        value=st.query_params.get("gt") == "1")
cols = st.columns(4 if show_gt else 3)
cols[0].image(img, caption="Input (256x256)", width="stretch")
cols[1].image(overlay(img, res["mask"]), caption="Final mask", width="stretch")
cols[2].image(uncertainty_map(res["std"]), caption="MC-Dropout std (dark = uncertain, 0 to 0.3)", width="stretch")
if show_gt:
    gt = load_gt_mask(gt_path)
    cols[3].image(contours_overlay(img, res["mask"], gt), width="stretch",
                  caption=f"Ground truth (green) vs prediction (orange): Dice {dice_score(res['mask'], gt):.3f}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Critic risk score" if RISK_LABEL == "risk score" else f"Critic risk: {RISK_LABEL}", f"{res['risk']:.3f}",
          help="Calibration checked on validation (Brier score, reliability curve): results/val_calibration.json.")
m2.metric("Threshold tau" + (" (custom)" if custom_tau else ""), f"{tau:.3f}")
m3.metric("Zone", ZONE_TEXT[dec["zone"]][0])
m4.metric("Pipeline time", f"{res['seconds']:.2f} s")
m4.caption(" · ".join(x for x in (hardware, passes_label(res.get("forward_passes"), cfg, res["n_attempts"])) if x))
msg = ZONE_TEXT[dec["zone"]][1]
{"accept": st.success, "review": st.warning, "redo": st.error}[dec["zone"]](msg)
if custom_tau:
    st.caption(f"With the frozen tau ({cfg['tau_risk']:.3f}) the zone is **{res['zone']}**.")

with st.expander("Why this decision", expanded=True):
    reasons = decision_reasons(res["features"], res["measurements"], res["risk"], cfg, tau)
    st.markdown("\n".join(f"- {line}" for line in reasons))

left, right = st.columns(2)
with left:
    st.subheader("Report")
    rep = res["report"]
    st.text(rep["text"])
    if rep["engine_used"] == rep["engine_requested"]:
        st.caption(f"Engine: {rep['engine_used']}. {rep['disclaimer']}")
    else:
        st.caption(f"LLM not used ({rep['reason']}); deterministic template instead. {rep['disclaimer']}")
    st.subheader("Agent trace")
    st.code("\n".join(res["history"]), language=None, wrap_lines=True)
with right:
    st.subheader("Measurements (computed by code)")
    st.json(res["measurements"], expanded=True)

if dec["zone"] != "accept":
    st.divider()
    st.subheader("Human review")
    verdict = st.radio("Verdict on the proposed mask", ["accept", "reject"], index=None, horizontal=True,
                       key="verdict")
    comment = st.text_area("Comment" + (" (required when rejecting)" if verdict == "reject" else ""),
                           placeholder="e.g. mask misses the lower part of the region")
    reviewer = st.text_input("Reviewer (optional)")
    err = review_error(verdict, comment)
    if err and verdict is not None:
        st.caption(err)
    if st.button("Save review", disabled=err is not None, type="primary"):
        rec = append_review({**res, "zone": dec["zone"]}, verdict, comment, reviewer, tau=tau,
                            path=LOGS / "reviews.jsonl")
        if save_ok:
            save_upload(img, LOGS / "uploads")
        st.session_state["review_saved"] = rec
    if st.session_state.get("review_saved"):
        st.success(f"Review saved to logs/reviews.jsonl: {st.session_state['review_saved']['verdict']}")

    st.markdown("**Correct the mask** (optional): upload a binary PNG mask (white = region). Corrections are stored "
                "in `logs/corrections/` for a future retraining round and are never used for evaluation.")
    fixed = st.file_uploader("Corrected mask (PNG)", type=["png"], key="fixmask")
    if fixed is not None:
        try:
            fm = read_mask_png(fixed.getvalue())
            st.image(overlay(img, fm, color=(0, 184, 148)), caption="Corrected mask", width=256)
            if st.button("Save correction"):
                st.session_state["correction_saved"] = save_correction(
                    {**res, "zone": dec["zone"]}, fm, reviewer, image=img if save_ok else None,
                    root=LOGS / "corrections")
        except ValueError as e:
            st.error(str(e))
    if st.session_state.get("correction_saved"):
        st.success(f"Correction saved: logs/corrections/{st.session_state['correction_saved']['mask_file']}")
