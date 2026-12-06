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

import streamlit as st  # noqa: E402

from src.app_core import (append_review, overlay, prepare_image, resolve_checkpoint,  # noqa: E402
                          run_pipeline, uncertainty_map)

st.set_page_config(page_title="MedSeg-Agents", layout="wide")
DISCLAIMER = ("**Research prototype, not a medical device.** Outputs are not a diagnosis and must not be used "
              "for clinical decisions. Sizes are in pixels / % of the image (Kvasir-SEG has no pixel spacing).")
STATUS_LABEL = {"accepted": "Accepted", "accepted_after_retry": "Accepted (retry)", "needs_human": "Escalated"}


@st.cache_resource(show_spinner="Loading U-Net and building the agent graph...")
def load(report_engine: str):
    from src.agents.critic import load_critic_cfg
    from src.agents.graph import build_graph
    from src.tools.unet_segmenter import UNetSegmenter
    cfg = load_critic_cfg(str(ROOT / "configs/critic.json"))
    seg = UNetSegmenter(ckpt=resolve_checkpoint(ROOT))
    return build_graph(seg, cfg, report_engine=report_engine), cfg


@st.cache_data(show_spinner=False)
def example_images():
    """Validation images, only if the dataset is present locally (Kvasir-SEG is not redistributed)."""
    try:
        sp = json.loads((ROOT / "data/splits.json").read_text())["val"]
        imgs = {p.stem: str(p) for p in (ROOT / "data/raw/kvasir-seg/images").iterdir()}
        return {s: imgs[s] for s in sp if s in imgs}
    except (FileNotFoundError, KeyError):
        return {}


st.title("MedSeg-Agents: polyp segmentation with a self-checking critic")
st.warning(DISCLAIMER, icon="⚠️")

with st.sidebar:
    st.header("Input")
    examples = example_images()
    sources = (["Validation example"] if examples else []) + ["Upload an image"]
    source = st.radio("Image source", sources)
    img, stem = None, ""
    if source == "Validation example":
        names = list(examples)
        wanted = st.query_params.get("stem")             # ?stem=<name> opens an image directly (demo)
        stem = st.selectbox("Validation image", names, index=names.index(wanted) if wanted in names else 0)
        img = prepare_image(examples[stem])
    else:
        up = st.file_uploader("Endoscopy image (JPG / PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            img, stem = prepare_image(up.getvalue()), Path(up.name).stem
    engine = st.selectbox("Report engine", ["template", "llm"],
                          help="llm needs `pip install anthropic`, credentials and MEDSEG_LLM_MODEL; "
                               "any failure falls back to the template.")
    st.caption("Images are resized to 256x256 before segmentation.")

t0 = time.perf_counter()
graph, cfg = load(engine)
if img is None:
    st.info("Choose or upload an image in the sidebar.")
    st.stop()

key = f"{engine}:{stem}:{hash(img.tobytes())}"
if st.session_state.get("key") != key:
    with st.spinner("Running orchestrator -> segmentation -> critic -> analysis -> report..."):
        st.session_state["result"] = run_pipeline(graph, img, stem)
        st.session_state["key"] = key
        st.session_state.pop("review_saved", None)
res = st.session_state["result"]

c1, c2, c3 = st.columns(3)
c1.image(img, caption="Input (256x256)", width="stretch")
c2.image(overlay(img, res["mask"]), caption="Final mask", width="stretch")
c3.image(uncertainty_map(res["std"]), caption="MC-Dropout std (dark = uncertain, scale 0 to 0.3)",
         width="stretch")

m1, m2, m3 = st.columns(3)
m1.metric("Critic risk (P(Dice < 0.7))", f"{res['risk']:.3f}")
m2.metric("Threshold tau", f"{cfg['tau_risk']:.3f}")
m3.metric("Decision", STATUS_LABEL.get(res["status"], res["status"]))
if res["status"] == "needs_human":
    st.error("The critic does not trust this mask: human review required.")
else:
    st.success("The critic accepted this mask (risk below tau).")

left, right = st.columns(2)
with left:
    st.subheader("Report")
    rep = res["report"]
    st.text(rep["text"])
    st.caption(f"engine: {rep['engine_used']} - {rep['reason']}. {rep['disclaimer']}")
    st.subheader("Agent trace")
    st.code("\n".join(res["history"]), language=None, wrap_lines=True)
with right:
    st.subheader("Measurements (computed by code)")
    st.json(res["measurements"], expanded=True)

if res["status"] == "needs_human":
    st.divider()
    st.subheader("Human review")
    with st.form("review"):
        verdict = st.radio("Verdict on the proposed mask", ["accept", "reject"], horizontal=True)
        comment = st.text_area("Comment", placeholder="e.g. mask misses the lower part of the lesion")
        reviewer = st.text_input("Reviewer (optional)")
        if st.form_submit_button("Save review"):
            rec = append_review(res, verdict, comment, reviewer, tau=cfg["tau_risk"],
                                path=ROOT / "logs/reviews.jsonl")
            st.session_state["review_saved"] = rec
    if st.session_state.get("review_saved"):
        st.success(f"Review saved to logs/reviews.jsonl: {st.session_state['review_saved']['verdict']}")

st.caption(f"Page computed in {time.perf_counter() - t0:.2f} s.")
