# MedSeg-Agents

**Polyp segmentation with a self-checking critic: a LangGraph multi-agent workflow that decides which masks can be
trusted and sends the others to a human.**

> **Research prototype, not a medical device.** No diagnosis, no clinical claim. Kvasir-SEG has no pixel spacing:
> all sizes are in pixels or % of the image.

## Problem
A segmentation model is wrong on some images, and it does not say which ones. Instead of chasing a higher mean Dice,
this project adds a **critic agent** that estimates, without the ground truth, how likely each predicted mask is to be
wrong (MC-Dropout uncertainty), accepts the masks it trusts and escalates the others to human review.
The question it answers: *how reliable is what the system accepts automatically?*

## Architecture

```mermaid
flowchart LR
    A[Image 256x256] --> O[Orchestrator]
    O --> S[Segmentation<br/>U-Net + MC-Dropout]
    S --> C{Critic<br/>risk = P&#40;Dice &lt; 0.7&#41;}
    C -- risk < tau --> F[Finalize]
    C -- risk >= tau --> H[Human review]
    H --> F
    F --> AN[Analysis agent<br/>measurements in px / %]
    AN --> R[Report agent<br/>template or LLM + number validator]
```

- **Segmenter**: compact U-Net (base 16, depth 4, Dropout2d), trained 120 epochs on the 700 training images.
- **Critic**: MC-Dropout (10 passes); signal `unc_ratio` = pixels with std > 0.10 / predicted area, mapped to a
  failure probability by a 1-feature logistic model. Chosen on validation as the simplest signal not worse than
  the alternatives (hand-set weights, logistic on 3 or 9 signals).
- **Analysis agent**: area, equivalent diameter, bounding box, 3x3 region, solidity, eccentricity, contour
  uncertainty. **Report agent**: deterministic template by default; optional LLM whose text is rejected if any number
  is not in the measurements.
- The ground truth never enters the agent state.

## Results

Split: 700 train / 150 validation / 150 test. Critic and threshold were fixed on validation; the test split was used
**once** (`results/v1/test_final.lock`, protocol in [docs/protocol.md](docs/protocol.md)).

### Test split (v1, single threshold, evaluated once)
<!-- BEGIN:v1-test-table -->
| Test (150 images) | N | Coverage | Dice [95% CI] | IoU | HD95 (px) | Failure rate (Dice < 0.7) |
|---|---|---|---|---|---|---|
| Accept all (B1 = B3) | 150 | 100% | 0.839 [0.809, 0.867] | 0.756 | 32.2 | 15.3% |
| B2 fixed preprocessing + U-Net | 150 | 100% | 0.672 [0.620, 0.719] | 0.575 | 49.6 | 36.7% |
| **Critic (B4), accepted** | 93 | 62% | 0.913 [0.891, 0.931] | 0.852 | 19.0 | 4.3% |
| Critic (B4), escalated | 57 | 38% | 0.717 [0.659, 0.771] | 0.598 | 53.7 | 33.3% |
| Random selection, same coverage | 93 | 62% | 0.839 [0.817, 0.861] | 0.756 | 32.0 | 15.3% |
| Oracle selection, same coverage | 93 | 62% | 0.941 | 0.889 | 11.6 | 0.0% |

Threshold tau = 0.108 (v1, fixed on validation). B3 (agents without critic) produces exactly the B1 masks: the 'base' strategy is the plain U-Net pass, so they share one row. Random selection: mean over 1000 random subsets of the same size, interval = 2.5-97.5 percentiles of the draws. Oracle: the same number of images, picked by true Dice (upper bound). **The critic does not change the mean Dice of the system; it makes what is accepted more reliable.**
<!-- END:v1-test-table -->

![Coverage vs Dice of accepted masks, test](docs/figures/test_coverage_risk.png)

<details><summary>Same table on the validation split (where tau was chosen)</summary>

<!-- BEGIN:v1-val-table -->
| Val (150 images) | N | Coverage | Dice [95% CI] | IoU | HD95 (px) | Failure rate (Dice < 0.7) |
|---|---|---|---|---|---|---|
| Accept all (B1 = B3) | 150 | 100% | 0.836 [0.807, 0.861] | 0.746 | 36.7 | 15.3% |
| B2 fixed preprocessing + U-Net | 150 | 100% | 0.638 [0.585, 0.684] | 0.538 | 54.6 | 46.0% |
| **Critic (B4), accepted** | 93 | 62% | 0.902 [0.878, 0.921] | 0.833 | 28.6 | 3.2% |
| Critic (B4), escalated | 57 | 38% | 0.728 [0.673, 0.776] | 0.604 | 50.0 | 35.1% |
| Random selection, same coverage | 93 | 62% | 0.836 [0.815, 0.860] | 0.746 | 36.6 | 15.3% |
| Oracle selection, same coverage | 93 | 62% | 0.929 | 0.869 | 21.4 | 0.0% |

Threshold tau = 0.108 (v1, fixed on validation). B3 (agents without critic) produces exactly the B1 masks: the 'base' strategy is the plain U-Net pass, so they share one row. Random selection: mean over 1000 random subsets of the same size, interval = 2.5-97.5 percentiles of the draws. Oracle: the same number of images, picked by true Dice (upper bound). **The critic does not change the mean Dice of the system; it makes what is accepted more reliable.**
<!-- END:v1-val-table -->
</details>

### v1.1: three-zone triage (added after the v1 test run)
<!-- BEGIN:v1-1-zones -->
> v1 (single threshold) was evaluated first; the two-zone rule was added afterwards, with thresholds set on validation. v1 numbers above are unchanged.

Zones: accept if risk < 0.108 (v1 threshold), redo if risk >= 0.435, review in between.

| Zone | Val N (share) | Val failure rate | Val Dice | Test N (share) | Test failure rate [Wilson 95% CI] | Test Dice |
|---|---|---|---|---|---|---|
| accept | 93 (62%) | 3.2% | 0.902 | 93 (62%) | 4.3% [2%, 11%] | 0.913 |
| review | 41 (27%) | 24.4% | 0.792 | 43 (29%) | 23.3% [13%, 38%] | 0.782 |
| redo | 16 (11%) | 62.5% | 0.564 | 14 (9%) | 64.3% [39%, 84%] | 0.518 |

Human load on test: 29% of images need a quick look, 9% a full redo, 62% are automatic. The redo zone holds 9 of the 23 test failures. The redo threshold is unstable on validation (bootstrap), so the review / redo split is a pragmatic triage, not a precise estimate.
<!-- END:v1-1-zones -->

![Three zones on validation](docs/figures/zones_val.png)

Selective-prediction metrics (AURC, AUROC at several failure definitions, operating points at 50-90% coverage):
validation in `results/selective_val.json` (used to decide), test in `results/v1_1/selective_test.json`
(reported only). On validation the frozen signal has the lowest AURC; on test it is statistically tied with
entropy, flip inconsistency and the hand-set risk, and only the number of components is clearly worse.

### Negative results (kept on purpose)
<!-- BEGIN:v1-negative -->
| Validation (150 images) | Dice |
|---|---|
| U-Net alone | 0.836 |
| Fixed preprocessing (denoise + CLAHE) + U-Net | 0.638 |
| Re-segmentation strategy `base` alone | 0.836 [0.807, 0.861] |
| Re-segmentation strategy `tta` alone | 0.841 [0.811, 0.868] |
| Re-segmentation strategy `clahe` alone | 0.758 [0.723, 0.793] |
| Critic picks the lowest-risk of the 3 attempts | 0.842 |
| Oracle picks the best attempt (uses ground truth) | 0.865 |
<!-- END:v1-negative -->

Preprocessing hurts this model, so the orchestrator uses none. The re-segmentation loop (test-time augmentation,
CLAHE) does not pay off: the critic cannot pick the better attempt reliably, so the loop is disabled
(`max_retries = 0`) and the system accepts or escalates after one pass.

## Limitations
- **Confident errors are invisible to uncertainty.** Some failures get a low risk: the model is sure of a plausible
  region while the annotation covers a larger area (see
  [docs/figures/test_wrongly_accepted.png](docs/figures/test_wrongly_accepted.png)).
- One dataset (Kvasir-SEG), one small U-Net, 150 test images: confidence intervals are wide.
- Results are not comparable with published Kvasir-SEG numbers (different splits).

## Reproduce
```bash
python -m venv .venv && .venv\Scripts\activate          # Windows
pip install -r requirements.txt                           # CPU, enough for the tests
python -m pytest -q
# with Kvasir-SEG in data/raw/kvasir-seg/{images,masks} and a GPU build of torch:
python -m scripts.make_split
python -m scripts.collect_val && python -m scripts.calibrate_critic && python -m scripts.eval_configs
python -m scripts.v1_table && python -m scripts.make_readme_tables
streamlit run app/streamlit_app.py
```
The trained weights are versioned in `models/unet_b1.pt` (7.8 MB). Training: `python -m scripts.train_unet`
(run on a Kaggle T4).

## Data
[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) (Jha et al., MMM 2020) is not redistributed here. Download it and
place it in `data/raw/kvasir-seg/`. A few downscaled images appear in figures for illustration.
