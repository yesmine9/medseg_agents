# CV bullets (English)

Generated from `results/*.json` by `python -m scripts.make_readme_tables`: do not edit the numbers by hand.
Every number is a **test** number (evaluated once) unless it says "validation". Never write "state-of-the-art".

<!-- BEGIN:cv-bullets -->
- Built a LangGraph multi-agent pipeline for colonoscopy polyp segmentation (Kvasir-SEG) in which a critic agent estimates, without ground truth, the probability that each mask is wrong (MC-Dropout uncertainty) and routes untrusted cases to human review (research prototype, not a medical device).
- On a held-out test set evaluated once (n = 150), the critic accepted 62% of images automatically with a mean Dice of 0.913 [0.891, 0.931] and a failure rate of 4.3%, versus Dice 0.839 [0.809, 0.867] and 15.3% failures when accepting everything (random selection of the same size: 0.839). The critic does not raise the mean Dice; it makes the accepted masks more reliable.
- Failure detection (Dice < 0.7) on test: AUROC 0.843 [0.748, 0.926]; 19 of 23 failures escalated. Critic signal and threshold chosen on validation with bootstrap CIs and 5-fold cross-validation; negative results (preprocessing, re-segmentation loop) kept and reported.
- Added a three-zone triage after the first test run (thresholds set on validation; v1.1): 29% of test images need a quick look and 9% a full redo, the redo zone having a 64% failure rate.
- Streamlit demo with human-in-the-loop review, code-built explanations, a report agent whose LLM output is rejected if any number is not in the measurements, CI on CPU with fake segmenters.
<!-- END:cv-bullets -->

Wording rules: say "research prototype", not "clinical tool"; say "on Kvasir-SEG (150 test images)", not a general
claim; quote confidence intervals when space allows.
