# Evaluation protocol and integrity policy

## Splits
Kvasir-SEG, 1000 images: 700 train / 150 validation / 150 test (seed 42, `data/splits.json`).
Training uses train only. Every design choice (signals, normalisations, thresholds, zones, model selection)
uses the validation split, or cross-validation inside the validation split.

## The test split was used once (v1)
`scripts/eval_test.py` ran once on 2026-12-06 with the frozen v1 critic (`results/v1/test_final.lock` holds the
git commit and the md5 of the config and checkpoint). After that run the test failures were seen, so:

1. **No design decision may use the test split.** Anything new (signal, normalisation, threshold, zone rule) is
   chosen on validation / cross-validation on validation only, and written down before it is applied to test.
2. **v1 results are frozen** in `results/v1/` (copies of the v1 result files, the v1 critic config, and per-image
   tables). They are never overwritten; `results/v1/MANIFEST.json` stores their md5 and a unit test checks it.
3. **Any new rule evaluated on test is called v1.1**, is written to `results/v1_1/`, and is reported next to v1
   with the sentence: *"v1 (single threshold) was evaluated first; the two-zone rule was added afterwards, with
   thresholds set on validation."* v1.1 test numbers are not an unbiased estimate in the same sense as v1: the
   test set had already been looked at.
4. **Metrics recomputed from existing per-image data** (risk, Dice, size, critic features) do not require running
   the model on the test split again. They are computed from `results/v1/test_per_image.csv`. If some per-image
   quantity is missing, the model is **not** re-run on test without the project owner's explicit approval.
5. Ground truth never enters the agent state; it is only read by evaluation scripts (and, in the demo app, shown
   on request for validation examples only, never passed to an agent).

## Per-image data provenance
`results/v1/{val,test}_per_image.csv` were exported by `scripts/freeze_v1.py` from the cache of the single test
run (`reports/test_*`, written 2026-12-06 11:43 local time); the script checks that the cache reproduces
`results/test_final.json` exactly before exporting.
