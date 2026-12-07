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

## v2: second segmenter and arbiter (criteria written 2026-12-07, before any v2 computation on test)
Changing the segmentation model creates a new version, **v2**. The test split has already been used for v1 and
v1.1 and its failures have been seen, so:

1. Every v2 choice (encoder, architecture, hyper-parameters, number of epochs, critic signals, thresholds, zones,
   re-segmentation rule) is made on train and validation only (cross-validation inside validation when needed),
   never from test images.
2. **A priori decision criterion.** v2 becomes the main result **only if, on validation, its mean Dice is higher and
   its AURC is lower than v1, with bootstrap confidence intervals in support** (paired bootstrap, 2000 resamples,
   seed 42: the 95% CI of the Dice difference v2 - v1 is entirely above 0 and the 95% CI of the AURC difference
   v2 - v1 is entirely below 0). Otherwise v2 is shown as an additional row and **v1 remains the main result**.
3. The frozen v2 configuration (models and checkpoints with SHA-256, signals, thresholds, zone rule) is shown to the
   project owner and confirmed before any v2 computation on test. Then `scripts/eval_test.py --version v2
   --confirm-final` runs once; results go to `results/v2/`. `results/v1/` and `results/v1_1/` are never
   overwritten, and the script keeps its lock (no re-run without `--force`).
4. The README shows v1, v1.1 and v2 with their dates, the data used and the order in which they were evaluated.
