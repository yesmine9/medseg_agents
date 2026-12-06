# Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-06 | `checkpoints/unet_b1.pt` replaced by the Kaggle 120-epoch checkpoint (md5 `bc5867da83fb0376aefc3b40bd806f25`); the old local 60-epoch file is kept as `checkpoints/unet_b1_local60ep.pt` and never used for results. | Re-evaluated both on val with `scripts/train_unet.evaluate`: Kaggle Dice 0.8359 / IoU 0.7463 / HD95 36.69 (matches the reported 0.8355 / 0.7458 / 36.70 up to GPU non-determinism); local Dice 0.8052. |
| 2026-12-06 | `reports/` and `checkpoints/` are git-ignored; final numbers go to `results/` (tracked). `reports/b1_val.json` removed from the index. | Rule 4 in `CLAUDE.md`: scratch outputs vs. final results. |
| 2026-12-06 | `configs/quality_thresholds.json` regenerated with `python -m scripts.quality_stats` (train split only) and committed. | It was referenced by `CLAUDE.md` and `src/tools/preprocess.py` but missing; without it the code silently used hard-coded defaults. |
