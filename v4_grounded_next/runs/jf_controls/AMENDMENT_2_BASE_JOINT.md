# Amendment 2 to PROTOCOL.md: region-free control on the joint schedule (Base-Joint)

Written 2026-12-24, before any training or prediction of this control. Post hoc with respect to the study: it answers a remark of the
supervisor on 24/12 that Base (FracAtlas questions only, 1,438-1,444 updates) and BoneVQA (FracAtlas + BTXRD, 2,832-2,838 updates) also differ
in training data and number of updates. All other results, including Base, BoneVQA and flag on the same test folds, were known.

## Model
Base itself: the region module is switched off (`vnext_enabled = false`, the only configuration key in which the sealed Base and V4 runs differ).
No box, crop, presence flag or slot reaches the network. Everything else is the BoneVQA (JF) recipe unchanged: same initial checkpoint, FracAtlas
and BTXRD questions, batch order, number of updates, optimiser, two epochs, last checkpoint, seed 42, CPU. Folds 0-4, sequential.
Before use: the sealed Base checkpoint loaded in this code must reproduce its stored test predictions.

## Analysis (fracture AUPRC of the canonical question, mean of five per-fold values; paired component bootstrap within folds, 2,000 resamples)
- B1 BoneVQA - Base-Joint (primary): gain of the region prompt at equal training data and updates.
- B2 Base-Joint - Base: effect of joint training without regions.
- B3 flag - Base-Joint: presence and count at equal training.
- B4 BoneVQA - (Base-Joint + presence), and B5 BoneVQA - (Base-Joint + S_tau): logistic fusions fitted on calibration + model-val exactly as for Base.
95% intervals; 90% intervals against the unchanged margin of 0.02. Sensitivity and specificity at 0.5 are secondary. No model selection.

## Reporting
The result is analysed once, when all five folds are complete, and is reported whatever its direction. No test result is read before that.
