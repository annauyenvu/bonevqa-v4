# Separating detector cues from regional image evidence in the final (JF) regime

Written 2026-12-23, before any prediction described below was computed. Post hoc with respect to the study: FracAtlas test
images have been used throughout the project, and the aggregate JF, Base and fusion results were already known. The
retrained control arms and the content interventions listed here had not been run.

## Fixed for every arm
JF recipe unchanged: joint YOLOv8s of each fold, FracAtlas training proposals cross-fitted, level r = 0.02, BTXRD training
proposals in-sample at r = 0.02, two epochs, last checkpoint, CPU, seed 42, sealed batch order. Endpoint: average precision
(AUPRC) of the canonical fracture question on FracAtlas test, mean of the five per-fold values. Paired bootstrap over
components within folds, 2,000 resamples, 95% percentile interval; 90% interval for the equivalence reading.

## Practical equivalence margin
0.02 AUPRC. It is half of the smallest gain that the study has treated as meaningful (V4 - Base = +0.040). "Equivalent" is
written only when the 90% interval of a contrast lies inside (-0.02, +0.02); otherwise the result is "not resolved" or a
difference. An interval that contains zero is not by itself read as equivalence.

## A. Retrained controls (five folds, seed 42), in this order; results are reported whatever their direction
- JF-flag: every valid region slot carries a learned constant vector: proposal presence and count, no pixels, no position.
- JF-placebo: same count and scores, boxes of the same size moved on bone, IoU 0 with every annotated lesion, in training and test.
- JF-grid: three fixed quadrants on every image, no detector signal.
Contrasts: C1 JF - JF-flag (primary: does regional content add to presence and count?), C2 JF - JF-placebo (does location add?),
C3 JF-flag - Base (value of the cue alone), C4 JF-grid - Base (value of crops without a detector signal). Holm over the four.
Training is sequential (about 2.4 h per run). An arm is reported only when all five folds are complete.

## B. Inference-only interventions on trained JF (five folds, seeds 42 and 43)
On images with a proposal: (1) constant content: each crop token replaced by the mean crop token of the fold's calibration images;
(2) grey crops; (3) crops swapped with random crops of other test images; (4) swapped with false-positive crops of normal images;
(5) swapped with crops of other images that overlap a fracture (IoU >= 0.3); (6) placebo boxes; (7) oracle location; (8) region removed.
On images without a proposal: (9) one box added at a random position on bone, no overlap with a fracture; (10) the same with constant content.
Random draws: five, averaged at the metric level. Measures: AUPRC, change in p(yes), share of answers that flip, and AUROC for
fractured versus normal among images that have a proposal (there, presence is constant and only content, count and the global image vary).

## C. Whole-image controls on all question families: blank image and swapped image (images permuted across components) for JF and Base.

## D. Strata: correct box / box off target / no box (fractured); false box / no box (normal), for JF, JF seed 43, Base, fusion.
