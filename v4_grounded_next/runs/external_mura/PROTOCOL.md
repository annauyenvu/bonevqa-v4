# Second external check of JF on MURA v1.1: specificity on normal studies and a label-shift stress test

Post hoc addition, at the user's request after the advisor's second review. Locked before any detector or VQA
prediction on a MURA image. It adds to, and does not replace, the locked GRAZPEDWRI-DX evaluation
(`../external_grazped/PROTOCOL.md`). Results are reported whatever their direction.

**Revision history.** v1 (2026-12-07 23:23) scored the fracture probability against the MURA abnormal label
(AUROC/AUPRC, sensitivity). v2 (2026-12-07, still before any prediction) withdraws those endpoints: the abnormal label
also covers degenerative change, arthritis, dislocation, hardware and soft-tissue findings, which JF was never
designed to report, so a "no fracture" answer on such a study cannot be scored as a miss; hardware also triggers the
FracAtlas hardware-fracture shortcut; and the study-level label does not say which view shows the finding. MURA is
therefore used only where its label is unambiguous for JF (normal studies) and as a stress test of the confidence
layer. No AUROC, AUPRC or sensitivity on MURA is computed or reported.

## Cohort
- MURA v1.1 `valid` split (the public held-out split): 3,197 images, 1,199 studies, 783 patients, seven
  upper-extremity regions. Normal studies: 661 (1,667 images, 493 patients). Abnormal studies: 538 (1,530 images).
- A normal study was read as normal by radiologists, so every image in it is free of fracture and bone tumor; on
  these images the correct answer to "Is there a fracture in this X-ray?" is "no".
- Images are 8-bit PNG with the longest side at most 512 px, lower resolution than FracAtlas.
- Region groups fixed in advance: regions covered by FracAtlas (hand, finger, wrist, shoulder) and not covered
  (elbow, forearm, humerus).

## Frozen artifacts (SHA-256 in `frozen_artifacts.json`)
- JF folds 0-4, the main joint YOLOv8 detector of each fold, the proposal threshold tau(0.02) and the trust-layer
  file: the same files and hashes as `../external_grazped/frozen_artifacts.json` (re-verified at run time).
- Base and V4 sealed checkpoints of the earlier V4 study and V4's own Faster R-CNN detector, called as in
  `refactor_v2/experiments/access_external_v1.py`.
- Base+statistics: the logistic fusion of Base (seed 42) with four statistics of the fold's YOLOv8, fitted per fold on
  FracAtlas calibration + model-val as in `output/ieee_access_jf_20261122/analysis/ext_fusion.py`, applied unchanged.

## Pipeline
1. Each image is read, scaled to 8 bit if stored at 16 bit (same rule as GRAZPEDWRI-DX), EXIF-transposed and stored
   as a grey PNG; the same image is converted to RGB for every model.
2. YOLOv8 call identical to the internal study (imgsz 640, conf 0.001, NMS IoU 0.7, max_det 100, CPU).
3. JF input: top-3 class-0 boxes with score >= tau(0.02), canonical question. Trust signal: top class-0 score among
   boxes >= tau(0.284). The confidence layer is used as stored (80% coverage threshold).

## Part A (primary): false alarms on normal studies
- Primary: image-level specificity of JF at 0.5 on the 1,667 normal images, mean over the five fold checkpoints.
- Paired contrasts of specificity, JF - Base, JF - Base+statistics and JF - V4, bootstrap over patients (2,000
  resamples, seed 20261208), 95% percentile intervals.
- Secondary: JF specificity at the Youden threshold of each fold chosen on FracAtlas calibration; study-level false
  alarm rate (any image of a normal study answered "yes"); share of normal images with at least one JF proposal;
  specificity by region and by region group; after the confidence layer, coverage, accuracy on answered images and
  the rate of released false "yes" answers.
- Internal reference: the same quantities on the non-fractured FracAtlas test images of each fold.

## Part B: label-shift stress test of the confidence layer (abnormal studies)
- Abnormal studies contain both fractures and findings JF does not cover, so correctness on them is not scored.
- Reported: share of images deferred, answered "yes" and released as "no" on abnormal versus normal studies, and the
  difference in deferral rate (abnormal - normal) with a patient bootstrap interval. A higher deferral rate on
  abnormal studies is the desired direction; this is a test of label shift, not a fracture-detection score.
