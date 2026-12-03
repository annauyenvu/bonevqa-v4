# External evaluation of the final system JF on GRAZPEDWRI-DX (locked before any JF prediction on this cohort)

Written 2026-12-03, before running the detectors or JF on any GRAZPEDWRI-DX image. Nothing below is tuned on this cohort.

## Cohort
- The 2,000-image sample of the earlier V4 study: `refactor_v2/reports/access_v1/external/sample.json` (seed 20261103, one image per patient, drawn from file stems and patient ids only, before any label was read). Prevalence 54.35%.
- Labels: `fracture_visible` in `raw/dataset.csv`. Subgroups pre-specified: `metal`, `cast`, `projection`.

## Frozen artifacts (SHA-256 in `frozen_artifacts.json`)
- JF checkpoints of folds 0–4 (`final_fold<f>/V4-CF_yolojoint_btxrd_r0.02`), the main joint YOLOv8 detector of each fold, and the trust-layer file of each fold.
- Proposal threshold τ(0.02) of each fold (FracAtlas model-val level, as in the internal study). Trust-layer detector signal: top class-0 score among boxes ≥ τ(0.284), as in its fitting.

## Pipeline
1. Each 16-bit PNG is scaled linearly to 8 bit over the full range (same rule as the V4 study) and canonicalized (EXIF transpose, RGB). The same 8-bit image goes to the detector and to JF.
2. Detector call identical to the internal study: imgsz 640, conf 0.001, NMS IoU 0.7, max_det 100, CPU.
3. JF input: top-3 class-0 boxes with score ≥ τ(0.02), canonical question "Is there a fracture in this X-ray?".
4. Before the cohort run, a parity check reruns the same pipeline on FracAtlas fold-0 test images and compares with the stored predictions.

## Endpoints
- Primary: AUROC and AUPRC of p(fracture), mean over the five fold checkpoints (as in the V4 study). Secondary: the five-checkpoint mean-probability ensemble.
- Sensitivity and specificity at 0.5 and at the Youden threshold of each fold chosen on FracAtlas calibration; Brier score; ECE (15 bins).
- Same-image comparisons, paired bootstrap over images (2,000 resamples, seed 20261203): JF vs V4 and vs Base (stored V4-study predictions), JF vs the detector score alone.
- Missed fractures: sensitivity on fractured images without a proposal.
- Trust layer (head_detector, 80% coverage threshold as stored): coverage, accuracy on all and on answered cases, NPV of released "no" answers.
- Detector boxes vs the dataset's `fracture` boxes (Pascal VOC): precision, recall and F1 at IoU 0.5 at the detector's own display threshold, and image hit rate at IoU 0.3.
- Results are reported whatever their direction.
