# BoneVQA: detector cues and regional image evidence in fracture VQA

Reproducibility package for the article *BoneVQA: A Controlled Framework for Disentangling Detector Cues and Regional Visual Evidence in Fracture Visual Question Answering* (Uyen Dinh Bao Vu and Ngoc Quoc Ly).

**Summary.** Systems for medical visual question answering often pass detector regions to the answering model, and the gain is read as closer visual inspection. This study separates two explanations: the image content of the regions, and the signal that the detector fired. On 4,013 FracAtlas radiographs in five component-disjoint folds, detector regions raise fracture AUPRC from 0.725 to 0.846, but a region-free model that receives only the box-presence flag also reaches 0.846, and replacing the region content by a constant leaves AUPRC unchanged. Training the region-free model on the same joint schedule as BoneVQA gives 0.737. The dependence on region content grows at a looser proposal threshold. No resolved gain was found on 2,000 pediatric wrist radiographs (GRAZPEDWRI-DX). BoneVQA is a modular detector-guided architecture designed for this analysis from established components; it is not a clinical device.

The package contains the source code, the component-grouped five-fold splits and question-answer files, the analysis protocols, and the stored per-image predictions. The analysis scripts recompute the reported statistics from these predictions. Model checkpoints and raw images are not included (see [Checkpoints and images](#checkpoints-and-images)).

The repository also holds the files behind the M.S. thesis of the first author; they are listed in [`thesis_jf/README.md`](thesis_jf/README.md).

## Names

The article uses one system name, **BoneVQA**. The files keep the internal names of the experiments:

| Name in the article | Name in the files |
|---|---|
| Base (no region prompt) | `B`, `Base` |
| Initial version (Faster R-CNN detector) | `V4`, `local_real_noaux`, `A_v4_sealed_frcnn` |
| Initial version given YOLOv8s boxes at inference only (swap) | `E2_v4_sealed_yolojoint` |
| Retrained, cross-fitted Faster R-CNN proposals | `B_v4cf_frcnn` |
| Retrained, cross-fitted joint YOLOv8s proposals, r = 0.284 | `D2_v4cf_yolojoint` |
| + BTXRD questions | `J_v4cf_yolojoint_btxrd` |
| **BoneVQA** (+ proposal threshold r = 0.02) | `JF_v4cf_yolojoint_btxrd_r0.02` |
| BoneVQA, training seed 43 | `JF_s43_v4cf_yolojoint_btxrd_r0.02` |
| BoneVQA with cross-fitted BTXRD proposals, fold 0 | `JFcf_v4cf_yolojoint_btxrd_r0.02` |
| Flag model, final configuration | `JFctrl_flag` |
| Base-Joint (region-free model on the joint schedule) | `JFctrl_base` |
| Flag, grid and placebo models, initial version | `V4_flag`, `V4_grid`, `V4_placebo` |
| Base + presence | `presence` in `stats_same_boxes.json` |
| Base + S, Base + Sτ | `S` = detector statistics from all boxes, `Sτ` = the same statistics from only the boxes that BoneVQA receives (`M3` in some result files is Base + S) |

## Repository layout

The layout mirrors the original project root so that the scripts run unchanged.

| Path | Contents |
|---|---|
| `paper_access/` | Analyses and stored results of the article |
| `paper_jf/` | Further analyses used by the article: detector × training-regime factorial, same-image comparison, detector statistics and reliability (`pack1.py`), external evaluation (`ext_*.py`, `mura_*.py`), question families |
| `v4_grounded_next/vg/` | Model wrapper with leakage guard, joint FracAtlas/BTXRD stream (`joint.py`), confidence layer (`trust.py`), knowledge prompt (`kg.py`) |
| `v4_grounded_next/scripts/` | Training (`train_arm.py`, `train_joint.py`), evaluation (`eval_arm.py`, `eval_joint.py`), paired comparisons, cross-fitting, vision-language models |
| `v4_grounded_next/runs/` | Training records (`arms/`, with checkpoint SHA-256), per-image predictions (`yolo_ablation/`, `joint/`, `joint_pooled/`), proposal files (`crossfit*/`), protocols and predictions of the interventions (`jf_controls/`, `revision_v9/`), external cohorts, vision-language models |
| `v4_grounded_next/demo_jf/` | Demo service (FastAPI + YOLOv8 worker), started by `demo.sh` |
| `yolo_pilot/` | Detector training and prediction, BTXRD-VQA generator, proposal builders, run lanes, fold lists, box annotations, raw detector predictions and summary tables |
| `refactor_v2/` | Base and the initial version of the system: model code, training and evaluation scripts, tests, locked protocol (`reports/access_v1/PROTOCOL.md`), and stored predictions |
| `.evaluation_runtime/data/` | Five outer folds (TRAIN / model-validation / calibration / test QA files and component manifest), detector manifests, GRAZPEDWRI-DX metadata |
| `exp4_multiseed/`, `mandatory_experiments_20261011/` | Code and protocols of the leakage audit of the earlier pipeline |
| `thesis_jf/` | Files of the M.S. thesis ([README](thesis_jf/README.md)); `rutgon_20261222/analysis/` also holds the image-quality test of the article |
| `tools/` | `relocate.py` (rewrites the original absolute root to your clone location), clean-clone reproduction test |

## Setup

```bash
git clone <this repository> bonevqa-v4 && cd bonevqa-v4
python tools/relocate.py          # scripts keep the original absolute root; rewrite it once
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # open_clip_torch 2.26.1 loads BiomedCLIP from the Hugging Face hub
```

The scripts were run with Python 3.11 on macOS (Apple M4 Pro). BoneVQA, its flag control, Base-Joint, and the seed-42 runs of Base and of the initial version were trained on CPU. The detectors, the seed-43 controls of the initial version and the FAVP-, LaPA- and Lens-style models were trained on the MPS backend; for the VQA models among them, the gradients were checked against the CPU before each run (`mps_qualification.json`). The fine-tuned vision-language models were trained on a cloud GPU. The analysis scripts run on CPU.

## Where each result of the article comes from

Run from the repository root after `python tools/relocate.py`, with `PY=python` from the environment above; the *CPU* commands need only numpy, scipy, scikit-learn and matplotlib. Scripts named without a path are in `paper_access/analysis/`, results without a path in `paper_access/results/`. Two kinds of result are marked:

- *CPU*: recomputed from the stored per-image predictions and scripts only. No checkpoint, image or GPU is needed. These commands were rerun on a clean clone of this repository: the output was identical in the original environment, and differed from the stored values by less than 0.0001 with other library versions.
- Bootstrap: every random seed is fixed, and each contrast of the article is taken from one set of resamples. `content_controls.py` and `revision_v9_threshold.py` share 2,000 component resamples for the interventions at r = 0.02 (seed 42); `qa_location.py`, `revision_v9.py` and `revision_v9_rules.py` share 1,000 image resamples for the question-level accuracies. Intervals from different sets of resamples can differ by about 0.001 to 0.002.
- "needs images", "needs weights": the predictions themselves can be regenerated only with the public images or the model checkpoints, which are not included.

### Main article

| Result | Stored files | Command |
|---|---|---|
| Table IV, rows 1–4: leakage audit of the earlier pipeline | code and protocols in `exp4_multiseed/`, `mandatory_experiments_20261011/` | needs images and weights |
| Table IV, rows 5–7: detector proposals, lesion boxes on fractured images only, exact lesion boxes | `refactor_v2/reports/thesis_v4_checks_v1/SUMMARY.json` (`V4.reference`, `V4.annotation_leak`, `V4.iou100`) | needs images and weights |
| Table V, Fig. 6: development steps, detector alone, second seed, Holm correction over eight contrasts | `claims.json` | *CPU* `$PY -I paper_access/analysis/claims.py` |
| Table VI: models without detector output | `claims_models.json`; Base-Joint row: `base_joint.json`; vision-language models in `v4_grounded_next/runs/vlm_zeroshot/`, `runs/vlm_lora/` | *CPU* `claims_models.py`; `v4_grounded_next/scripts/vlm_zeroshot.py`, `vlm_lora_colab.py` need images and a GPU |
| Tables VII and VIII: question groups, blank and swapped images, macro-average and balanced accuracy, rule-based baseline | `qa_location.json`, `qa_audit.json`, `revision_v9.json`, `revision_v9_rules.json` | *CPU* `qa_location.py`, `qa_audit.py`, `revision_v9.py`; `revision_v9_rules.py` needs the BiomedCLIP features written by `refactor_v2/experiments/access_image_baselines_v1.py` |
| Table IX, Fig. 7: evidence models, Base + presence, Base + S and Base + Sτ (logistic regression fitted on calibration and model-val images) | `stats_same_boxes.json`, `strata_reliability.json`; Base-Joint row: `base_joint.json`, `base_joint_auroc_folds.json`, `base_joint_sens95.json` | *CPU* `stats_same_boxes.py`, `strata_reliability.py`, `base_joint.py`, `base_joint_auroc.py`, `base_joint_sens95.py` |
| Detector statistics added to every model under one protocol | `revision_v9_fusion.json`; held-out predictions in `v4_grounded_next/runs/revision_v9/preds/` | *CPU* `revision_v9_fusion.py`; the predictions come from `run_A_mobilenet.sh`, `run_A_vlm.sh`, `biomedclip_calval.py`, `jf_modelval.py` (need images or weights) |
| Table X, Fig. 8: content interventions on the trained model, five folds, two seeds | `content_controls.json`; predictions, protocol and its SHA-256 in `v4_grounded_next/runs/jf_controls/` | *CPU* `content_controls.py`; `jf_controls/interventions.py` needs images and weights |
| Table XI: flag model of the final configuration | `flag_folds_01234.json`, `flag_interim.json` (folds 0–2); predictions `yolo_ablation/fold_<f>/JFctrl_flag_*.json`; `jf_controls/AMENDMENT_1.md` | *CPU* `flag_interim.py 0,1,2,3,4`; training: `yolo_pilot/code/lane_jfctrl.sh` |
| Table XI: flag, grid and placebo models of the initial version, Holm correction | `refactor_v2/reports/access_v1/contrasts.json` | *CPU* from `refactor_v2/`: `python -m experiments.access_contrasts_v1 contrasts` |
| Table XI: Base-Joint, the region-free model on the joint schedule (24–25 December 2026, post hoc) | `base_joint.json`, `base_joint_auroc_folds.json`; predictions `yolo_ablation/fold_<f>/JFctrl_base_*.json`; protocol `jf_controls/AMENDMENT_2_BASE_JOINT.md`, deviation `AMENDMENT_2_DEVIATIONS.md` | *CPU* `base_joint.py`, `base_joint_auroc.py`; training: `yolo_pilot/code/lane_basejoint.sh` (`v4_grounded_next/scripts/base_joint.py`) needs images and weights |
| Fig. 9: region content at two proposal thresholds, five folds | `revision_v9_threshold.json`; predictions `revision_v9/preds/r284_fold<f>.json` | *CPU* `revision_v9_threshold.py`; `revision_v9/run_B.sh` needs images and weights |
| External radiographs, GRAZPEDWRI-DX (outcome stated in Section V-F of the article, detailed results only in this repository): locked evaluation with AUROC and AUPRC as primary measures (`PROTOCOL.md`, 3 December 2026) | `paper_jf/results/external_jf.json`, `v4_grounded_next/runs/external_grazped/` (protocol, hashes, predictions); `revision_v9_ext.json` (the same AUPRC recomputed, and the internal contrasts on folds 1–4) | *CPU* `paper_jf/analysis/ext_analyze.py` (the box metrics are recomputed only if `folder_structure.zip` of the dataset is in `.evaluation_runtime/data/external_grazpedwri/raw/`; otherwise the stored values are kept), `revision_v9_ext.py` |
| External radiographs, further analyses (subgroups, detector scores, boxes of either class; not in the article or the Supplementary Material) | `ext_extra.json`, `ext_agnostic_stats.json`, `grazped_*.json` | *CPU* `ext_extra.py`, `ext_agnostic_stats.py`; `ext_y1.py`, `ext_agnostic_jf.py` need images and weights |
| External radiographs, MURA normal studies: protocol and aggregate results only (not in the article) | `paper_jf/results/external_mura.json`, `v4_grounded_next/runs/external_mura/PROTOCOL.md` | `paper_jf/analysis/mura_ext.py`, `mura_analyze.py` (need MURA from its owners) |
| Table XII, selective answering | `paper_jf/results/pack1.json`, `strata_reliability.json` | *CPU* `paper_jf/analysis/pack1.py`, `strata_reliability.py` |
| Tumor questions | `btxrd_ci.json`, `revision_v9_btxrd.json` (without near-duplicates) | *CPU* `btxrd_ci.py`, `revision_v9_btxrd.py` |
| Result figures | `paper_access/figures/` (generated) | *CPU* `figs.py evidence gain mech`, `figs_v9.py threshold` |

### Supplementary Material

| Section | Stored files | Command |
|---|---|---|
| S1 grouping and near-duplicates | `strata_reliability.json`, `dup_check.json` | *CPU* `strata_reliability.py`; `dup_check.py` needs images |
| S2 detector thresholds | `yolo_pilot/runs/summary_final/summary.json`, `yolo_pilot/runs/eval/fold0_fa.json`, `yolo_pilot/runs/sweep_analysis/fold0.json` | *CPU* `python3 -I yolo_pilot/code/summary_final.py`; `eval_detectors.py`, `sweep_analysis.py report` |
| S3 content interventions, flag control, two thresholds | as for Tables X and XI and Fig. 9 | |
| S4 detector × training regime, fold 0; contrasts by fold | `paper_jf/results/regime_factorial_fold0.json`, `claims.json` | *CPU* `paper_jf/analysis/regime_factorial_fold0.py`, `claims.py` |
| S5 detector situations, matched operating points | `strata_reliability.json`, `stats_same_boxes.json` | *CPU* as for Table IX |
| S6 question templates and accuracy by type | `qa_audit.json`, `qa_location.json`, `revision_v9.json`, `revision_v9_rules.json`, `paper_jf/results/qa_families.json` | as for Tables VII and VIII |
| S7 Base-Joint | `base_joint.json`, `base_joint_auroc_folds.json` | *CPU* `base_joint.py`, `base_joint_auroc.py` |
| S8 reliability | `strata_reliability.json`, `paper_jf/results/pack1.json` | *CPU* `strata_reliability.py`, `paper_jf/analysis/pack1.py` |
| S9 image quality | `thesis_jf/rutgon_20261222/analysis/input/`, `input_ci.json` | *CPU* `python thesis_jf/rutgon_20261222/analysis/input_ci.py`; `input_run.sh` needs images and weights |
| S10 other models | `paper_jf/results/compare_methods.json`, `revision_v9_fusion.json` | *CPU* `paper_jf/analysis/compare_methods.py`, `revision_v9_fusion.py` |
| S11 tumor questions and knowledge graph | `btxrd_ci.json`, `qa_audit.json`; `v4_grounded_next/runs/joint/`, `runs/joint_pooled/`, `runs/crossfit_yolo_joint_btcf/` | *CPU* `btxrd_ci.py`; other commands in [`thesis_jf/README.md`](thesis_jf/README.md) |

`vlm_fusion.py` and `vlm_fusion.json` are kept for the record and are not used in the article: they add detector statistics to the fine-tuned vision-language models by cross-fitting inside the test fold, which uses labels of other test images.

Training settings of BoneVQA (loss, optimizer, schedule, LoRA) are in Section III-C of the article and Table S41 of the Supplementary Material; the code is `v4_grounded_next/scripts/train_joint.py` and `v4_grounded_next/vg/trainer.py`, and each run stores its configuration in `v4_grounded_next/runs/arms/`.

Protocols, with what was fixed before each prediction run, are stored next to the predictions (`PROTOCOL.md`, `AMENDMENT_1.md`, `AMENDMENT_2_BASE_JOINT.md`). The analyses of 24 December 2026 (`revision_v9*`) are exploratory, because the test folds had been used before.

`dataset.csv` of FracAtlas and of GRAZPEDWRI-DX (image-level labels, CC BY 4.0) are included unchanged because the scripts read them. The bone knowledge graph and its knowledge cards are not included: the graph is mapped to the Radiology Gamuts Ontology, whose CC BY-NC-ND license does not allow redistribution of a derived graph.

### Statistics of the initial version

Run from `refactor_v2/`. Each command reads the stored predictions and rewrites the result file in `reports/`; `git diff` should show no numeric change. `tools/repro_check.sh <this repository> <empty work dir> <python>` repeats this test for every command on a fresh export of the repository.

| Content | Command | Output |
|---|---|---|
| Five-fold results against Base, hardware-free subset, question families | `python -m experiments.access_stats_v1` | `access_v1/stats.json` |
| Seed-43 replication and retrained controls with Holm adjustment | `python -m experiments.access_contrasts_v1 contrasts` | `access_v1/contrasts.json` |
| FAVP-, LaPA- and Lens-style models | `python -m experiments.access_contrasts_v1 methods` | `access_v1/methods.json` |
| Question wording and semantic router | `python -m experiments.access_routing_v1 analyze` | `access_v1/routing/results.json` |
| Paraphrase set | `python -m experiments.access_paraphrase_analyze_v1` | `access_v1/paraphrase/results.json` |
| GRAZPEDWRI-DX | `python -m experiments.access_external_v1 analyze` | `access_v1/external/results.json` |
| Detector extension | `python -m experiments.v4_consistency_v4arm_v1` | `v4_detector_ext_v1/v4arm_full.json` |
| Availability strata and detector misses | `python -m experiments.access_availability_v1` | `access_v1/availability.json` |
| Proposal count, late fusion | `python -m experiments.access_review2_v1` | `access_v1/review2.json` |
| Proposals by fold role, permutation tests, sensitivity by detector score | `python experiments/access_review3_v1.py .. reports/access_v1/review3/posthoc.json reports/access_v1/review3/detector_scores.json` | `access_v1/review3/posthoc.json` |

Two outputs need images or checkpoints and are stored instead: detector scores of the kept proposals (`access_detector_rescore_v1.py`, `review3/detector_scores.json`) and the overlap of FracAtlas with the ROCO and PMC-VQA pretraining pools (`access_pretraining_overlap_v1.py`, `review3/pretraining_overlap.json`).

## Offline procedure for one outer fold

The steps below are what `yolo_pilot/code/lane_gpu.sh`, `lane_cpu.sh` and `lane_final.sh` run.

1. Inputs: the FracAtlas-VQA roles of fold f (TRAIN, model-val, calibration, test), BTXRD-VQA (train, val, test, external) and the lesion boxes of training images. The proposal levels were fixed once on fold 0 (step 5).
2. Train the main detector D_f on FracAtlas TRAIN and all BTXRD train images (`yolo_pilot/runs/yolo/fa_btxrd_os3[_f<f>]`, weights not included).
3. Cross-fitting, FracAtlas only: split FracAtlas TRAIN into three component-grouped inner folds (`yolo_pilot/datasets/fa_fold<f>/cf/`). Each inner detector is trained on the other two inner folds **plus all BTXRD train images**, and predicts proposals only for the FracAtlas images of its held-out inner fold.
4. With D_f, predict proposals for FracAtlas model-val, calibration and test, and for every BTXRD image (val, test, external and train). The BTXRD train proposals are therefore in-sample (`crossfit_yolo_joint_sweep/r<level>/btxrd_fold<f>/proposals_btxrd_insample.json`).
5. Display threshold per class: maximum box F1 at IoU 0.5 on model-val (`summary.json`, `detector`). Proposal levels: fracture r = 0.02 in training and inference (chosen on fold 0 model-val, `yolo_pilot/runs/sweep_analysis/`); lesion r = 0.02 in training and r = 0.10 at inference (chosen on fold 0 BTXRD val, `v4_grounded_next/runs/joint/final_btxrd_level.json`).
6. Train the answering model on FracAtlas-VQA and BTXRD-VQA (two epochs, last checkpoint): FracAtlas TRAIN images use the cross-fitted proposals of step 3 (`crossfit_yolo_joint_sweep/r0.02/fold_<f>/proposals_fold<f>.json`); BTXRD train images use the in-sample proposals of D_f from step 4 (`r0.02/btxrd_fold<f>/proposals_btxrd_insample.json`).
7. Fit the confidence layer on FracAtlas calibration and BTXRD val with the step-4 proposals at the inference levels (`v4_grounded_next/runs/joint/fold_<f>/trust_JF_*.json`).

## Retrain from scratch

Retraining requires the images and the initial checkpoints:

1. Download FracAtlas (Abedeen et al., 2023, CC BY 4.0) and GRAZPEDWRI-DX (Nagy et al., 2022, CC BY 4.0) and place the images where the manifests in `.evaluation_runtime/data/` point after relocation.
2. Train the per-fold detector on TRAIN only: `scripts/train_detector_v2.py --split_manifest ...` (see `refactor_v2/README.md`).
3. Train Base (`B`) and the initial version (`V4`) with the configurations in `refactor_v2/configs/` (two epochs, AdamW 1e-4, batch 4 × 4 accumulation, seeds 42 and 43, last checkpoint).
4. Train BoneVQA with the steps of the [offline procedure](#offline-procedure-for-one-outer-fold).

The ROCO-aligned initialization and the trained fold checkpoints (about 250 MB each) are available from the authors on request.

## Checkpoints and images

Not included: raw radiographs (public datasets above), model checkpoints (`*.pt`), detector weights, SAM/MedSAM caches and the native assets of the compared methods (FAVP, LaPA, Localization Lens), which belong to their respective authors. Checkpoint SHA-256 hashes are recorded in the result folders.

## Data and licenses

- Code: MIT License (`LICENSE`).
- Split and QA files, predictions and result files derived from FracAtlas (Abedeen et al., 2023) and GRAZPEDWRI-DX (Nagy et al., 2022): CC BY 4.0, the license stated by the authors of both datasets.
- Files derived from BTXRD (Yao et al., 2025, figshare 10.6084/m9.figshare.27865398): provided for non-commercial research only. The data descriptor is published under CC BY-NC-ND 4.0 and does not state a separate license for the data, so check the terms of the dataset before reuse. No BTXRD image is redistributed.
- MURA is distributed by its owners under their own agreement; only aggregate results are included.
- Please cite the original datasets.
- No patient-identifying information is contained in this repository; image identifiers and pseudonymous patient numbers are those of the public datasets.

## Citation

U. D. B. Vu and N. Q. Ly, "Disentangling Detector Cues from Regional Image Evidence in Fracture Visual Question Answering: A Controlled Study" (publication details to be added).
