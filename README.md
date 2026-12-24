# BoneVQA: detector-conditioned visual prompting for bone radiograph VQA (V4 and final system JF)

Reproducibility package for the manuscript *Detector-Conditioned Visual Prompting for Bone Radiograph VQA: A Leakage-Controlled Evaluation and Mechanism Analysis* (in preparation for submission to IEEE Access).

The package contains the complete source code, the component-grouped five-fold splits and question-answer files, the locked analysis protocols, and the stored per-image predictions of every arm. Every statistic reported in the paper is recomputed from these predictions by the analysis scripts. Model checkpoints and raw images are not included because of their size (see [Checkpoints and images](#checkpoints-and-images)).

## Repository layout

The layout mirrors the original project root so that the scripts run unchanged.

| Path | Contents |
|---|---|
| `refactor_v2/src/` | Model code: baseline B, the V4 local-token module, detector wrapper, data pipeline |
| `refactor_v2/experiments/` | Training, evaluation and analysis entry points (`access_*` = paper analyses) |
| `refactor_v2/scripts/`, `refactor_v2/configs/` | Training/detector scripts and YAML configurations |
| `refactor_v2/app/` | FastAPI service and web UI used for the latency and API tests |
| `refactor_v2/tests/` | Unit and gate tests |
| `refactor_v2/reports/access_v1/` | Locked protocol (`PROTOCOL.md`) and the paper's result files |
| `refactor_v2/reports/local_noaux_refinement_v1/` | Seed-42 five-fold predictions of B and V4 (main study) |
| `refactor_v2/reports/v5_studies/` | Seed-43 retrained arms (B, V4, V4_flag, V4_grid, V4_placebo) and FAVP-/LaPA-/Lens-style arms |
| `refactor_v2/reports/v4_detector_ext_v1/` | Post hoc detector-extension analysis (Section V-D) |
| `refactor_v2/reports/thesis_v4_checks_v1/`, `route_audit_v1/`, `v4_poststack_v1/` | Route interventions, leakage probe, robustness checks |
| `.evaluation_runtime/data/fracatlas_component_cv_v3/` | Five outer folds: TRAIN / model-validation / calibration / test QA files and component manifest |
| `.evaluation_runtime/data/fracatlas_component_clean/` | Component-clean manifests used for detector training |
| `.evaluation_runtime/data/external_grazpedwri/` | GRAZPEDWRI-DX metadata and file list for the external cohort |
| `exp4_multiseed/`, `mandatory_experiments_20261011/` | Code and protocols of the earlier sealed studies (leakage audit, Section IV-B) |
| `tools/relocate.py` | Rewrites the original absolute root to your clone location |
| `tools/repro_check.sh`, `tools/compare_json.py` | Clean-clone reproduction test of the analysis commands |

## Setup

```bash
git clone <this repository> bonevqa-v4 && cd bonevqa-v4
python tools/relocate.py          # scripts keep the original absolute root; rewrite it once
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # open_clip_torch 2.26.1 loads BiomedCLIP from the Hugging Face hub
```

The scripts were run with Python 3.11 on macOS (Apple M4 Pro). Training used the MPS backend; all evaluation and analysis ran on CPU.

## Reproduce the reported statistics (CPU, no GPU or images needed)

Run from `refactor_v2/`. Each command reads the stored predictions and rewrites the corresponding result file; `git diff` should show no numeric change.

| Paper content | Command | Output |
|---|---|---|
| Main results, folds, hardware-free subset, question families (Sec. IV-C) | `python -m experiments.access_stats_v1` | `reports/access_v1/stats.json` |
| Seed-43 replication and retrained ablation with Holm adjustment (Sec. IV-C, IV-E) | `python -m experiments.access_contrasts_v1 contrasts` | `reports/access_v1/contrasts.json` |
| Comparison with FAVP-, LaPA-, Lens-style arms (Sec. IV-D) | `python -m experiments.access_contrasts_v1 methods` | `reports/access_v1/methods.json` |
| Question wording and semantic router (Sec. IV-F) | `python -m experiments.access_routing_v1 analyze` | `reports/access_v1/routing/results.json` |
| Paraphrase set | `python -m experiments.access_paraphrase_analyze_v1` | `reports/access_v1/paraphrase/results.json` |
| External validation on GRAZPEDWRI-DX (Sec. IV-G) | `python -m experiments.access_external_v1 analyze` | `reports/access_v1/external/results.json` |
| Post hoc detector extension (Section V-D) | `python -m experiments.v4_consistency_v4arm_v1` | `reports/v4_detector_ext_v1/v4arm_full.json` |
| Post hoc availability strata and detector misses (Sec. IV-E) | `python -m experiments.access_availability_v1` | `reports/access_v1/availability.json` |
| Post hoc proposal count, late fusion with component-bootstrap CIs (Sec. IV-E) and exact-match accuracy CI (Sec. IV-C) | `python -m experiments.access_review2_v1` | `reports/access_v1/review2.json` |
| Third-revision checks: proposals by fold role (Sec. IV-E), mean of folds and within-fold ranks (Sec. III-I, IV-C), paired component permutation tests (Sec. IV-C, IV-E), negation exact match and sensitivity by detector score (Supplementary S1, S2) | `python experiments/access_review3_v1.py .. reports/access_v1/review3/posthoc.json reports/access_v1/review3/detector_scores.json` | `reports/access_v1/review3/posthoc.json` |

The first seven commands were re-run on a fresh copy of this package before the first release and reproduced the stored files with zero numeric differences; the post hoc availability and late-fusion analyses were checked the same way when they were added. Bootstrap and permutation analyses use fixed seeds recorded in the scripts.

`tools/repro_check.sh <this repository> <empty work dir> <python>` repeats that clean-clone test for every command above: it exports the committed tree to a new path, runs `tools/relocate.py`, checks that the inputs exist, reruns each command and compares the regenerated file with the committed one (`tools/compare_json.py`; path strings are ignored).

Two third-revision inputs need data that are not in this package, so their outputs are stored instead:

| Paper content | Script | Needs | Stored output |
|---|---|---|---|
| Detector scores of the kept proposals (input of the last row above; Supplementary S1) | `experiments/access_detector_rescore_v1.py` | fold detector checkpoints, FracAtlas images | `reports/access_v1/review3/detector_scores.json` |
| Overlap of FracAtlas with the ROCO and PMC-VQA pretraining pools (Sec. III-C, Supplementary Fig. S1) | `experiments/access_pretraining_overlap_v1.py` | FracAtlas, ROCO and PMC-VQA images | `reports/access_v1/review3/pretraining_overlap.json` |

## Final system (JF): YOLOv8, bone tumors and confidence layer (added November 2026)

This part of the package backs the final configuration of the M.S. thesis and of the companion manuscript *Localization Regime, Not Box Accuracy, Drives Detector-Conditioned Prompting in Bone Radiograph Visual Question Answering* (in preparation). JF is the V4 local-token model with a two-class YOLOv8s detector (fracture, bone lesion), cross-fitted training proposals for FracAtlas (BTXRD training proposals are in-sample), the detector's own proposal levels (fracture r = 0.02 in training and inference; lesion r = 0.02 in training and r = 0.10 at inference), joint training on FracAtlas-VQA and BTXRD-VQA, and a confidence layer that uses the highest detector score.

| Path | Contents |
|---|---|
| `v4_grounded_next/vg/` | Model wrapper with leakage guard, joint FracAtlas/BTXRD stream (`joint.py`), knowledge latent prompt (`kg.py`), confidence layer (`trust.py`) |
| `v4_grounded_next/scripts/` | Training (`train_arm.py`, `train_joint.py`), evaluation (`eval_arm.py`, `eval_joint.py`), comparisons (`compare_arms.py`, `compare_btxrd.py`), cross-fitting, confidence layer, reference-information and knowledge analyses |
| `v4_grounded_next/runs/arms/` | Training records of every arm and fold (`started.json`, `completed.json` with checkpoint SHA-256) |
| `v4_grounded_next/runs/yolo_ablation/fold_<f>/` | Per-image fracture predictions of every arm on test and calibration, and paired-bootstrap comparisons |
| `v4_grounded_next/runs/joint/fold_<f>/` | Per-image BTXRD predictions (test, external, model-val), comparisons, confidence-layer fits and evaluations, knowledge and reference analyses |
| `v4_grounded_next/runs/crossfit*/` | Proposal files: Faster R-CNN and YOLOv8 cross-fitted proposals, level sweep (`crossfit_yolo_joint_sweep/r<level>/`) |
| `v4_grounded_next/demo_jf/` | Deployed service (FastAPI + YOLOv8 worker), API tests, latency benchmark, parity check |
| `yolo_pilot/code/` | Detector data preparation, training and prediction, BTXRD-VQA generator, proposal builders, run lanes, summary tables |
| `yolo_pilot/datasets/` | Fold image lists, inner cross-fitting lists, box annotations in JSON (`gt.json`), BTXRD-VQA question-answer files and vocabulary (images and label files not included) |
| `yolo_pilot/runs/pred/`, `eval/`, `frcnn/` | Raw detector predictions of every fold and detector evaluations |
| `yolo_pilot/runs/summary_final/` | `summary.json` and `bang_tong_hop.md`: every five-fold number of the final system |
| `paper_jf/` | Post hoc analyses of the manuscript: detector × training-regime factorial, same-image comparison of all methods, detector-statistics baselines and reliability (`pack1.py`), locked external evaluation (`ext_*.py`) and question families (`qa_families.py`) |
| `thesis_jf/` | Script that turns `summary.json` into the number cells of the thesis (`results_jf.json`) |

### Offline procedure for one outer fold (Algorithm 1 of the manuscript)

The steps below are what `yolo_pilot/code/lane_gpu.sh`, `lane_cpu.sh` and `lane_final.sh` run; step numbers follow Algorithm 1.

1. Inputs: the FracAtlas-VQA roles of fold f (TRAIN, model-val, calibration, test), BTXRD-VQA (train, val, test, external) and the lesion boxes of training images. The proposal levels were fixed once on fold 0 (step 5).
2. Train the main detector D_f on FracAtlas TRAIN and all BTXRD train images (`yolo_pilot/runs/yolo/fa_btxrd_os3[_f<f>]`, weights not included).
3. Cross-fitting, FracAtlas only: split FracAtlas TRAIN into three component-grouped inner folds (`yolo_pilot/datasets/fa_fold<f>/cf/`). Each inner detector is trained on the other two inner folds **plus all BTXRD train images**, and predicts proposals only for the FracAtlas images of its held-out inner fold.
4. With D_f, predict proposals for FracAtlas model-val, calibration and test, and for every BTXRD image (val, test, external and train). The BTXRD train proposals are therefore in-sample (`crossfit_yolo_joint_sweep/r<level>/btxrd_fold<f>/proposals_btxrd_insample.json`).
5. Display threshold per class: maximum box F1 at IoU 0.5 on model-val (`summary.json`, `detector`). Proposal levels: fracture r = 0.02 in training and inference (chosen on fold 0 model-val, `yolo_pilot/runs/sweep_analysis/`); lesion r = 0.02 in training and r = 0.10 at inference (chosen on fold 0 BTXRD val, `v4_grounded_next/runs/joint/final_btxrd_level.json`).
6. Train the answering model on FracAtlas-VQA and BTXRD-VQA (two epochs, last checkpoint): FracAtlas TRAIN images use the cross-fitted proposals of step 3 (`crossfit_yolo_joint_sweep/r0.02/fold_<f>/proposals_fold<f>.json`); BTXRD train images use the in-sample proposals of D_f from step 4 (`r0.02/btxrd_fold<f>/proposals_btxrd_insample.json`).
7. Fit the confidence layer on FracAtlas calibration and BTXRD val with the step-4 proposals at the inference levels (`v4_grounded_next/runs/joint/fold_<f>/trust_JF_*.json`).

### Where each reported result comes from

Run from the repository root after `python tools/relocate.py`. The commands marked *CPU* read only stored files; they were rerun on a clean copy of this repository and reproduced the committed files with zero numeric difference.

| Result (thesis table label; table of the revised manuscript, December 2026) | Stored files | Command |
|---|---|---|
| Detector comparison on fold 0 (`detcmp`; Table VIII) | `yolo_pilot/runs/eval/fold0_fa.json`, `fold0_cross.json` | `yolo_pilot/code/eval_detectors.py`, `eval_cross.py` (need images and weights) |
| Detector at its own operating point and at the proposal levels, five folds (`detop`; thesis only) | `yolo_pilot/runs/summary_final/summary.json` (`detector`) | *CPU* `python3 -I yolo_pilot/code/summary_final.py` |
| Fold-0 decomposition and detector × regime factorial (`decomp`; Table IX) | `v4_grounded_next/runs/yolo_ablation/fold_0/*_test.json`; `paper_jf/results/regime_factorial_fold0.json` | *CPU* `python -I paper_jf/analysis/regime_factorial_fold0.py` |
| Proposal levels with placebo and oracle boxes (`jfground`; Table X) | `yolo_pilot/runs/sweep_analysis/fold0.json`; `yolo_ablation/fold_0/compare_test_loc_r*.json` | `yolo_pilot/code/sweep_analysis.py report` |
| Five-fold ladder V4 → JF, hardware-free subset (`jffolds`, `jfhw`; Table XI) | `yolo_pilot/runs/summary_final/summary.json`, `bang_tong_hop.md`; `yolo_ablation/fold_<f>/compare_test_*.json` | *CPU* `python3 -I yolo_pilot/code/summary_final.py` |
| Same-image comparison with image-only classifiers and FAVP/LaPA/Lens-style arms (Table XIV) | `paper_jf/results/compare_methods.json` | *CPU* `python -I paper_jf/analysis/compare_methods.py` |
| JF against its own detector: YOLO-only, late fusions of Base with detector statistics, fallbacks when no box is proposed (Table XIII) | `paper_jf/results/pack1.json` | *CPU* `python -I paper_jf/analysis/pack1.py` |
| Missed fractures, calibration (ECE, Brier), risk–coverage and NPV of released "no" answers (Table XVIII) | `paper_jf/results/pack1.json` | *CPU* `python -I paper_jf/analysis/pack1.py` |
| External evaluation of JF on GRAZPEDWRI-DX under a protocol locked before the run (Table XV) | `v4_grounded_next/runs/external_grazped/` (`PROTOCOL.md` and its SHA-256, `frozen_artifacts.json` with checkpoint, detector and trust-file hashes, detector boxes `yolo_fold<f>.json`, JF predictions `jf_fold<f>.json`); `paper_jf/results/external_jf.json` | `paper_jf/analysis/ext_yolo.py prep|predict <f>`, `ext_jf.py run <f>` (need images and weights); *CPU* `python -I paper_jf/analysis/ext_analyze.py` (box metrics also need `folder_structure.zip` of the GRAZPEDWRI-DX release in `.evaluation_runtime/data/external_grazpedwri/raw/`) |
| Exact match of JF and V4 by question family, same inference path (Table XVI) | `v4_grounded_next/runs/qa_families/{JF,V4}_fold<f>.json`; `paper_jf/results/qa_families.json` | `paper_jf/analysis/qa_families.py run <arm> <f>` (needs checkpoints); *CPU* `python -I paper_jf/analysis/qa_families.py analyze` |
| Bone-tumor questions and per-class recall (`jfbtxrd`, `jfclass`; Table XVII) | `v4_grounded_next/runs/joint/fold_<f>/JF_*_btxrd_{test,external}.json`, `compare_btxrd_*_JF_vs_J.json` | *CPU* `summary_final.py` |
| Knowledge latent prompt and reference information (`kgres`, `refres`; Section IV-L) | `joint/fold_0/kg_report_K.json`, `compare_btxrd_*_kg.json`, `ref_*.json` | `v4_grounded_next/scripts/kg_report.py`, `reference_analyze.py` |
| Confidence layer (`trustjf`; thesis only) | `joint/fold_<f>/trust_JF_*_eval.json`, `trust_J_*_eval.md` | `v4_grounded_next/scripts/trust_fit.py`, `selective_report.py` |
| Deployed service: latency, API tests, parity (`latency`, `apitests`; thesis only) | `v4_grounded_next/demo_jf/benchmark.json`, `api_tests.json` | `benchmark.py`, `api_tests.py`, `parity_check.py` (need weights) |
| All number cells of the thesis results chapter | `thesis_jf/results_jf.json` | *CPU* `python3 -I thesis_jf/gen_jf.py` |

The V4-era results (main five-fold study, seed-43 controls, late fusion, availability strata, GRAZPEDWRI-DX, question wording) are reproduced by the commands in the previous section.

Not included for this part: images, detector weights (`best.pt`) and VQA checkpoints (SHA-256 in `runs/arms/**/completed.json`), and the bone knowledge graph and its 47 knowledge cards. The graph is mapped to the Radiology Gamuts Ontology, whose CC BY-NC-ND license does not allow redistribution of a derived graph; the analyses report only the graph and card-bank hashes.

## Thesis revision (December 2026)

Added for the revised M.S. thesis (18 December 2026). Run from the repository root after `python tools/relocate.py`. Rows marked *CPU* read only stored files and were rerun on a clean copy of this repository with byte-identical output (including all files of `joint_pooled/fold_<f>/` and `pooled_summary.json`).

| Result (thesis section) | Stored files | Command |
|---|---|---|
| BTXRD evaluated on one pooled test set: the centre-1 test images plus all images of centres 2 and 3, which come from the same dataset and labelling protocol (Sections 4.13–4.14) | `v4_grounded_next/runs/joint_pooled/pooled_summary.json`, `fold_<f>/` (per-image predictions, paired comparisons, reference information `ref_*`) | *CPU* `source v4_grounded_next/env.sh && cd v4_grounded_next && $PY -m scripts.pooled_btxrd_test` (concatenates the stored predictions of `runs/joint/`; no model is rerun; also rebuilds `joint_pooled/btxrd_vqa/`, which is not stored). The reference-information step (`fold_0/reference_pooled*`) needs the knowledge graph, which is not redistributed, so its outputs are stored and the script skips it when they exist |
| Zero-shot LLaVA-Med v1.5 and Qwen2.5-VL-3B on the same FracAtlas and BTXRD test images (Section 4.7) | `v4_grounded_next/runs/vlm_zeroshot/{llavamed,qwen25vl3b}.jsonl` (score of every image–question pair) | `v4_grounded_next/scripts/vlm_zeroshot.py` (needs images and the public model weights) |
| Same-image comparison of JF with image-only classifiers and zero-shot VLMs, with paired bootstrap CIs (Section 4.7) | `v4_grounded_next/runs/sota_baselines/sota_compare.json` | *CPU* `$PY -I v4_grounded_next/scripts/sota_compare.py`; the classifiers are trained by `sota_baselines.py` (needs images) |
| VQA against single-task baselines: detector at its own operating point, box counting, confusion matrices, detector situations TH0–TH2c, nine test cases KT1–KT9 (Section 4.16) | `thesis_jf/hieuchinh_20261218/ket_qua/detector_vs_vqa.json` | *CPU* `yolo_pilot/venv/bin/python -I thesis_jf/hieuchinh_20261218/analysis/detector_vs_vqa.py` |
| Understanding vs answer-generating question types against the no-image (template majority) answer (Section 4.16) | `thesis_jf/hieuchinh_20261218/ket_qua/nhom_cau_hoi.json` | *CPU* `yolo_pilot/venv/bin/python -I thesis_jf/hieuchinh_20261218/analysis/nhom_cau_hoi.py` |
| Cases where the lesion-site prior changes the tumour diagnosis, and textbook age priors against BTXRD labels (Sections 4.14, 4.16) | `thesis_jf/hieuchinh_20261218/ket_qua/tri_thuc_ca.json` | *CPU* `source v4_grounded_next/env.sh && $PY thesis_jf/hieuchinh_20261218/analysis/tri_thuc_ca.py` (without `-I`: it needs the `PYTHONPATH` set by `env.sh`) |
| The 31 question types as generated by code, before filtering: templates, examples, the image filter (70 FracAtlas images, 320 questions) and counts per fold, as sent to the three reviewing physicians (Sections 3.2.4–3.2.5) | `thesis_jf/hieuchinh_20261218/bo_cau_hoi/vqa_categories_bac_si_duyet_20261216.xlsx` | `thesis_jf/hieuchinh_20261218/bo_cau_hoi/vqa_categories_bac_si_duyet_20261216.py` (needs the raw QA files) |
| Demo: one-command launcher and results page (Section 4.17) | `demo.sh`, `v4_grounded_next/demo_jf/HUONG_DAN_DEMO.md`, `web/ket_qua.html` | `bash demo.sh` (needs weights and example images) |

`detector_vs_vqa.py` also reads the stored JF runs with relocated and random boxes (`yolo_ablation/fold_<f>/JF_*_{oracleloc,placebo}_test.json`); the revised thesis does not report those rows. The case figures of the thesis are drawn by `hinh_ca_minh_hoa.py` and `hinh_ca_tri_thuc.py` from the public images and are not stored here. The physicians' individual review files are not included.

## Shortened thesis (22 December 2026)

The shortened thesis uses one system name, **BoneVQA**. The files in this repository keep the internal names of the experiments:

| Name in the thesis | Name in the files |
|---|---|
| Baseline (no region prompt) | `B` |
| + Region prompt (Faster R-CNN) | `V4`, `local_real_noaux`, `A_v4_sealed_frcnn` |
| + Cross-fitting | `B_v4cf_frcnn` |
| + Two-class YOLOv8s | `D2_v4cf_yolojoint` |
| + Joint training with BTXRD | `J_v4cf_yolojoint_btxrd` |
| **BoneVQA** (+ separate proposal thresholds) | `JF_v4cf_yolojoint_btxrd_r0.02` |
| BoneVQA, training seed 43 | `JF_s43_v4cf_yolojoint_btxrd_r0.02` |
| BoneVQA with cross-fitted BTXRD lesion proposals, fold 0 | `JFcf_v4cf_yolojoint_btxrd_r0.02` |

New results. Run from the repository root after `python tools/relocate.py`. `$PY` is the Python set by `source v4_grounded_next/env.sh`. Rows marked *CPU* read only stored files and were rerun on a clean copy of this repository with byte-identical output (`btcf_report` rebuilds the report from the stored paired comparisons).

| Result (thesis table) | Stored files | Command |
|---|---|---|
| Mean of the five folds and per-fold paired bootstrap CIs of every ladder step, both training seeds (Tables 4.5, 4.9, 4.11) | `thesis_jf/rutgon_20261222/analysis/per_fold_ci.json` | *CPU* `python thesis_jf/rutgon_20261222/analysis/per_fold_ci.py` |
| BoneVQA with training seed 43, five folds, FracAtlas and BTXRD (Tables 4.11, 4.15) | `v4_grounded_next/runs/yolo_ablation/fold_<f>/JF_s43_*`, `compare_test_seed43*.json`; `runs/joint/fold_<f>/JF_s43_*`; `runs/joint_pooled/fold_<f>/JF_s43_*`, `compare_btxrd_test_JF_s43_vs_JF.json` | `yolo_pilot/code/lane_seed43.sh`, `lane_seed43_btxrd.sh` (need images and weights) |
| Cross-fitting of the BTXRD lesion proposals as well, fold 0 (Table 4.18): three inner detectors `cfjx<k>` that never see the BTXRD or FracAtlas training images they label | `v4_grounded_next/runs/crossfit_yolo_joint_btcf/` (proposals, `report_fold0.{json,md}`); `yolo_pilot/datasets/fa_fold0/cfbt/` (inner splits); `yolo_pilot/runs/pred/cfjx*.json`; `JFcf_*` prediction files | `yolo_pilot/code/lane_btcf_fold0.sh` (needs images and weights); report: *CPU* `cd v4_grounded_next && $PY -m scripts.btcf_report` |
| Confidence layer with and without the detector score, five folds (Table 4.12) | `thesis_jf/rutgon_20261222/analysis/trust_ci.json` | *CPU* `$PY thesis_jf/rutgon_20261222/analysis/trust_ci.py` |
| Fine-tuned Qwen2.5-VL-3B (LoRA) and zero-shot VLMs against BoneVQA on fold 0 (Table 4.23) | `v4_grounded_next/runs/vlm_lora/qwen25vl3b/test.jsonl` (score of every image–question pair), `compare_fold0.{json,md}` | `v4_grounded_next/scripts/vlm_lora_pack.py`, `vlm_lora_colab.py` (need images and a GPU); *CPU* `$PY v4_grounded_next/scripts/vlm_lora_compare.py` (first run `scripts.pooled_btxrd_test`, which rebuilds `joint_pooled/btxrd_vqa/`) |
| Sensitivity to the input image: eight transformations, 4,013 test images, detector and VQA model rerun on every transformed image (Table 4.24) | `thesis_jf/rutgon_20261222/analysis/input/` (`boxes_f<f>_<condition>.json`, `pred_f<f>_<condition>.json`), `input_ci.json` | `input_run.sh` (needs images and weights); *CPU* `python thesis_jf/rutgon_20261222/analysis/input_ci.py` |

The five-fold BoneVQA results use cross-fitted fracture proposals and the main detector's lesion proposals for the BTXRD training images; the `JFcf` run tests cross-fitting on both sources on fold 0. The LoRA predictions of LLaVA-Med v1.5 7B (two epochs, `VLM_EPOCHS=2`) are in `v4_grounded_next/runs/vlm_lora/llavamed/test.jsonl`. In the published copies of seven scripts, comments that only recorded scheduling notes were shortened; the code is unchanged.

## Journal article: detector cues against regional image evidence (23 December 2026)

Analyses of the article on what a detector region adds to fracture VQA. Same names as in the table above, plus: `S` = detector statistics from all boxes, `Sτ` = the same statistics from only the boxes that BoneVQA receives, `JFctrl_flag` = the flag model (final configuration retrained without region pixels). Run from the repository root after `python tools/relocate.py`, with `PY=yolo_pilot/venv/bin/python` or any Python with numpy, scipy, scikit-learn and matplotlib. Every *CPU* row was rerun on a clean copy of this repository with byte-identical output.

| Result | Stored files (`paper_access/results/`) | Command |
|---|---|---|
| Fracture AUPRC of every configuration, development steps, detector alone, both seeds; Holm correction over eight contrasts | `claims.json` | *CPU* `$PY -I paper_access/analysis/claims.py` |
| Models without detector output, five folds | `claims_models.json` | *CPU* `claims_models.py` |
| Base + S and Base + Sτ against BoneVQA; the same statistics fused with other models | `stats_same_boxes.json`, `vlm_fusion.json` | *CPU* `stats_same_boxes.py`, `vlm_fusion.py` |
| Content interventions on the trained model, five folds, two seeds | `content_controls.json`; predictions, protocol and its SHA-256 in `v4_grounded_next/runs/jf_controls/` | `jf_controls/interventions.py` (needs weights and images); *CPU* `content_controls.py` |
| Flag model retrained in the final configuration, five folds | `flag_folds_01234.json`, `flag_interim.json` (folds 0–2), `flag_folds_0123.json`; predictions `yolo_ablation/fold_<f>/JFctrl_flag_*.json`; amendment in `jf_controls/AMENDMENT_1.md` | `yolo_pilot/code/lane_jfctrl.sh`; *CPU* `flag_interim.py 0,1,2,3,4` |
| Detector situations, matched operating points, reliability, subgroups | `strata_reliability.json` | *CPU* `strata_reliability.py` |
| Question types, blank and swapped images, named position; which templates presuppose the label | `qa_location.json`, `qa_audit.json` | *CPU* `qa_location.py`, `qa_audit.py` |
| GRAZPEDWRI-DX: subgroups, fracture-only detector, class-agnostic boxes | `ext_extra.json`, `ext_agnostic_stats.json`, `grazped_*.json` | *CPU* `ext_extra.py`, `ext_agnostic_stats.py`; `ext_y1.py`, `ext_agnostic_jf.py` need images and weights |
| MURA normal studies: aggregate results and protocol only; no MURA image, file list or per-image output is redistributed | `paper_jf/results/external_mura.json`, `v4_grounded_next/runs/external_mura/PROTOCOL.md` | `paper_jf/analysis/mura_ext.py`, `mura_analyze.py` (need MURA from its owners) |
| BTXRD tumor and malignancy questions, five checkpoints on one test set | `btxrd_ci.json` | *CPU* `btxrd_ci.py` |
| Near-duplicate check across datasets | `dup_check.json` | `dup_check.py` (needs images) |
| Result figures | `paper_access/figures/` (generated) | *CPU* `figs.py evidence gain mech` |

Additional analyses of 24 December 2026 (protocol written before their outputs: `v4_grounded_next/runs/revision_v9/PROTOCOL.md`; all are exploratory, because the test folds had been used before):

| Result | Stored files (`paper_access/results/`) | Command |
|---|---|---|
| Use of region content at two proposal thresholds (r = 0.02 and r = 0.284), five folds | `revision_v9_threshold.json`; predictions `revision_v9/preds/r284_fold<f>.json` | `revision_v9/run_B.sh` (needs weights and images); *CPU* `revision_v9_threshold.py` |
| Detector statistics added to every model under one protocol (logistic regression fitted on calibration and model-val images, applied once to the test fold) | `revision_v9_fusion.json`; held-out predictions in `revision_v9/preds/` | `run_A_mobilenet.sh`, `run_A_vlm.sh`, `biomedclip_calval.py`, `jf_modelval.py` (need images or weights); *CPU* `revision_v9_fusion.py` |
| Macro-average and balanced accuracy, majority-answer baseline | `revision_v9.json` | *CPU* `revision_v9.py` |
| Rule-based VQA baseline: detector boxes, image-feature classifiers and answer templates | `revision_v9_rules.json` | `revision_v9_rules.py` (needs the BiomedCLIP features written by `refactor_v2/experiments/access_image_baselines_v1.py`) |
| AUPRC on GRAZPEDWRI-DX; results on folds 1–4 only | `revision_v9_ext.json` | *CPU* `revision_v9_ext.py` |
| BTXRD without the four test images that have a near-duplicate in training or validation data | `revision_v9_btxrd.json` | *CPU* `revision_v9_btxrd.py` |
| Threshold figure | `paper_access/figures/` (generated) | *CPU* `figs_v9.py threshold` |

Protocols, with what was fixed before each prediction run, are stored next to the predictions (`PROTOCOL.md`, `AMENDMENT_1.md`).

`dataset.csv` of FracAtlas and of GRAZPEDWRI-DX (image-level labels, CC BY 4.0) are included unchanged because the scripts read them.

## Retrain from scratch

Retraining requires the images and the initial checkpoints:

1. Download FracAtlas (Abedeen et al., 2023, CC BY 4.0) and GRAZPEDWRI-DX (Nagy et al., 2022, CC BY 4.0) and place the images where the manifests in `.evaluation_runtime/data/` point after relocation.
2. Train the per-fold detector on TRAIN only: `scripts/train_detector_v2.py --split_manifest ...` (see `refactor_v2/README.md`).
3. Train B and V4 with the configurations in `refactor_v2/configs/` (two epochs, AdamW 1e-4, batch 4 × 4 accumulation, seeds 42 and 43, last checkpoint).

The ROCO-aligned initialization and the trained fold checkpoints (about 250 MB each) are available from the authors on request and will be archived at [archive DOI, to be added].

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

If you use this package, please cite the article (citation to be added on publication) and the M.S. thesis of the first author.
