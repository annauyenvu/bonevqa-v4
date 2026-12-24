# Files behind the M.S. thesis

This file maps the results of the M.S. thesis of the first author to their stored files and commands. The article is documented in the [main README](../README.md). Run every command from the repository root after `python tools/relocate.py`.

The scripts keep the internal names of the experiments (`B`, `V4`, `JF`, ...); the name table is under [Shortened thesis](#shortened-thesis-22-december-2026).

## Final system (November 2026)

Rows marked *CPU* read only stored files and reproduced the committed files with zero numeric difference on a clean copy of this repository.

| Result (thesis table label) | Stored files | Command |
|---|---|---|
| Detector comparison on fold 0 (`detcmp`) | `yolo_pilot/runs/eval/fold0_fa.json`, `fold0_cross.json` | `yolo_pilot/code/eval_detectors.py`, `eval_cross.py` (need images and weights) |
| Detector at its own operating point and at the proposal levels, five folds (`detop`) | `yolo_pilot/runs/summary_final/summary.json` (`detector`) | *CPU* `python3 -I yolo_pilot/code/summary_final.py` |
| Fold-0 decomposition and detector × regime factorial (`decomp`) | `v4_grounded_next/runs/yolo_ablation/fold_0/*_test.json`; `paper_jf/results/regime_factorial_fold0.json` | *CPU* `python -I paper_jf/analysis/regime_factorial_fold0.py` |
| Proposal levels with placebo and oracle boxes (`jfground`) | `yolo_pilot/runs/sweep_analysis/fold0.json`; `yolo_ablation/fold_0/compare_test_loc_r*.json` | `yolo_pilot/code/sweep_analysis.py report` |
| Five-fold ladder V4 → JF, hardware-free subset (`jffolds`, `jfhw`) | `yolo_pilot/runs/summary_final/summary.json`, `bang_tong_hop.md`; `yolo_ablation/fold_<f>/compare_test_*.json` | *CPU* `python3 -I yolo_pilot/code/summary_final.py` |
| Same-image comparison with image-only classifiers and FAVP/LaPA/Lens-style arms | `paper_jf/results/compare_methods.json` | *CPU* `python -I paper_jf/analysis/compare_methods.py` |
| JF against its own detector: YOLO-only, late fusions of Base with detector statistics, fallbacks when no box is proposed | `paper_jf/results/pack1.json` | *CPU* `python -I paper_jf/analysis/pack1.py` |
| Missed fractures, calibration (ECE, Brier), risk–coverage and NPV of released "no" answers | `paper_jf/results/pack1.json` | *CPU* `python -I paper_jf/analysis/pack1.py` |
| External evaluation of JF on GRAZPEDWRI-DX under a protocol locked before the run | `v4_grounded_next/runs/external_grazped/` (`PROTOCOL.md` and its SHA-256, `frozen_artifacts.json` with checkpoint, detector and trust-file hashes, detector boxes `yolo_fold<f>.json`, JF predictions `jf_fold<f>.json`); `paper_jf/results/external_jf.json` | `paper_jf/analysis/ext_yolo.py prep|predict <f>`, `ext_jf.py run <f>` (need images and weights); *CPU* `python -I paper_jf/analysis/ext_analyze.py` (box metrics also need `folder_structure.zip` of the GRAZPEDWRI-DX release in `.evaluation_runtime/data/external_grazpedwri/raw/`) |
| Exact match of JF and V4 by question family, same inference path | `v4_grounded_next/runs/qa_families/{JF,V4}_fold<f>.json`; `paper_jf/results/qa_families.json` | `paper_jf/analysis/qa_families.py run <arm> <f>` (needs checkpoints); *CPU* `python -I paper_jf/analysis/qa_families.py analyze` |
| Bone-tumor questions and per-class recall (`jfbtxrd`, `jfclass`) | `v4_grounded_next/runs/joint/fold_<f>/JF_*_btxrd_{test,external}.json`, `compare_btxrd_*_JF_vs_J.json` | *CPU* `summary_final.py` |
| Knowledge latent prompt and reference information (`kgres`, `refres`) | `joint/fold_0/kg_report_K.json`, `compare_btxrd_*_kg.json`, `ref_*.json` | `v4_grounded_next/scripts/kg_report.py`, `reference_analyze.py` |
| Confidence layer (`trustjf`) | `joint/fold_<f>/trust_JF_*_eval.json`, `trust_J_*_eval.md` | `v4_grounded_next/scripts/trust_fit.py`, `selective_report.py` |
| Deployed service: latency, API tests, parity (`latency`, `apitests`) | `v4_grounded_next/demo_jf/benchmark.json`, `api_tests.json` | `benchmark.py`, `api_tests.py`, `parity_check.py` (need weights) |
| All number cells of the thesis results chapter | `thesis_jf/results_jf.json` | *CPU* `python3 -I thesis_jf/gen_jf.py` |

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
