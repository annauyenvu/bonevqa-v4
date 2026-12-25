# Deviations from AMENDMENT_2_BASE_JOINT.md

1. 2026-12-24 23:41 (+07). While checking progress, the tail of the fold 0 evaluation log was printed,
   which showed the fold 0 test AUPRC/AUROC of Base-Joint before all five folds were finished.
   It was unintended. No contrast with another system was computed. Training of folds 1-4, the protocol
   and the analysis script were not changed because of it.
   sha256 of analysis/base_joint.py at this time: b386b547772d409429b1c01009cc5fe81abff8f00fea2dd39df2385888fe5eec
   From now on progress checks read only basejoint.log and progress.json, not the evaluation logs.
