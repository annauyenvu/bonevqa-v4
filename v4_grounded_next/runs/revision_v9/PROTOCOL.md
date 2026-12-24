# Additional analyses for the revision after the supervisor's review (v9)
Written 2026-12-24 09:28 +0700, before any of the outputs below was computed. All of them are exploratory: the FracAtlas test folds had been used many times.

A. Detector statistics under one protocol. For every model that is combined with S or S_tau, the logistic regression is fitted on calibration + model-val images of
   the fold and applied once to the test fold (as for Base + S). Models: BiomedCLIP + logistic regression (refitted on TRAIN with the same settings), MobileNetV3-Large
   (retrained with the original script, seed and thread count, because no checkpoint was stored; test predictions are compared with the stored ones), Base, BoneVQA on fold 0,
   Qwen2.5-VL-3B and LLaVA-Med zero-shot on fold 0. The LoRA adapters are not on this machine, so the fine-tuned models cannot be fitted this way; their earlier values stay marked as fitted inside the test fold.
B. Threshold and use of region content, five folds. The trained models at r = 0.284 (same training as BoneVQA except the threshold; seed 42) are evaluated with own boxes,
   constant token, crops of other images (5 draws), placebo boxes (rule of yolo_pilot/code/loc_folds.py) and boxes removed. Endpoint: change of fracture AUPRC, mean of five folds.
   Main contrast: (placebo - own at r = 0.284) - (placebo - own at r = 0.02). Component bootstrap within folds, 2,000 resamples, 95% interval. Reported whatever the direction.
C. Descriptive, from stored predictions: macro-average and balanced accuracy, results without nearly constant question types, a rule-based VQA baseline (detector + question template),
   AUPRC and its differences on GRAZPEDWRI-DX, results on folds 1-4 only, BTXRD without the four near-duplicate test images.
