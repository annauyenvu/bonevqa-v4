"""Proposal files of the BTXRD cross-fitting test (fold 0, 15/12/2026), level 0.02 as the final JF recipe.

    python3 -I code/build_btcf_proposals.py 0 [cfjx]      # inner prediction prefix (cfj = dry run on the old detectors)

Same rule and contract as sweep_proposals.py / build_btxrd_proposals.py (top-3 boxes, one threshold per detector, set
on val so that the share of negative val images with a proposal is <= 0.02).  The outer detector and therefore every
model_val / calibration / test / external key are copied unchanged from the final JF files; only TRAIN changes:
  * FracAtlas train: out-of-fold boxes of the new inner detectors cfjx{k} (fracture class), threshold per detector on
    FracAtlas model_val;
  * BTXRD train (NEW key ``train``): out-of-fold boxes of cfjx{k} (lesion class) on BTXRD inner k, threshold per
    detector on BTXRD val (normal images).  ``train_insample_audit_only`` is kept for comparison.
Writes v4_grounded_next/runs/crossfit_yolo_joint_btcf/r0.02/{fold_<f>/proposals_fold<f>.json,
btxrd_fold<f>/proposals_btxrd.json, audit.json}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_detectors import contract, per_image, summarise, threshold_for_rate  # noqa: E402

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
PILOT = ROOT / "yolo_pilot"
RUNS = ROOT / "v4_grounded_next/runs"
LEVEL = "0.02"


def boxes(name):
    return json.loads((PILOT / f"runs/pred/{name}.json").read_text())["boxes"]


def rates(props, gt, ids):
    pos = [i for i in ids if gt[i]["fractured"]]
    neg = [i for i in ids if not gt[i]["fractured"]]
    return {"images": len(ids), "positive": len(pos),
            "box_rate_positive": float(np.mean([bool(props[i]) for i in pos])),
            "box_rate_negative": float(np.mean([bool(props[i]) for i in neg])),
            "mean_boxes_negative": float(np.mean([len(props[i]) for i in neg]))}


def main(fold, inner_prefix):
    pre = "" if fold == 0 else f"f{fold}_"
    target = float(LEVEL)
    out = RUNS / f"crossfit_yolo_joint_btcf/r{LEVEL}{'' if inner_prefix == 'cfjx' else '_dry_' + inner_prefix}"
    audit = {"level": LEVEL, "inner_prefix": inner_prefix}

    # ------------------------------------------------------------------ FracAtlas
    old = json.loads((RUNS / f"crossfit_yolo_joint_sweep/r{LEVEL}/fold_{fold}/proposals_fold{fold}.json").read_text())
    gt = json.loads((PILOT / f"datasets/fa_fold{fold}/gt.json").read_text())
    ids = {r: sorted(i for i, g in gt.items() if g["role"] == r) for r in ("train", "val")}
    split = json.loads((RUNS / f"crossfit_yolo/fold_{fold}/inner_split.json").read_text())["inner"]
    doc = {k: v for k, v in old.items() if k != "train"}
    doc["thresholds"] = {"outer": old["thresholds"]["outer"]}
    doc["contract"] = old["contract"] + f" | train: inner {inner_prefix}{{k}} (BTXRD TRAIN also cross-fitted)"
    train_cf = {}
    for k, held in split.items():
        pk = boxes(f"{pre}{inner_prefix}{k}_cls0")
        assert set(held) <= set(pk) and set(ids["val"]) <= set(pk)
        tk = threshold_for_rate(pk, gt, ids["val"], target)
        doc["thresholds"][f"inner{k}"] = tk
        for i in held:
            assert i not in train_cf
            train_cf[i] = contract(pk, i, tk)
    assert sorted(train_cf) == ids["train"]
    doc["train"] = train_cf
    audit["fracatlas"] = {"thresholds": doc["thresholds"], "old_thresholds": old["thresholds"],
                          "train_cf_new": rates(train_cf, gt, ids["train"]),
                          "train_cf_old": rates(old["train"], gt, ids["train"]),
                          "model_val_outer": rates(old["model_val"], gt, ids["val"])}

    # ------------------------------------------------------------------ BTXRD
    oldb = json.loads((RUNS / f"crossfit_yolo_joint_sweep/r{LEVEL}/btxrd_fold{fold}/proposals_btxrd_insample.json").read_text())
    raw = json.loads((PILOT / "datasets/btxrd_pilot/gt.json").read_text())
    bgt = {i: {"fractured": bool(g["tumor"]), "boxes": [b[:4] for b in g["boxes"]], "role": g["role"]} for i, g in raw.items()}
    bids = {r: sorted(i for i, g in bgt.items() if g["role"] == r) for r in ("train", "val", "test", "external")}
    bsplit = json.loads((RUNS / f"crossfit_yolo_joint_btcf/fold_{fold}/btxrd_inner_split.json").read_text())["inner"]
    bdoc = dict(oldb)
    bdoc["thresholds"] = {"outer": oldb["thresholds"]["outer"]}
    bdoc["contract"] = oldb["contract"] + f" | train: out-of-fold lesion-class boxes of inner {inner_prefix}{{k}}"
    btrain = {}
    for k, held in bsplit.items():
        pk = boxes(f"{pre}{inner_prefix}{k}_cls1")
        assert set(held) <= set(pk) and set(bids["val"]) <= set(pk), f"inner {k}: missing BTXRD predictions"
        tk = threshold_for_rate(pk, bgt, bids["val"], target)
        bdoc["thresholds"][f"inner{k}"] = tk
        for i in held:
            assert i not in btrain
            btrain[i] = contract(pk, i, tk)
    assert sorted(btrain) == bids["train"]
    bdoc["train"] = btrain
    audit["btxrd"] = {"thresholds": bdoc["thresholds"],
                      "train_cf": rates(btrain, bgt, bids["train"]),
                      "train_insample": rates(oldb["train_insample_audit_only"], bgt, bids["train"]),
                      **{r: rates(oldb[r if r != "val" else "model_val"], bgt, bids[r]) for r in ("val", "test", "external")}}

    (out / f"fold_{fold}").mkdir(parents=True, exist_ok=True)
    (out / f"btxrd_fold{fold}").mkdir(parents=True, exist_ok=True)
    with (out / f"fold_{fold}/proposals_fold{fold}.json").open("x") as f:
        json.dump(doc, f)
    with (out / f"btxrd_fold{fold}/proposals_btxrd.json").open("x") as f:
        json.dump(bdoc, f)
    with (out / f"audit_fold{fold}.json").open("x") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k in ("fracatlas", "btxrd")}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cfjx")
