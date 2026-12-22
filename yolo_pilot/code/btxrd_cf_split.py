"""Cross-fitting of the joint YOLOv8 detector over BTXRD TRAIN as well (test on fold 0, 15/12/2026).

    source v4_grounded_next/env.sh; $PY -I yolo_pilot/code/btxrd_cf_split.py 0

Until now the three inner detectors cfj{k} of a fold were trained on 2/3 of FracAtlas TRAIN + ALL of BTXRD TRAIN, so
BTXRD TRAIN proposals were in-sample.  Here BTXRD TRAIN is split into 3 inner folds too (StratifiedGroupKFold on the
tumour label, grouped by the pseudo-patient ``group`` of BTXRD, seed 20261111, the seed of the FracAtlas inner split),
and inner fold k of BTXRD is paired with inner fold k of FracAtlas: detector cfjx{k} is trained on FracAtlas TRAIN
outside inner k (same list as cfj{k}) + BTXRD TRAIN outside inner k, and predicts the images of inner k of both
datasets.  Everything else (YOLOv8s from COCO, 60 epochs, patience 20, seed 42, the val sets) is unchanged.

Writes yolo_pilot/datasets/fa_fold<f>/cfbt/{bt_inner<k>_train.txt, bt_inner<k>_heldout.txt, data_cfjx<k>.yaml}
and v4_grounded_next/runs/crossfit_yolo_joint_btcf/fold_<f>/btxrd_inner_split.json.
"""
import json
import sys
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
PILOT = ROOT / "yolo_pilot"
K_INNER, SEED = 3, 20261111


def main(fold):
    gt = json.loads((PILOT / "datasets/btxrd_pilot/gt.json").read_text())
    files = {p.stem: p for p in (PILOT / "datasets/btxrd_pilot/images/train").iterdir()}
    ids = sorted(i for i, g in gt.items() if g["role"] == "train")
    assert ids == sorted(files), "BTXRD train images and gt.json disagree"
    y = [int(gt[i]["tumor"]) for i in ids]
    groups = [int(gt[i]["group"]) for i in ids]
    inner = {}
    for k, (_, held) in enumerate(StratifiedGroupKFold(K_INNER, shuffle=True, random_state=SEED).split(ids, y, groups)):
        inner[str(k)] = sorted(ids[j] for j in held)
    where = {}
    for k, held in inner.items():
        for i in held:
            assert where.setdefault(gt[i]["group"], k) == k, "pseudo-patient group split across inner folds"
    assert sorted(i for v in inner.values() for i in v) == ids

    fa_cf = PILOT / f"datasets/fa_fold{fold}/cf"
    out = PILOT / f"datasets/fa_fold{fold}/cfbt"
    out.mkdir(exist_ok=False)
    fa_val = f"fa_fold{fold}/images/val"
    stats = {}
    for k, held in inner.items():
        hs = set(held)
        (out / f"bt_inner{k}_train.txt").write_text("\n".join(str(files[i]) for i in ids if i not in hs) + "\n")
        (out / f"bt_inner{k}_heldout.txt").write_text("\n".join(str(files[i]) for i in held) + "\n")
        assert (fa_cf / f"inner{k}_train_os3.txt").exists()
        (out / f"data_cfjx{k}.yaml").write_text(
            f"path: {PILOT / 'datasets'}\ntrain:\n  - fa_fold{fold}/cf/inner{k}_train_os3.txt\n"
            f"  - fa_fold{fold}/cfbt/bt_inner{k}_train.txt\nval:\n  - {fa_val}\n  - btxrd_pilot/images/val\n"
            "names:\n  0: fracture\n  1: bone_lesion\n")
        stats[k] = {"bt_heldout": len(held), "bt_heldout_tumour": sum(gt[i]["tumor"] for i in held),
                    "bt_heldout_malignant": sum(gt[i]["malignant"] for i in held), "bt_train": len(ids) - len(held)}
    doc = {"outer_fold": str(fold), "k_inner": K_INNER, "seed": SEED, "stratify": "tumor", "group": "BTXRD group",
           "images": len(ids), "inner": inner, "inner_stats": stats}
    od = ROOT / f"v4_grounded_next/runs/crossfit_yolo_joint_btcf/fold_{fold}"
    od.mkdir(parents=True, exist_ok=True)
    with (od / "btxrd_inner_split.json").open("x") as f:
        json.dump(doc, f, indent=1)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
