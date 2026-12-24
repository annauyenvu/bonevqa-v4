"""BoneVQA (seed 42) on model-val images: needed to fit BoneVQA + S on the same images as every other model.  source env.sh; $PY jf_modelval.py <fold>"""
import json, sys, torch
from pathlib import Path
ROOT = Path("/Users/uyen/Downloads/BONEVQA"); VG = ROOT / "v4_grounded_next"; sys.path[:0] = [str(VG), str(ROOT / "refactor_v2")]
from vg.kg import load_kg_arm
from vg.trainer import FoldData
torch.set_num_threads(2)
for f in sys.argv[1:]:
    m, _, sha = load_kg_arm(f"final_fold{f}/V4-CF_yolojoint_btxrd_r0.02", f, "cpu"); d = FoldData(f, "insample_v4", str(VG / f"runs/crossfit_yolo_joint_sweep/r0.02/fold_{f}/proposals_fold{f}.json")); o = {}
    for role in ("model_val", "calibration"):
        o[role] = {}; ids = d.canonical_indices(role)
        with torch.no_grad():
            for k in range(0, len(ids), 8):
                r, _, b = d.eval_batch(role, ids[k:k+8]); o[role].update({x["image_id"]: p for x, p in zip(r, m.infer(b)["p_final"].tolist())})
    old = {r["image_id"]: r["p_final"] for r in json.load(open(VG / f"runs/yolo_ablation/fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_calibration.json"))["rows"]}
    json.dump(dict(sha=sha, p=o), open(VG / f"runs/revision_v9/preds/jf_calval_fold{f}.json", "w")); print("done", f, len(o["model_val"]), "max diff to stored calibration", max(abs(old[i] - o["calibration"][i]) for i in old), flush=True)
