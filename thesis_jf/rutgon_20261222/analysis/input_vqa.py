"""Bước 2: BoneVQA (cấu hình cuối) trả lời câu gãy xương trên ảnh đã biến đổi, với hộp của bước 1."""
import json, sys, time
from pathlib import Path
import torch
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from input_tf import CONDS, transform
from scripts.mechanism_tests import load_arm
from vg.paths import RUNS, read_json
from vg.trainer import FoldData, evaluate_canonical
torch.set_num_threads(4); t0 = time.time()
for f in sys.argv[1:]:
    pf = RUNS / f"crossfit_yolo_joint_sweep/r0.02/fold_{f}/proposals_fold{f}.json"; thr = read_json(pf)["thresholds"]["outer"]
    model, _, _ = load_arm(f"final_fold{f}/V4-CF_yolojoint_btxrd_r0.02", f, "cpu")
    data = FoldData(f, "insample_v4", str(pf)); raw = data._samples; ref = dict(data.props["test"])
    for c in CONDS:
        out = H / f"input/pred_f{f}_{c}.json"
        if out.exists(): continue
        bf = H / f"input/boxes_f{f}_{c}.json"
        while not bf.exists() or time.time() - bf.stat().st_mtime < 5: time.sleep(5)
        B = read_json(bf)
        data.props["test"] = {i: [b for b in sorted(B[i], key=lambda b: -b[4]) if b[4] >= thr][:3] for i in ref}
        def samples(role, idxs, c=c):
            recs, ims = raw(role, idxs); return recs, [transform(im, c, r["image_id"]) for r, im in zip(recs, ims)]
        data._samples = samples
        _, rows = evaluate_canonical(model, data, "test")
        out.write_text(json.dumps([{k: r[k] for k in ("image_id", "y", "m", "p_final")} for r in rows], default=float))
        if c == "none":
            old = {r["image_id"]: r["p_final"] for r in read_json(RUNS / f"yolo_ablation/fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_test.json")["rows"]}
            print("parity fold", f, "max|dp|", max(abs(old[r["image_id"]] - r["p_final"]) for r in rows),
                  "same m", sum(bool(ref[r["image_id"]]) == r["m"] for r in rows), "/", len(rows), flush=True)
        print(f, c, len(rows), round(time.time() - t0), "s", flush=True)
