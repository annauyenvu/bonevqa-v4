"""Part B of PROTOCOL.md. source v4_grounded_next/env.sh; $PY runs/revision_v9/threshold_content.py <fold>"""
import json, random, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path("/Users/uyen/Downloads/BONEVQA"); VG = ROOT / "v4_grounded_next"; sys.path[:0] = [str(VG), str(ROOT / "refactor_v2")]
from vg.kg import load_kg_arm
from vg.trainer import FoldData
fold = int(sys.argv[1]); OUT = VG / f"runs/revision_v9/preds/r284_fold{fold}.json"; torch.set_num_threads(3); t0 = time.time()
if OUT.exists(): sys.exit()
model, started, sha = load_kg_arm(f"joint_fold{fold}/V4-CF_yolojoint_btxrd", str(fold), "cpu")
PF = VG / f"runs/crossfit_yolo_joint/fold_{fold}/proposals_fold{fold}.json"; print(json.dumps(started["overrides"])[:300], [k for k in started if "prop" in k.lower()], flush=True)
data = FoldData(str(fold), "insample_v4", str(PF)); gt = json.load(open(ROOT / f"yolo_pilot/datasets/fa_fold{fold}/gt.json"))
P = data.props["test"]; recs = data.ds["test"].records; idx = data.canonical_indices("test"); rng = random.Random(20261224 + fold)
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
orig = model._crop_tokens; st = {}
def patched(images, proposals):
    fe, va, sc, fo, bu = orig(images, proposals); fn = st.get("fn")
    if fn is not None:
        for j in range(fe.shape[0]):
            for s in range(4):
                if bool(va[j, s]): fe[j, s] = fn(st["ids"][j])
    return fe, va, sc, fo, bu
@torch.no_grad()
def tokens(role, ids):
    T = {}
    for k in range(0, len(ids), 8):
        r, ims, b = data.eval_batch(role, ids[k:k+8]); fe, va, *_ = orig(ims, b["proposals"])
        for j, x in enumerate(r): T[x["image_id"]] = [fe[j, s].clone() for s in range(4) if bool(va[j, s])]
    return T
W1 = [i for i in idx if P[recs[i]["image_id"]]]; W0 = [i for i in idx if not P[recs[i]["image_id"]]]
cal = [i for i in data.canonical_indices("calibration") if data.props["calibration"][data.ds["calibration"].records[i]["image_id"]]]
const = torch.stack([t for v in tokens("calibration", cal).values() for t in v]).mean(0); pool = [(i, t) for i, v in tokens("test", W1).items() for t in v]
model._crop_tokens = patched
@torch.no_grad()
def run(ids, props=None, fn=None):
    o = {}; st["fn"] = fn
    for k in range(0, len(ids), 8):
        r, ims, b = data.eval_batch("test", ids[k:k+8]); st["ids"] = [x["image_id"] for x in r]
        if props is not None: b["proposals"] = [props[x["image_id"]] for x in r]
        for x, p in zip(r, model.infer(b)["p_final"].tolist()): o[x["image_id"]] = p
    st["fn"] = None; return o
stat = {"boxes": 0, "on_bone": 0, "off_bone": 0, "kept_unmoved": 0}
def move(im, iid, b):
    w, h = im.size; a = np.asarray(im.convert("L").resize((max(1, w//8), max(1, h//8)))); bw, bh = b[2]-b[0], b[3]-b[1]; stat["boxes"] += 1
    for strict in (True, False):
        for _ in range(400):
            x, y = rng.uniform(0, max(1., w-bw)), rng.uniform(0, max(1., h-bh)); c = [x, y, x+bw, y+bh]
            if any(iou(c, g) > 0 for g in gt[iid]["boxes"]) or iou(c, b) >= .1: continue
            q = a[int(y)//8:int(y+bh)//8+1, int(x)//8:int(x+bw)//8+1]
            if strict and (q.size == 0 or q.mean() <= 40): continue
            stat["on_bone" if strict else "off_bone"] += 1; return c + [b[4]]
    stat["kept_unmoved"] += 1; return b
PL = {recs[i]["image_id"]: [move(data.ds["test"][i]["image"], recs[i]["image_id"], b) for b in P[recs[i]["image_id"]]] for i in W1}
C = {"real": [run(W1)], "constant": [run(W1, fn=lambda i: const)], "placebo": [run(W1, props=PL)], "removed": [run(W1, props={recs[i]["image_id"]: [] for i in W1})],
     "swap_any": [run(W1, fn=lambda iid: rng.choice([t for j, t in pool if j != iid])) for _ in range(5)]}
OUT.write_text(json.dumps(dict(fold=fold, checkpoint_sha256=sha, placebo=stat, y={recs[i]["image_id"]: int(bool(recs[i]["fractured"])) for i in idx}, nbox={recs[i]["image_id"]: len(P[recs[i]["image_id"]]) for i in idx}, **{"with": C, "without": {"real": [run(W0)]}}, seconds=time.time()-t0)))
print("done", fold, len(W1), stat, round(time.time()-t0), flush=True)
