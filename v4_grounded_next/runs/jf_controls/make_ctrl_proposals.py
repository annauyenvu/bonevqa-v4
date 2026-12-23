"""Placebo and grid proposal files for the retrained JF controls (all roles, FracAtlas and BTXRD), same schema and keys.
Placebo rule = yolo_pilot/code/loc_folds.py: same size, mean grey > 40, IoU 0 with every annotated lesion, IoU < 0.1 with the
original box; count and scores kept.  Grid: top-left, top-right, bottom-left quadrants on every image (rule of V4_grid), score 1.
    yolo_pilot/venv/bin/python -I make_ctrl_proposals.py <fold>
"""
import json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
R = Path("/Users/uyen/Downloads/BONEVQA"); SW = R / "v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02"
OUT = R / "v4_grounded_next/runs/jf_controls/proposals"; OUT.mkdir(exist_ok=True)
f = int(sys.argv[1]); rng = random.Random(20261223 + f)
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
gt = json.load(open(R / f"yolo_pilot/datasets/fa_fold{f}/gt.json"))
fa_files = {p.stem: p for p in (R / f"yolo_pilot/datasets/fa_fold{f}/images").rglob("*.*") if p.suffix.lower() in (".jpg", ".png", ".jpeg")}
bt = {}
for s in ("train", "val", "test", "external"):
    for r in json.load(open(R / f"yolo_pilot/datasets/btxrd_vqa/vqa_{s}.json")):
        bt[r["image_id"]] = (R / "yolo_pilot/data_raw/btxrd/BTXRD" / r["image"], [b[:4] for b in (r["boxes"] or [])])
cache = {}
def load(iid):
    if iid not in cache:
        path, boxes = (fa_files[iid], gt[iid]["boxes"]) if iid in gt else bt[iid]
        im = ImageOps.exif_transpose(Image.open(path)).convert("L"); w, h = im.size
        cache[iid] = (np.asarray(im.resize((max(1, w // 8), max(1, h // 8)))), w, h, boxes)
    return cache[iid]
st = {"boxes": 0, "on_bone": 0, "off_bone": 0, "kept_unmoved": 0}
def move(iid, b):
    arr, w, h, fx = load(iid); bw, bh = b[2]-b[0], b[3]-b[1]; st["boxes"] += 1
    for strict in (True, False):
        for _ in range(400):
            x = rng.uniform(0, max(1.0, w - bw)); y = rng.uniform(0, max(1.0, h - bh)); c = [x, y, x + bw, y + bh]
            if any(iou(c, g) > 0 for g in fx) or iou(c, b) >= 0.1: continue
            q = arr[int(y)//8:int(y+bh)//8+1, int(x)//8:int(x+bw)//8+1]
            if strict and (q.size == 0 or q.mean() <= 40): continue
            st["on_bone" if strict else "off_bone"] += 1; return c + [b[4]]
    st["kept_unmoved"] += 1; return b
def grid(iid):
    _, w, h, _ = load(iid); return [[0, 0, w/2, h/2, 1.0], [w/2, 0, w, h/2, 1.0], [0, h/2, w/2, h, 1.0]]
for name, src, keys in ((f"fold{f}", SW / f"fold_{f}/proposals_fold{f}.json", ("train", "train_insample_audit_only", "model_val", "calibration", "test")),
                        (f"btxrd_fold{f}", SW / f"btxrd_fold{f}/proposals_btxrd_insample.json", ("train_insample_audit_only", "model_val", "test", "external"))):
    doc = json.load(open(src))
    for kind in ("placebo", "grid"):
        dst = OUT / f"{kind}_{name}.json"
        if dst.exists(): continue
        for k in st: st[k] = 0
        d = dict(doc)
        for k in keys:
            d[k] = {i: ([move(i, b) for b in v] if kind == "placebo" else grid(i)) for i, v in doc[k].items()}
        d["intervention"] = {"kind": kind, "seed": 20261223 + f, "source": str(src), "stats": dict(st)}
        dst.write_text(json.dumps(d)); print(dst.name, d["intervention"]["stats"], flush=True)
