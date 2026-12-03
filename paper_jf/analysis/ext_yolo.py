"""External evaluation, step 1 (yolo_pilot/venv): 8-bit canonical images + detector boxes of each fold.

    yolo_pilot/venv/bin/python -I ext_yolo.py prep            # 2,000 GRAZPEDWRI-DX images -> 8-bit PNG cache
    yolo_pilot/venv/bin/python -I ext_yolo.py predict <fold>  # all boxes (score >= 0.001) of the fold's main detector
    yolo_pilot/venv/bin/python -I ext_yolo.py parity          # same call on 40 FracAtlas fold-0 test images vs stored boxes

Detector call identical to yolo_pilot/code/predict_yolo.py: imgsz 640, conf 0.001, iou 0.7, max_det 100, device cpu.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
OUT = ROOT / "v4_grounded_next/runs/external_grazped"
CACHE = ROOT / "v4_grounded_next/cache/grazped8"
GZ = ROOT / ".evaluation_runtime/data/external_grazpedwri/images"
SAMPLE = ROOT / "refactor_v2/reports/access_v1/external/sample.json"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "yolo_pilot/.ultralytics"))


def load8(p):
    """Same rule as refactor_v2/experiments/access_external_v1.load: 16-bit -> 8-bit over the full range, then canonicalize."""
    im = Image.open(p)
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, dtype=np.float64); a = a / (65535.0 if a.max() > 255 else 255.0) * 255.0
        im = Image.fromarray(a.astype(np.uint8))
    return ImageOps.exif_transpose(im).convert("RGB")


def prep():
    CACHE.mkdir(parents=True, exist_ok=True)
    ids = json.load(open(SAMPLE))["ids"]; paths = {p.stem: p for p in GZ.rglob("*.png")}
    for k, i in enumerate(ids):
        dst = CACHE / f"{i}.png"
        if not dst.exists():
            load8(paths[i]).convert("L").save(dst)  # equal channels: grey PNG holds the same pixels
        if k % 200 == 0:
            print(k, flush=True)


def detector(fold):
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    w = ROOT / "yolo_pilot/runs/yolo" / ("fa_btxrd_os3" if str(fold) == "0" else f"fa_btxrd_os3_f{fold}") / "weights/best.pt"
    return YOLO(str(w))


def boxes(model, files):
    out = {}
    for off in range(0, len(files), 16):
        chunk = files[off:off + 16]
        for f, r in zip(chunk, model.predict([str(p) for p in chunk], imgsz=640, conf=0.001, iou=0.7, max_det=100, device="cpu", verbose=False)):
            d = {"0": [], "1": []}
            for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                d[str(int(c))].append([*b, float(s)])
            for k in d:
                d[k].sort(key=lambda x: -x[4])
            out[Path(f).stem] = d
    return out


def predict(fold):
    dest = OUT / f"yolo_fold{fold}.json"
    if dest.exists():
        return
    ids = json.load(open(SAMPLE))["ids"]
    res = boxes(detector(fold), [CACHE / f"{i}.png" for i in ids])
    dest.write_text(json.dumps({"fold": str(fold), "n": len(res), "boxes": res}))
    print("fold", fold, "done", len(res))


def parity():
    """Fold-0 FracAtlas test: rerun the detector on the original JPEGs and compare the class-0 boxes with the stored file."""
    stored = json.load(open(ROOT / "yolo_pilot/runs/pred/fa_btxrd_cls0.json"))["boxes"]
    rows = json.load(open(ROOT / "v4_grounded_next/runs/yolo_ablation/fold_0/JF_v4cf_yolojoint_btxrd_r0.02_test.json"))["rows"][:40]
    files = [ROOT / f"yolo_pilot/datasets/fa_fold0/images/test/{r['image_id']}.jpg" for r in rows]
    new = boxes(detector(0), files)
    d = []
    for r in rows:
        a = stored.get(r["image_id"], [])[:3]; b = new[r["image_id"]]["0"][:3]
        d.append(max([abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q)], default=0.0) if len(a) == len(b) else 999)
    print("parity: images", len(d), "max abs diff of top-3 boxes", max(d), "mismatched counts", sum(x == 999 for x in d))


if __name__ == "__main__":
    {"prep": prep, "parity": parity}.get(sys.argv[1], lambda: predict(sys.argv[2]))()
