"""Fracture-only detector Y1 (YOLOv8s trained on FracAtlas fold 0 only) on the 2,000 GRAZPEDWRI-DX images (review point 7, post hoc).
Same call as ext_yolo.py (imgsz 640, conf 0.001, iou 0.7, max_det 100), on MPS; parity against stored CPU boxes is checked first.
    yolo_pilot/venv/bin/python -I ext_y1.py"""
import json, os
from pathlib import Path
R = Path("/Users/uyen/Downloads/BONEVQA"); os.environ.setdefault("YOLO_CONFIG_DIR", str(R / "yolo_pilot/.ultralytics"))
from ultralytics import YOLO, settings
settings.update({"sync": False}); OUT = Path(__file__).resolve().parents[1] / "results/grazped_y1_fold0.json"
def boxes(m, files):
    o = {}
    for a in range(0, len(files), 16):
        c = files[a:a+16]
        for f, r in zip(c, m.predict([str(p) for p in c], imgsz=640, conf=0.001, iou=0.7, max_det=100, device="mps", verbose=False)):
            o[f.stem] = sorted([[*b, float(s)] for b, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(k) == 0], key=lambda x: -x[4])
    return o
G = sorted((R / "v4_grounded_next/cache/grazped8").glob("*.png"))
y2 = YOLO(str(R / "yolo_pilot/runs/yolo/fa_btxrd_os3/weights/best.pt")); st = json.load(open(R / "v4_grounded_next/runs/external_grazped/yolo_fold0.json"))["boxes"]
q = boxes(y2, G[:96]); d = [abs((v[0][4] if v else 0) - (st[i]["0"][0][4] if st[i]["0"] else 0)) for i, v in q.items()]; print("parity max |ds|", max(d))
y1 = YOLO(str(R / "yolo_pilot/runs/yolo/fa_os3/weights/best.pt"))
val = sorted(p for p in (R / "yolo_pilot/datasets/fa_fold0/images/val").glob("*.*") if p.suffix.lower() in (".jpg", ".png")); test = sorted(p for p in (R / "yolo_pilot/datasets/fa_fold0/images/test").glob("*.*") if p.suffix.lower() in (".jpg", ".png"))
OUT.write_text(json.dumps({"parity_max": max(d), "grazped": boxes(y1, G), "fa_val": boxes(y1, val), "fa_test": boxes(y1, test)})); print("done", len(G), len(val), len(test))
