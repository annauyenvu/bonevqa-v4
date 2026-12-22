"""Bước 1: YOLOv8s của từng fold trên ảnh test đã biến đổi; giữ mọi hộp gãy xương >= 0,001."""
import json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
P = Path("/Users/uyen/Downloads/BONEVQA/yolo_pilot"); os.environ.setdefault("YOLO_CONFIG_DIR", str(P / ".ultralytics"))
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from input_tf import CONDS, transform
from ultralytics import YOLO, settings
settings.update({"sync": False}); t0 = time.time()
for f in map(int, sys.argv[1:]):
    m = YOLO(str(P / f"runs/yolo/fa_btxrd_os3{'' if f == 0 else f'_f{f}'}/weights/best.pt"))
    files = sorted(p for p in (P / f"datasets/fa_fold{f}/images/test").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for c in CONDS:
        out = H / f"input/boxes_f{f}_{c}.json"
        if out.exists(): continue
        B = {}
        for i in range(0, len(files), 16):
            ch = files[i:i + 16]
            ims = [np.asarray(transform(Image.open(p), c, p.stem))[:, :, ::-1].copy() for p in ch]
            for p, r in zip(ch, m.predict(ims, imgsz=640, conf=0.001, iou=0.7, max_det=100, device="cpu", verbose=False)):
                B[p.stem] = [[*b, float(s)] for b, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(k) == 0]
        out.write_text(json.dumps(B)); print(f, c, len(B), round(time.time() - t0), "s", flush=True)
