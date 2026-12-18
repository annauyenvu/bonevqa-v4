"""Hình 3 ca BTXRD (test gộp, JF fold 0): thông tin vị trí tổn thương làm đổi chẩn đoán. Khung xanh lá: hộp tổn thương của nhãn.
Chạy: BoneMedVQA/.venv/bin/python -I hinh_ca_tri_thuc.py"""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT = Path("/Users/uyen/Downloads/BONEVQA"); HERE = Path(__file__).resolve().parents[1]
IMG = ROOT / "yolo_pilot/data_raw/btxrd/BTXRD/images"; GT = json.load(open(ROOT / "yolo_pilot/datasets/btxrd_pilot/gt.json"))
VI = {"multiple osteochondromas": "đa u xương sụn", "osteochondroma": "u xương sụn", "osteosarcoma": "sarcoma xương", "simple bone cyst": "nang xương đơn độc"}
BONE = {"tibia": "chày", "fibula": "mác", "femur": "đùi", "foot": "bàn chân", "ulna": "trụ", "hand": "bàn tay"}
CASES = [("BT_IMG000660", "multiple osteochondromas", "osteochondroma", "multiple osteochondromas", ["tibia", "fibula", "femur"], 10, "(a) Vị trí sửa đúng"),
         ("BT_IMG000454", "simple bone cyst", "osteochondroma", "simple bone cyst", ["hand"], 53, "(b) Vị trí sửa đúng"),
         ("BT_IMG000108", "osteosarcoma", "osteosarcoma", "multiple osteochondromas", ["ulna"], None, "(c) Vị trí làm sai")]
F = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"; ft, fs = ImageFont.truetype(F, 17), ImageFont.truetype(F, 14)
H, W = 380, 360; tiles = []
for iid, truth, a, b, bones, age, title in CASES:
    im = Image.open(IMG / f"{iid[3:]}.jpeg").convert("RGB"); s = min(H / im.height, W / im.width)
    im = im.resize((int(im.width * s), int(im.height * s))); d = ImageDraw.Draw(im)
    for bx in GT[iid]["boxes"]:
        d.rectangle([bx[0] * s, bx[1] * s, bx[2] * s, bx[3] * s], outline=(40, 200, 60), width=3)
    t = Image.new("RGB", (W + 20, H + 108), "white"); t.paste(im, ((W + 20 - im.width) // 2, 0)); dd = ImageDraw.Draw(t)
    dd.text((6, H + 6), title, fill=(0, 0, 0), font=ft)
    dd.text((6, H + 30), f"{iid}; nhãn: {VI[truth]}", fill=(70, 70, 70), font=fs)
    dd.text((6, H + 50), f"Chỉ ảnh: {VI[a]}", fill=(70, 70, 70), font=fs)
    dd.text((6, H + 70), f"Ảnh + vị trí ({', '.join(BONE[x] for x in bones)}): {VI[b]}", fill=(70, 70, 70), font=fs)
    tiles.append(t)
out = Image.new("RGB", (3 * (W + 28), H + 112), "white")
for k, t in enumerate(tiles): out.paste(t, (k * (W + 28), 0))
out.save(HERE / "ket_qua/ca_tri_thuc_vi_tri.png"); print("ok", out.size)
