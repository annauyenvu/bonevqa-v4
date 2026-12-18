"""Hình 6 ca minh hoạ detector so với JF (từ ket_qua/detector_vs_vqa.json), chú thích tiếng Việt.
Khung xanh lá: ổ gãy theo nhãn. Khung đỏ: hộp detector >= ngưỡng hiển thị. Khung cam nét đứt: hộp dưới ngưỡng hiển thị
nhưng >= mức proposal đưa vào JF.
Chạy: BoneMedVQA/.venv/bin/python -I hinh_ca_minh_hoa.py
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
IMG = ROOT / ".evaluation_runtime/data/fracatlas/FracAtlas/images"
PRED = ROOT / "yolo_pilot/runs/pred"
SUM = json.load(open(ROOT / "yolo_pilot/runs/summary_final/summary.json"))["detector"]
HERE = Path(__file__).resolve().parents[1]
R = json.load(open(HERE / "ket_qua/detector_vs_vqa.json"))
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
f_t, f_s = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 14)
PICK = [("TH2b_detector_bo_sot_JF_dung", "IMG0003954", "(a) Detector bỏ sót; JF không có hộp, vẫn đúng"),
        ("TH2b_bo_sot_JF_co_proposal_thap_dung", "IMG0002549", "(b) Hộp dưới ngưỡng hiển thị; JF dùng làm gợi ý"),
        ("TH2a_hop_sai_cho_JF_dung", "IMG0002425", "(c) Hộp sai chỗ; JF vẫn trả lời “có”"),
        ("TH2c_detector_bao_dong_gia_JF_dung", "IMG0000912", "(d) Detector báo động giả; JF trả lời “không”"),
        ("TH1_detector_dung_JF_sai", "IMG0003626", "(e) Detector đúng chỗ; JF trả lời “không”"),
        ("TH2b_detector_bo_sot_JF_cung_sai", "IMG0003077", "(f) Detector bỏ sót, JF và Base cùng sai")]
H, W = 430, 400
vn = lambda x: f"{x:.2f}".replace(".", ",")
tiles = []
for key, iid, title in PICK:
    c = next(x for x in R["ca_minh_hoa"][key] if x["image_id"] == iid)
    f = c["fold"]; pre = "" if f == 0 else f"f{f}_"
    lvl = SUM[str(f)]["fracatlas"]["v4_threshold"]
    allb = json.load(open(PRED / f"{pre}fa_btxrd_cls0.json"))["boxes"].get(iid, [])
    im = Image.open(IMG / ("Fractured" if c["y"] else "Non_fractured") / f"{iid}.jpg").convert("RGB")
    s = min(H / im.height, W / im.width); im = im.resize((int(im.width * s), int(im.height * s)))
    d = ImageDraw.Draw(im)
    for b in c["gt_boxes"]:
        d.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=(40, 200, 60), width=3)
    for b in allb:
        if b[4] >= c["thr"]:
            d.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=(235, 40, 40), width=3)
            d.text((b[0] * s, max(0, b[1] * s - 17)), vn(b[4]), fill=(235, 40, 40), font=f_s)
        elif b[4] >= lvl:
            x0, y0, x1, y1 = b[0] * s, b[1] * s, b[2] * s, b[3] * s
            for k in range(int(x0), int(x1), 8):
                d.line([k, y0, min(k + 4, x1), y0], fill=(245, 150, 30), width=3); d.line([k, y1, min(k + 4, x1), y1], fill=(245, 150, 30), width=3)
            for k in range(int(y0), int(y1), 8):
                d.line([x0, k, x0, min(k + 4, y1)], fill=(245, 150, 30), width=3); d.line([x1, k, x1, min(k + 4, y1)], fill=(245, 150, 30), width=3)
            d.text((x0, max(0, y0 - 17)), vn(b[4]), fill=(245, 150, 30), font=f_s)
    tile = Image.new("RGB", (W + 20, H + 112), "white")
    tile.paste(im, ((W + 20 - im.width) // 2, 0))
    t = ImageDraw.Draw(tile)
    t.text((6, H + 6), title, fill=(0, 0, 0), font=f_t)
    t.text((6, H + 32), f"{iid}, fold {f}; nhãn: {'gãy' if c['y'] else 'không gãy'}", fill=(70, 70, 70), font=f_s)
    t.text((6, H + 52), f"P(gãy): JF {vn(c['p_jf'])} · Base {vn(c['p_base'])} · hộp cao nhất {vn(c['det_top'])}", fill=(70, 70, 70), font=f_s)
    t.text((6, H + 72), f"Ngưỡng hiển thị {vn(c['thr'])} · mức proposal {vn(lvl)} · JF {'có' if c['m'] else 'không có'} proposal", fill=(70, 70, 70), font=f_s)
    tiles.append(tile)
cols = 3
out = Image.new("RGB", (cols * (W + 28), 2 * (H + 120)), "white")
for k, t in enumerate(tiles):
    out.paste(t, ((k % cols) * (W + 28), (k // cols) * (H + 120)))
out.save(HERE / "ket_qua/ca_minh_hoa_detector_vs_jf.png")
print("ok", out.size)
