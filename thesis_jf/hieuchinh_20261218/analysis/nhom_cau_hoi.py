"""Mục 4: nhóm câu hỏi hiểu ảnh (understanding) và sinh câu trả lời (generating); VQA so với tác vụ đơn.

Đầu vào (đã lưu): v4_grounded_next/runs/qa_families/{JF,V4}_fold{0..4}.json (đáp án của JF/V4 cho mọi câu FracAtlas test,
5 fold), dự đoán hộp YOLOv8s từng fold, ngưỡng hiển thị riêng của detector.
Chuỗi tác vụ đơn chỉ dùng detector (không học thêm), định nghĩa cho những loại câu detector trả lời trực tiếp được:
  có gãy (câu chuẩn)   -> "yes" nếu có hộp >= ngưỡng
  bất thường (mở)      -> "fracture" / "no abnormality"
  số ổ gãy (mở)        -> số hộp viết bằng chữ (zero, one, two, ...)
  nhiều ổ gãy (có/không) -> "yes" nếu >= 2 hộp
Đường cơ sở không nhìn ảnh: đáp án phổ biến nhất của từng mẫu câu trên TRAIN (fold tương ứng).
Chạy: yolo_pilot/venv/bin/python -I nhom_cau_hoi.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
QF = ROOT / "v4_grounded_next/runs/qa_families"
PRED = ROOT / "yolo_pilot/runs/pred"
SUM = json.load(open(ROOT / "yolo_pilot/runs/summary_final/summary.json"))["detector"]
META = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json"))
OUT = Path(__file__).resolve().parents[1] / "ket_qua"
CAN = "Is there a fracture in this X-ray?"
NUM = ["zero", "one", "two", "three", "four", "five", "six"]
rng = np.random.default_rng(20261218)


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def family(q):
    ql = q.lower()
    if q == CAN: return "FA-01 Có gãy (câu chuẩn)"
    if ql.startswith("is the") and "fractured" in ql: return "FA-03 Vùng có gãy (có/không)"
    if "multiple fractures" in ql: return "FA-05 Nhiều ổ gãy (có/không)"
    if "how many" in ql: return "FA-11 Số ổ gãy (mở)"
    if "where is the fracture" in ql: return "FA-12 Vị trí gãy (mở)"
    if "abnormality" in ql: return "FA-09 Bất thường (mở)"
    if "describe" in ql: return "FA-13 Mô tả (mở)"
    if "body region" in ql: return "FA-08 Vùng cơ thể (mở)"
    if "x-ray of the" in ql: return "FA-02 Vùng cơ thể (có/không)"
    if "view" in ql: return "FA-06 Tư thế chụp (có/không)"
    if "more than one scan" in ql: return "FA-07 Nhiều phim (có/không)"
    if "hardware" in ql: return "FA-04 Dụng cụ kim loại (có/không)"
    if "type of imaging" in ql: return "FA-10 Phương thức (mở)"
    return "Khác"


# Nhóm theo năng lực cần có (định nghĩa của luận văn)
NHOM = {
    "FA-01 Có gãy (câu chuẩn)": ("Hiểu ảnh", "phát hiện"), "FA-03 Vùng có gãy (có/không)": ("Hiểu ảnh", "phát hiện theo vùng"),
    "FA-05 Nhiều ổ gãy (có/không)": ("Hiểu ảnh", "đếm"), "FA-04 Dụng cụ kim loại (có/không)": ("Hiểu ảnh", "nhận diện vật thể"),
    "FA-02 Vùng cơ thể (có/không)": ("Hiểu ảnh", "nhận diện giải phẫu"), "FA-06 Tư thế chụp (có/không)": ("Hiểu ảnh", "nhận diện tư thế"),
    "FA-07 Nhiều phim (có/không)": ("Hiểu ảnh", "bố cục ảnh"), "FA-10 Phương thức (mở)": ("Hiểu ảnh", "phương thức"),
    "FA-08 Vùng cơ thể (mở)": ("Sinh câu trả lời", "gọi tên vùng"), "FA-09 Bất thường (mở)": ("Sinh câu trả lời", "gọi tên dấu hiệu"),
    "FA-11 Số ổ gãy (mở)": ("Sinh câu trả lời", "đếm bằng lời"), "FA-12 Vị trí gãy (mở)": ("Sinh câu trả lời", "định vị bằng lời"),
    "FA-13 Mô tả (mở)": ("Sinh câu trả lời", "mô tả kết hợp"),
}
DETFAM = {"FA-01 Có gãy (câu chuẩn)", "FA-09 Bất thường (mở)", "FA-11 Số ổ gãy (mở)", "FA-05 Nhiều ổ gãy (có/không)"}


def det_answer(fam, n):
    if fam.startswith("FA-01"): return "yes" if n else "no"
    if fam.startswith("FA-09"): return "fracture" if n else "no abnormality"
    if fam.startswith("FA-11"): return NUM[min(n, 6)]
    if fam.startswith("FA-05"): return "yes" if n >= 2 else "no"


acc = defaultdict(lambda: defaultdict(list))
for f in range(5):
    pre = "" if f == 0 else f"f{f}_"
    boxes = json.load(open(PRED / f"{pre}fa_btxrd_cls0.json"))["boxes"]
    thr = SUM[str(f)]["fracatlas"]["own_best_threshold"]
    train = json.load(open(META[str(f)]["roles"]["train"]["path"]))
    maj = {}
    by_q = defaultdict(Counter)
    for r in train:
        by_q[family(r["question"])][norm(r["answer"])] += 1
    maj = {k: v.most_common(1)[0][0] for k, v in by_q.items()}
    jf = json.load(open(QF / f"JF_fold{f}.json"))["records"]
    v4 = {(r["image_id"], r["question"]): r for r in json.load(open(QF / f"V4_fold{f}.json"))["records"]}
    for r in jf:
        fam = family(r["question"]); gt = norm(r["gt"])
        acc[fam]["JF"].append(norm(r["pred"]) == gt)
        acc[fam]["V4"].append(norm(v4[(r["image_id"], r["question"])]["pred"]) == gt)
        acc[fam]["Không nhìn ảnh (đáp án phổ biến của mẫu câu)"].append(maj.get(fam) == gt)
        if fam in DETFAM:
            n = sum(b[4] >= thr for b in boxes.get(r["image_id"], []))
            acc[fam]["Chỉ detector"].append(det_answer(fam, n) == gt)


def ci(a, b, B=2000):
    a, b = np.array(a, float), np.array(b, float); n = len(a); d = []
    for _ in range(B):
        i = rng.integers(0, n, n); d.append(a[i].mean() - b[i].mean())
    return [round(float(np.quantile(d, 0.025)), 3), round(float(np.quantile(d, 0.975)), 3)]


res = {}
for fam in sorted(acc, key=lambda x: (NHOM.get(x, ("z",))[0], x)):
    d = acc[fam]; e = {"nhom": NHOM.get(fam, ("?", "?"))[0], "nang_luc": NHOM.get(fam, ("?", "?"))[1], "n": len(d["JF"])}
    for k, v in d.items():
        e[k] = round(float(np.mean(v)), 3)
    e["JF_tru_khong_nhin_anh"] = round(float(np.mean(d["JF"]) - np.mean(d["Không nhìn ảnh (đáp án phổ biến của mẫu câu)"])), 3)
    if "Chỉ detector" in d:
        e["JF_tru_chi_detector"] = round(float(np.mean(d["JF"]) - np.mean(d["Chỉ detector"])), 3)
        e["JF_tru_chi_detector_ci"] = ci(d["JF"], d["Chỉ detector"])
    res[fam] = e
for g in ("Hiểu ảnh", "Sinh câu trả lời"):
    fams = [k for k in res if res[k].get("nhom") == g]
    allj = sum((acc[k]["JF"] for k in fams), []); allm = sum((acc[k]["Không nhìn ảnh (đáp án phổ biến của mẫu câu)"] for k in fams), [])
    res[f"TỔNG {g}"] = {"n": len(allj), "JF": round(float(np.mean(allj)), 3), "Không nhìn ảnh": round(float(np.mean(allm)), 3)}
(OUT / "nhom_cau_hoi.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
for k, v in res.items():
    print(k, v)
