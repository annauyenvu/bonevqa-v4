"""Mục 6, 7, 9: ca minh hoạ thông tin vị trí tổn thương (gợi ý văn bản / tiên nghiệm) sửa chẩn đoán của JF, độ nhạy theo lớp,
và độ lệch giữa tiên nghiệm tuổi kinh điển với nhãn BTXRD. Chỉ đọc điểm đã lưu (ref_JF_..._{model_val,test}.json), không chạy mô hình.
Chạy: source v4_grounded_next/env.sh && cd $VG && $PY -m ... (xem lệnh ở cuối)
    $PY /Users/uyen/Downloads/BONEVQA/output/phan_bien_20261218/analysis/tri_thuc_ca.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

VG = Path("/Users/uyen/Downloads/BONEVQA/v4_grounded_next")
sys.path.insert(0, str(VG))
from scripts.reference_analyze import LAMS, NaiveBayes, nll  # noqa: E402
from vg.paths import read_json  # noqa: E402

NAME = "JF_v4cf_yolojoint_btxrd_r0.02"
FOLDER = VG / "runs/joint_pooled/fold_0"
VQA = Path("/Users/uyen/Downloads/BONEVQA/yolo_pilot/datasets/btxrd_vqa")
OUT = Path(__file__).resolve().parents[1] / "ket_qua"

train = read_json(VQA / "vqa_train.json")
per_image = {r["image_id"]: r for r in train if r.get("canonical") == "tumor"}
dx_train = [(per_image[r["image_id"]], r["answer"]) for r in train if r.get("canonical") == "diagnosis"]
R = {role: read_json(FOLDER / f"ref_{NAME}_{role}.json") for role in ("model_val", "test")}
cands = R["test"]["candidates"]; cidx = {c: i for i, c in enumerate(cands)}
nb = NaiveBayes([r for r, _ in dx_train], [y for _, y in dx_train], ("site",))
v = R["model_val"]["endpoints"]["diagnosis"]; vy = np.array([cidx[r["truth"]] for r in v])
ll = lambda rows: np.array([nb.loglik(r) for r in rows])
base_v = np.array([r["plain"] for r in v])
lam = min(LAMS, key=lambda t: nll(base_v + t * ll(v), vy))
rows = R["test"]["endpoints"]["diagnosis"]; y = np.array([cidx[r["truth"]] for r in rows])
p0 = np.array([r["plain"] for r in rows]).argmax(1); p1 = (np.array([r["plain"] for r in rows]) + lam * ll(rows)).argmax(1)
res = {"lambda": lam, "n": len(rows), "acc_anh": round(float((p0 == y).mean()), 3), "acc_anh_vi_tri": round(float((p1 == y).mean()), 3),
       "sua_dung": int(((p0 != y) & (p1 == y)).sum()), "lam_sai": int(((p0 == y) & (p1 != y)).sum()), "theo_lop": {}}
for c, i in cidx.items():
    m = y == i
    if m.sum():
        res["theo_lop"][c] = {"n": int(m.sum()), "do_nhay_anh": round(float((p0[m] == i).mean()), 3), "do_nhay_anh_vi_tri": round(float((p1[m] == i).mean()), 3)}
# ca minh hoạ: ảnh sai -> ảnh + vị trí đúng, ưu tiên các lớp khác lớp nhiều nhất
cases = []
for k in np.where((p0 != y) & (p1 == y))[0]:
    r = rows[k]
    cases.append({"image_id": r["image_id"], "center": r.get("center"), "truth": r["truth"], "anh": cands[p0[k]], "anh_vi_tri": cands[p1[k]],
                  "bones": r.get("bones"), "joints": r.get("joints"), "age": r.get("age"), "sex": r.get("gender")})
res["ca_sua_dung"] = Counter((c["truth"], c["anh"]) for c in cases).most_common(10)
res["ca_sua_dung"] = [list(map(str, x[0])) + [x[1]] for x in res["ca_sua_dung"]]
res["vi_du"] = [c for c in cases if c["truth"] in ("multiple osteochondromas", "synovial osteochondroma", "simple bone cyst")][:8]
res["vi_du_lam_sai"] = [{"image_id": rows[k]["image_id"], "truth": rows[k]["truth"], "anh_vi_tri": cands[p1[k]], "bones": rows[k].get("bones"), "joints": rows[k].get("joints")}
                        for k in np.where((p0 == y) & (p1 != y))[0]][:5]
# Tuổi theo chẩn đoán trên TRAIN BTXRD (đối chiếu tiên nghiệm tuổi kinh điển)
ages = {}
for r, d in dx_train:
    if r.get("age") is not None:
        ages.setdefault(d, []).append(float(r["age"]))
res["tuoi_train"] = {d: {"n": len(a), "trung_vi": float(np.median(a)), ">=40": int(sum(x >= 40 for x in a)), ">=60": int(sum(x >= 60 for x in a)),
                         "<20": int(sum(x < 20 for x in a))} for d, a in ages.items()}
print(json.dumps({k: v for k, v in res.items() if k != "vi_du"}, ensure_ascii=False, indent=1))
print(json.dumps(res["vi_du"], ensure_ascii=False))
(OUT / "tri_thuc_ca.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(list(rows[0].keys()))
