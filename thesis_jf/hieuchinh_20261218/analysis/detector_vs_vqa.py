"""Detector riêng so với VQA (JF) trên câu "có gãy xương không", 5 fold FracAtlas gộp (4.013 ảnh test).

Chỉ đọc dự đoán đã lưu, không huấn luyện, không suy luận lại.
  - Detector: YOLOv8s hai lớp của từng fold, lớp gãy xương, ở điểm vận hành RIÊNG của detector (F1 hộp tối đa ở IoU 0,5
    trên model_val; đây là ngưỡng hiển thị hộp cho bác sĩ). Quyết định ảnh: "có gãy" nếu có ít nhất một hộp >= ngưỡng.
    Một hộp "đúng chỗ" khi IoU >= 0,5 với một hộp gãy của nhãn (đúng định nghĩa box precision/recall@0,5 của luận văn);
    phân tích độ nhạy lặp lại với IoU >= 0,25.
  - JF: p_final của câu hỏi chuẩn, ngưỡng 0,5 (không chỉnh trên test).
  - Base: mô hình cùng kiến trúc, không dùng vùng (refactor_v2 local_noaux_refinement_v1 / B).
  - JF, hộp dời về đúng chỗ (oracleloc): giữ nguyên ảnh nào có hộp và số hộp, nhưng mỗi hộp được dời về đúng vị trí ổ gãy
    của nhãn (TH1 lý tưởng: detector "đóng đúng vùng"); JF, hộp đặt ngẫu nhiên (placebo): giữ số hộp, đặt sai chỗ.
Phân tầng theo tình huống của detector:
  TH1  ảnh gãy, detector có hộp đúng chỗ
  TH2a ảnh gãy, detector có hộp nhưng sai chỗ (không hộp nào IoU >= ngưỡng)
  TH2b ảnh gãy, detector không có hộp (bỏ sót)
  TH2c ảnh không gãy, detector có hộp (báo động giả)
  TH0  ảnh không gãy, detector không có hộp (đúng âm tính)
Chạy: yolo_pilot/venv/bin/python -I detector_vs_vqa.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
YA = ROOT / "v4_grounded_next/runs/yolo_ablation"
PRED = ROOT / "yolo_pilot/runs/pred"
GT = ROOT / "yolo_pilot/datasets"
BDIR = ROOT / "refactor_v2/reports/local_noaux_refinement_v1"
SUM = json.load(open(ROOT / "yolo_pilot/runs/summary_final/summary.json"))["detector"]
OUT = Path(__file__).resolve().parents[1] / "ket_qua"
OUT.mkdir(exist_ok=True)
CAN = "Is there a fracture in this X-ray?"
rng = np.random.default_rng(20261218)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ap(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y); last = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def auroc(y, p):
    from itertools import product  # noqa
    o = np.argsort(p, kind="mergesort"); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    # trung bình hạng cho các giá trị bằng nhau
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


rows = []
for f in range(5):
    pre = "" if f == 0 else f"f{f}_"
    gt = json.load(open(GT / f"fa_fold{f}/gt.json"))
    boxes = json.load(open(PRED / f"{pre}fa_btxrd_cls0.json"))["boxes"]
    thr = SUM[str(f)]["fracatlas"]["own_best_threshold"]
    jf = {r["image_id"]: r for r in json.load(open(YA / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_test.json"))["rows"]}
    orc = {r["image_id"]: r for r in json.load(open(YA / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_oracleloc_test.json"))["rows"]}
    plc = {r["image_id"]: r for r in json.load(open(YA / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_placebo_test.json"))["rows"]}
    base = {r["image_id"]: float(r["p_yes"]) for r in json.load(open(BDIR / f"fold_{f}/B/test_predictions.json"))["records"] if r["question"] == CAN}
    for i in sorted(jf):
        g = gt[i]; y = int(jf[i]["y"]); assert y == int(g["fractured"])
        det = [b for b in boxes.get(i, []) if b[4] >= thr]
        best_iou = max((iou(b[:4], t) for b in det for t in g["boxes"]), default=0.0)
        rows.append(dict(fold=f, image_id=i, y=y, hardware=int(g.get("hardware", 0)), n_gt=len(g["boxes"]),
                         det_n=len(det), det_top=max((b[4] for b in boxes.get(i, [])), default=0.0),
                         det_best_iou=best_iou, det_boxes=det, gt_boxes=g["boxes"], thr=thr,
                         p_jf=float(jf[i]["p_final"]), m=bool(jf[i]["m"]), p_orc=float(orc[i]["p_final"]), p_plc=float(plc[i]["p_final"]), p_base=base[i]))
print("ảnh", len(rows), "gãy", sum(r["y"] for r in rows))


def stratum(r, iou_min):
    if r["y"] == 1:
        if r["det_n"] == 0:
            return "TH2b"
        return "TH1" if r["det_best_iou"] >= iou_min else "TH2a"
    return "TH2c" if r["det_n"] > 0 else "TH0"


def conf(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    sens = tp / (tp + fn); spec = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else float("nan")
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, do_nhay=round(sens, 3), do_dac_hieu=round(spec, 3), precision=round(prec, 3),
                f1=round(2 * prec * sens / (prec + sens), 3), do_chinh_xac=round((tp + tn) / len(y), 3),
                ba=round((sens + spec) / 2, 3))


y = np.array([r["y"] for r in rows])
det_yes = np.array([int(r["det_n"] > 0) for r in rows])
pj = np.array([r["p_jf"] for r in rows]); po = np.array([r["p_orc"] for r in rows]); pb = np.array([r["p_base"] for r in rows]); pp = np.array([r["p_plc"] for r in rows])
jf_yes = (pj >= 0.5).astype(int); orc_yes = (po >= 0.5).astype(int); base_yes = (pb >= 0.5).astype(int)
dtop = np.array([r["det_top"] for r in rows])
res = {"n": len(rows), "n_gay": int(y.sum()),
       "nguong_detector_theo_fold": {f: round(SUM[str(f)]["fracatlas"]["own_best_threshold"], 3) for f in range(5)},
       "ma_tran_nham_lan": {"Detector riêng (có hộp ở ngưỡng riêng)": conf(y, det_yes), "JF (p >= 0,5)": conf(y, jf_yes),
                            "Base, không vùng (p >= 0,5)": conf(y, base_yes), "JF, hộp dời đúng chỗ (p >= 0,5)": conf(y, orc_yes), "JF, hộp đặt ngẫu nhiên (p >= 0,5)": conf(y, (pp >= 0.5).astype(int))},
       "xep_hang": {"Detector riêng (điểm hộp cao nhất)": {"auprc": round(ap(y, dtop), 3), "auroc": round(auroc(y, dtop), 3)},
                    "JF": {"auprc": round(ap(y, pj), 3), "auroc": round(auroc(y, pj), 3)},
                    "Base": {"auprc": round(ap(y, pb), 3), "auroc": round(auroc(y, pb), 3)},
                    "JF, hộp dời đúng chỗ": {"auprc": round(ap(y, po), 3), "auroc": round(auroc(y, po), 3)},
                    "JF, hộp đặt ngẫu nhiên": {"auprc": round(ap(y, pp), 3), "auroc": round(auroc(y, pp), 3)}}}
res["doi_quyet_dinh"] = {"hop_doi_dung_cho": int(((po >= 0.5) != (pj >= 0.5)).sum()), "hop_ngau_nhien": int(((pp >= 0.5) != (pj >= 0.5)).sum()),
                         "anh_co_p_khac_khi_doi_cho": int((np.abs(po - pj) > 1e-6).sum()), "max_chenh_p_doi_cho": round(float(np.abs(po - pj).max()), 3)}

# Bootstrap ghép cặp theo ảnh cho chênh độ chính xác JF - detector
def boot_diff(a, b, B=2000):
    n = len(a); d = []
    for _ in range(B):
        i = rng.integers(0, n, n); d.append(a[i].mean() - b[i].mean())
    return [round(float(np.quantile(d, 0.025)), 3), round(float(np.quantile(d, 0.975)), 3)]


cj = (jf_yes == y).astype(float); cd = (det_yes == y).astype(float)
res["jf_tru_detector_do_chinh_xac"] = {"chenh": round(float(cj.mean() - cd.mean()), 3), "ci95": boot_diff(cj, cd)}
# Bảng chéo đúng/sai
res["bang_cheo_dung_sai"] = {"ca_hai_dung": int(((cj == 1) & (cd == 1)).sum()), "detector_dung_JF_sai": int(((cj == 0) & (cd == 1)).sum()),
                             "detector_sai_JF_dung": int(((cj == 1) & (cd == 0)).sum()), "ca_hai_sai": int(((cj == 0) & (cd == 0)).sum())}

for iou_min in (0.5, 0.25):
    st = np.array([stratum(r, iou_min) for r in rows]); tab = {}
    for s in ["TH1", "TH2a", "TH2b", "TH2c", "TH0"]:
        m = st == s
        if not m.any():
            continue
        pos = y[m][0] == 1
        e = {"so_anh": int(m.sum()), "detector_dung": int((det_yes[m] == y[m]).sum())}
        for nm, yh in (("JF", jf_yes), ("Base", base_yes), ("JF hộp đúng chỗ", orc_yes)):
            e[f"{nm}_dung"] = int((yh[m] == y[m]).sum()); e[f"{nm}_ti_le_dung"] = round(float((yh[m] == y[m]).mean()), 3)
        e["co_dung_cu_kim_loai"] = int(sum(rows[k]["hardware"] for k in np.where(m)[0]))
        mm = np.array([rows[k]["m"] for k in range(len(rows))])
        for lab, sel in (("JF_nhan_proposal", m & mm), ("JF_khong_nhan_proposal", m & ~mm)):
            e[lab] = {"so_anh": int(sel.sum()), "JF_dung": int((jf_yes[sel] == y[sel]).sum()), "Base_dung": int((base_yes[sel] == y[sel]).sum())}
        tab[s] = e
    res[f"phan_tang_IoU_{iou_min}"] = tab

# Ca minh hoạ: detector sai, JF đúng (và ngược lại), ưu tiên không có dụng cụ kim loại, p xa 0,5
st = np.array([stratum(r, 0.5) for r in rows])
def pick(mask, key, k):
    idx = [i for i in np.where(mask)[0] if rows[i]["hardware"] == 0]
    idx.sort(key=key)
    return idx[:k]
mm = np.array([r["m"] for r in rows])
cases = {
    "TH2c_detector_bao_dong_gia_JF_dung": pick((st == "TH2c") & (jf_yes == 0) & mm, lambda i: rows[i]["p_jf"] - rows[i]["det_top"], 6),
    "TH2a_hop_sai_cho_JF_dung": pick((st == "TH2a") & (jf_yes == 1) & mm, lambda i: rows[i]["det_best_iou"] + rows[i]["p_base"], 6),
    "TH2b_detector_bo_sot_JF_dung": pick((st == "TH2b") & (jf_yes == 1) & ~mm, lambda i: rows[i]["p_base"] - rows[i]["p_jf"], 8),
    "TH2b_bo_sot_JF_co_proposal_thap_dung": pick((st == "TH2b") & (jf_yes == 1) & mm, lambda i: rows[i]["p_base"] - rows[i]["p_jf"], 4),
    "TH1_detector_dung_JF_sai": pick((st == "TH1") & (jf_yes == 0), lambda i: rows[i]["p_jf"], 4),
    "TH2b_detector_bo_sot_JF_cung_sai": pick((st == "TH2b") & (jf_yes == 0), lambda i: rows[i]["p_jf"], 4),
}
res["ca_minh_hoa"] = {k: [{kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in rows[i].items()} for i in v] for k, v in cases.items()}
(OUT / "detector_vs_vqa.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
for k in ("ma_tran_nham_lan", "xep_hang", "jf_tru_detector_do_chinh_xac", "bang_cheo_dung_sai", "doi_quyet_dinh", "phan_tang_IoU_0.5", "phan_tang_IoU_0.25"):
    print(k, json.dumps(res[k], ensure_ascii=False, indent=1))
print({k: [(c["image_id"], c["fold"], round(c["p_jf"], 3), round(c["det_top"], 3), round(c["det_best_iou"], 2)) for c in v] for k, v in res["ca_minh_hoa"].items()})
