"""Build web/ket_qua_data.js for the results page from the final manuscript tables and the demo benchmark.

    python3 -I v4_grounded_next/demo_jf/results/build_ket_qua.py

Every number on the page comes from a table of the IEEE Access manuscript (sources/manuscript.md, version of 08/12/2026)
or from demo_jf/benchmark.json; nothing is typed by hand. A missing row or column stops the build.
"""
import json
import re
from pathlib import Path

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
MS = ROOT / "output/ieee_access_jf_20261122/sources/manuscript.md"
DEMO = ROOT / "v4_grounded_next/demo_jf"
OUT = DEMO / "web/ket_qua_data.js"


def tables(text):
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^TABLE: (\w+) \| (.*?)( \| wide)?$", line)
        if m:
            cur = out[m.group(1)] = {"caption": m.group(2), "head": None, "rows": []}
            continue
        if cur is not None and line.startswith("|"):
            cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
            if cur["head"] is None:
                cur["head"] = cells
            else:
                cur["rows"].append(cells)
        elif cur is not None and cur["head"] is not None:
            cur = None
    return out


T = tables(MS.read_text(encoding="utf-8"))


def cell(tab, row, col):
    t = T[tab]
    ci = t["head"].index(col) if isinstance(col, str) else col
    hits = [r for r in t["rows"] if r[0] == row]
    assert len(hits) == 1, f"{tab}: row {row!r} not found once"
    return hits[0][ci]


def num(s, k=0):
    """k-th number in a cell; handles the Unicode minus and percentages (returned as given)."""
    vals = re.findall(r"[+\-−]?\d+(?:[.,]\d+)?", s.replace(",", ""))
    assert len(vals) > k, f"no number {k} in {s!r}"
    return float(vals[k].replace("−", "-"))


def ci(s):
    """'+0.051 [+0.010, +0.093]' -> [0.051, 0.010, 0.093]"""
    return [num(s, 0), num(s, 1), num(s, 2)]


D = {"source": "IEEE Access manuscript, version 08/12/2026 (output/ieee_access_jf_20261122/sources/manuscript.md)"}

# 1. Leakage audit
D["leak"] = {
    "acc": [
        {"label": "Pipeline cũ, có đầu vào lấy từ nhãn", "value": num(cell("leak", "Earlier pipeline with annotation-derived inputs", "Value"))},
        {"label": "Cùng mô hình, bỏ đầu vào lấy từ nhãn", "value": num(cell("leak", "Same model, annotation-derived inputs removed", "Value"))},
        {"label": "Huấn luyện lại, không có đầu vào lấy từ nhãn", "value": num(cell("leak", "Retrained without annotation-derived inputs", "Value"))},
    ],
    "pixel_free": [
        {"label": "Chỉ câu hỏi", "value": num(cell("leak", "Pixel-free: question only", "Value"), 1)},
        {"label": "Câu hỏi + hình học vùng chú thích", "value": num(cell("leak", "Pixel-free: question family + annotation geometry", "Value"), 1)},
    ],
    "v4_ap": [
        {"label": "V4, hộp do detector đề xuất", "value": num(cell("leak", "V4, detector proposals", "Value"))},
        {"label": "V4, hộp tổn thương chỉ trên ảnh gãy", "value": num(cell("leak", "V4, lesion boxes on fractured images only", "Value"))},
        {"label": "V4, hộp tổn thương chính xác nơi có đề xuất", "value": num(cell("leak", "V4, exact lesion boxes where proposals exist", "Value"))},
    ],
}

# 2. Detectors, fold 0
DET = [("Faster R-CNN, 2 epochs (V4)", "Faster R-CNN 2 epoch (V4)"), ("Faster R-CNN, 6 epochs", "Faster R-CNN 6 epoch"),
       ("YOLOv8s Y1, FracAtlas", "YOLOv8s Y1 (FracAtlas)"), ("YOLOv8s Y2, FracAtlas + BTXRD", "YOLOv8s Y2 (FracAtlas + BTXRD)")]
D["det"] = [{"label": vi, "ap50": num(cell("det0", en, "Box AP50")), "recall3": num(cell("det0", en, "Top-3 recall, IoU ≥ 0.5")),
             "image_ap": num(cell("det0", en, "Image AP")), "auroc": num(cell("det0", en, "Image AUROC"))} for en, vi in DET]

# 3. Detector x regime factorial, fold 0
REG = [("No retraining (swap)", "Không huấn luyện lại (thay detector)"), ("Retrained, in-sample", "Huấn luyện lại, in-sample"),
       ("Retrained, cross-fitted", "Huấn luyện lại, cross-fitted")]
D["factorial"] = {
    "series": [vi for _, vi in REG],
    "groups": [{"label": vi, "values": [num(cell("factorial", en, r)) for r, _ in REG]}
               for en, vi in [("Faster R-CNN", "Faster R-CNN"), ("YOLOv8 Y1", "YOLOv8 Y1"), ("YOLOv8 Y2 (joint)", "YOLOv8 Y2 (kết hợp)")]],
    "interaction_y2": ci(cell("factorial", "Interaction (eq:interaction), Y2", "Retrained, cross-fitted")),
    "swap_y2": ci(cell("factorial", "Y2 − Faster R-CNN", "No retraining (swap)")),
}

# 4. Five-fold ladder
ARMS = ["V4", "V4-XF", "Y-XF", "Y-XF-J", "JF"]
D["ladder"] = {
    "arms": ARMS,
    "folds": [{"label": f"Fold {k}", "values": [num(cell("folds", str(k), a)) for a in ARMS],
               "jf_v4": ci(cell("folds", str(k), "JF − V4"))} for k in range(5)],
    "mean": [num(cell("folds", "Mean", a)) for a in ARMS],
    "mean_nohw": [num(cell("folds", "Mean, hardware removed", a)) for a in ARMS],
    "mean_auroc": [num(cell("folds", "Mean AUROC", a)) for a in ARMS],
    "mean_jf_v4": num(cell("folds", "Mean", "JF − V4")),
    "mean_jf_yxfj": num(cell("folds", "Mean", "JF − Y-XF-J")),
}

# 5. Same-image comparison
SOTA = [("BiomedCLIP + logistic regression", "BiomedCLIP + hồi quy logistic"), ("MobileNetV3-Large", "MobileNetV3-Large"),
        ("Base (no region prompt)", "Base (không gợi ý vùng)"), ("FAVP-style visual prompt", "Kiểu FAVP (gợi ý thị giác)"),
        ("LaPA-style latent prompt", "Kiểu LaPA (gợi ý ẩn)"), ("Lens-style training view", "Kiểu Lens (góc nhìn huấn luyện)"),
        ("V4", "V4"), ("JF (final)", "JF (hệ thống cuối)")]
D["sota"] = [{"label": vi, "ap": num(cell("sota", en, "Pooled AP")), "auroc": num(cell("sota", en, "AUROC")),
              "sens": num(cell("sota", en, "Sens.")), "spec": num(cell("sota", en, "Spec.")),
              "diff": None if en == "JF (final)" else ci(cell("sota", en, "JF − method, pooled AP")), "jf": en == "JF (final)"} for en, vi in SOTA]

# 6. JF against its own detector
ARCH = [("YOLO-only", "Chỉ điểm YOLO"), ("Base", "Base (ảnh + câu hỏi)"), ("Statistics only", "Chỉ thống kê detector"),
        ("Base + presence", "Base + có/không có hộp"), ("Base + count", "Base + số hộp"), ("Base + score", "Base + điểm cao nhất"),
        ("Base + statistics", "Base + 4 thống kê detector"), ("JF", "JF (gợi ý vùng đầy đủ)")]
D["arch"] = [{"label": vi, "auprc": num(cell("arch", en, "AUPRC")),
              "diff": None if en == "JF" else ci(cell("arch", en, "JF − model [95% CI]")), "jf": en == "JF"} for en, vi in ARCH]
D["nobox_sens"] = [{"label": "Base", "value": num(cell("arch", "Base", "Sens., no box"))},
                   {"label": "JF", "value": num(cell("arch", "JF", "Sens., no box"))}]

# 7. External
EXT = [("JF (final)", "JF (hệ thống cuối)"), ("V4 (Faster R-CNN regions)", "V4 (vùng Faster R-CNN)"), ("Base (no regions)", "Base (không vùng)"),
       ("Base + detector statistics (post hoc)", "Base + thống kê detector"), ("YOLO-only (fracture-class score)", "Chỉ điểm YOLO lớp gãy")]
D["external"] = {
    "rows": [{"label": vi, "auroc": num(cell("external", en, "AUROC")), "jf": en == "JF (final)"} for en, vi in EXT],
    "detector": cell("external", "Detector, own threshold: box precision / recall / image hit rate", "Sens. / spec. at 0.5"),
    "trust": cell("external", "Confidence layer: coverage / accuracy answered / NPV of \"no\"", "Sens. / spec. at 0.5"),
    "jf_sens_spec": cell("external", "JF (final)", "Sens. / spec. at 0.5"),
    "internal_auroc": num(cell("sota", "JF (final)", "AUROC")),
    "mura_spec": cell("mura", "Specificity (FracAtlas)", "JF"),
}

# 8. Bone tumours
D["btxrd"] = {
    "metrics": ["AUROC có u", "AUROC lành/ác", "Độ chính xác chẩn đoán (9 loại)"],
    "internal": [num(cell("btxrd", "JF (final)", c), 0) for c in ("Tumor AUROC", "Malignancy AUROC", "Diagnosis accuracy")],
    "external": [num(cell("btxrd", "JF (final)", c), 1) for c in ("Tumor AUROC", "Malignancy AUROC", "Diagnosis accuracy")],
    "majority": [num(cell("btxrd", "Majority class", "Diagnosis accuracy"), k) for k in (0, 1)],
    "balanced": [num(cell("btxrd", "JF (final)", "Balanced accuracy"), k) for k in (0, 1)],
    "no_qa_tumor": [num(cell("btxrd", "Y-XF (no BTXRD QA)", "Tumor AUROC"), k) for k in (0, 1)],
}

# 9. Reliability
R = lambda m: cell("reliab", m, "Value")
D["reliab"] = {
    "answered": R("Answered at the 80% point; accuracy answered"),
    "npv": R("NPV of released \"no\"; fractures released as \"no\""),
    "ece": [R("ECE (15 bins) / Brier, raw"), R("ECE / Brier, Platt-scaled on calibration")],
    "aurc": R("AURC: output margin / trust / trust with detector score"),
    "fallback": R("JF with Base fallback: sensitivity, specificity"),
}

# 10. Question families
FAM = [("Fracture presence (canonical)", "Có gãy xương (câu chuẩn)"), ("Fracture count (open)", "Số ổ gãy (mở)"),
       ("Abnormality (open)", "Bất thường (mở)"), ("Description (open)", "Mô tả (mở)"), ("Body region (yes/no)", "Vùng cơ thể (có/không)"),
       ("Fracture location (open)", "Vị trí gãy (mở)"), ("View (yes/no)", "Tư thế chụp (có/không)"), ("Region fractured (yes/no)", "Vùng có gãy (có/không)"),
       ("Body region (open)", "Vùng cơ thể (mở)"), ("Multiple scans (yes/no)", "Nhiều phim (có/không)"), ("All questions", "Tất cả câu hỏi")]
D["families"] = [{"label": vi, "n": int(num(cell("families", en, "Pairs"))), "v4": num(cell("families", en, "V4")), "jf": num(cell("families", en, "JF")),
                  "diff": ci(cell("families", en, "JF − V4 [95% CI]"))} for en, vi in FAM]

# 11. Demo latency
B = json.loads((DEMO / "benchmark.json").read_text())
LAT = [("detect", "Chỉ phát hiện vùng"), ("open", "Câu hỏi mở"), ("fracture", "Câu hỏi gãy xương"), ("tumor", "Câu hỏi u xương"), ("diagnosis", "Chẩn đoán (9 loại)")]
D["latency"] = {"machine": B["machine"], "time": B["time"], "device": B["health"]["device"], "repeats": B["repeats"], "images": B["images"],
                "rows": [{"label": vi, "p50": B["latency_ms"][k]["p50"] / 1000, "p95": B["latency_ms"][k]["p95"] / 1000} for k, vi in LAT]}

OUT.write_text("// Sinh tự động bởi results/build_ket_qua.py — không sửa tay.\nwindow.KQ = " + json.dumps(D, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
print("wrote", OUT, len(OUT.read_text()), "bytes")
