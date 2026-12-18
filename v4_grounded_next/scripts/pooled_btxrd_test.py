"""BTXRD đánh giá trên MỘT tập test gộp: test trung tâm 1 + toàn bộ ảnh trung tâm 2 và 3 (trước đây gọi là "external").

    source v4_grounded_next/env.sh
    $PY -m scripts.pooled_btxrd_test            # -> runs/joint_pooled/{btxrd_vqa, fold_<f>/..., pooled_summary.json}

Lý do (góp ý của Hội đồng, 12/2026): trung tâm 2 và 3 thuộc cùng bộ BTXRD, cùng quy trình thu thập và gán nhãn, nên không
gọi là kiểm định ngoài được.  Ở đây ảnh của chúng được gộp vào tập test của trung tâm 1.  Không có mô hình nào được huấn
luyện lại hay suy luận lại: các dự đoán theo từng ảnh đã lưu (eval_joint, reference_score) được nối lại, và các chỉ số
được tính lại bằng đúng các hàm và script cũ:
  * chỉ số theo endpoint  - cùng công thức với vg.joint.evaluate_btxrd;
  * so sánh ghép cặp      - scripts.compare_btxrd (bootstrap theo nhóm bệnh nhân giả định, 2.000 lần, seed 20261114);
  * thông tin tham chiếu  - scripts.reference_analyze (lambda vẫn chọn trên BTXRD val);
  * lớp tin cậy           - lớp đã khớp trên val (trust_<name>.json), chỉ đọc lại trên test gộp;
  * detector              - sweep_analysis.box_stats / eval_detectors.box_ap trên ảnh test gộp.
Phân tầng theo trung tâm (1; 2 và 3) được giữ như phân tích nhóm con, không gọi là external.
Ngưỡng, lambda, nhiệt độ và tham số của lớp tin cậy vẫn chọn trên BTXRD val (chỉ trung tâm 1), như trước.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from vg.paths import ROOT, RUNS

VG = ROOT / "v4_grounded_next"
PILOT = ROOT / "yolo_pilot"
SRC_VQA = PILOT / "datasets/btxrd_vqa"
OUT = RUNS / "joint_pooled"
FOLDS = ["0", "1", "2", "3", "4"]
ARMS = {"D2": "D2_v4cf_yolojoint", "J": "J_v4cf_yolojoint_btxrd", "JF": "JF_v4cf_yolojoint_btxrd_r0.02"}
FOLD0_EXTRA = {"J_s43": "J_s43_v4cf_yolojoint_btxrd", "J_s44": "J_s44_v4cf_yolojoint_btxrd",
               "K": "K_v4cf_kg", "K0": "K0_v4cf_kgempty"}
EPS = ("tumor", "malignancy", "diagnosis")


def rj(p):
    return json.loads(Path(p).read_text())


def wj(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------- metrics (as evaluate_btxrd)
def binary_metrics(rows):
    from vg.joint import _binary_metrics
    return _binary_metrics([x["y"] for x in rows], [x["p_yes"] for x in rows], [x["m"] for x in rows])


def diagnosis_metrics(rows):
    from src.utils import normalize_answer
    classes = sorted({x["gt"] for x in rows})
    recall = {c: float(np.mean([x["correct"] for x in rows if x["gt"] == c])) for c in classes}
    f1 = []
    for c in classes:
        tp = sum(x["correct"] for x in rows if x["gt"] == c)
        pred_c = sum(normalize_answer(x["pred"]) == normalize_answer(c) for x in rows)
        gt_c = sum(x["gt"] == c for x in rows)
        f1.append(2 * tp / (pred_c + gt_c) if pred_c + gt_c else 0.0)
    return {"n": len(rows), "accuracy": float(np.mean([x["correct"] for x in rows])),
            "balanced_accuracy": float(np.mean(list(recall.values()))), "macro_f1": float(np.mean(f1)),
            "recall_by_class": recall, "n_by_class": {c: sum(x["gt"] == c for x in rows) for c in classes}}


def metrics(rows_by_ep):
    return {ep: (diagnosis_metrics(r) if ep == "diagnosis" else binary_metrics(r)) for ep, r in rows_by_ep.items()}


# ---------------------------------------------------------------------------------------------- 1. pooled files
def build_vqa():
    d = OUT / "btxrd_vqa"
    for role in ("train", "val"):
        wj(d / f"vqa_{role}.json", rj(SRC_VQA / f"vqa_{role}.json"))
    test, ext = rj(SRC_VQA / "vqa_test.json"), rj(SRC_VQA / "vqa_external.json")
    wj(d / "vqa_test.json", test + ext)                    # tập test gộp
    wj(d / "vqa_external.json", ext)                       # chỉ để phân tầng theo trung tâm
    center = {r["image_id"]: r["center"] for r in test + ext}
    return center


def build_fold(f, names, center):
    src, dst = RUNS / "joint" / f"fold_{f}", OUT / f"fold_{f}"
    for name in names:
        t, e = rj(src / f"{name}_btxrd_test.json"), rj(src / f"{name}_btxrd_external.json")
        rows = {ep: t["rows"][ep] + e["rows"][ep] for ep in EPS}
        for ep in EPS:
            ids = [x["image_id"] for x in rows[ep]]
            assert len(set(ids)) == len(ids), (f, name, ep)
        strata = {}
        for lab, keep in (("center1", {1}), ("center23", {2, 3})):
            strata[lab] = metrics({ep: [x for x in rows[ep] if center[x["image_id"]] in keep] for ep in EPS})
        pooled = {k: v for k, v in t.items() if k not in ("rows", "metrics", "role")}
        pooled.update(role="test", pooled_from=["test", "external"], metrics=metrics(rows), metrics_by_center=strata, rows=rows)
        wj(dst / f"{name}_btxrd_test.json", pooled)
        wj(dst / f"{name}_btxrd_external.json", e)
        wj(dst / f"{name}_btxrd_model_val.json", rj(src / f"{name}_btxrd_model_val.json"))
        rt, re_ = src / f"ref_{name}_test.json", src / f"ref_{name}_external.json"
        if rt.exists():
            a, b = rj(rt), rj(re_)
            ref = {k: v for k, v in a.items() if k not in ("endpoints", "role")}
            ref.update(role="test", pooled_from=["test", "external"], endpoints={ep: a["endpoints"][ep] + b["endpoints"][ep] for ep in EPS})
            wj(dst / f"ref_{name}_test.json", ref)
            wj(dst / f"ref_{name}_external.json", b)
            wj(dst / f"ref_{name}_model_val.json", rj(src / f"ref_{name}_model_val.json"))


def run(mod, *args):
    cmd = [sys.executable, "-m", mod, *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


# ---------------------------------------------------------------------------------------------- 4. trust on pooled test
def trust_pooled(name, fold):
    from scripts import trust_fit as TF
    from vg import trust as T
    from sklearn.metrics import roc_auc_score
    scores, dx, cands, _, _, _ = TF.load_scores(name, fold)
    layer = T.TrustLayer.load(RUNS / "joint" / f"fold_{fold}" / f"trust_{name}.json")
    rng = np.random.default_rng(TF.SEED)
    res = {}
    for ep in ("tumor", "malignancy"):
        a, b = scores[ep]["test"], scores[ep]["external"]
        v = {k: (np.concatenate([a[k], b[k]]) if isinstance(a[k], np.ndarray) else a[k] + b[k]) for k in a}
        pred = (v["p"] >= 0.5).astype(int)
        ok = pred == v["y"]
        block = {"n": int(len(ok)), "positives": int(v["y"].sum()), "accuracy": float(ok.mean()), "signals": {}}
        for sig in T.SIGNALS:
            conf = layer.confidence(ep, v["p"], v["s"], sig)
            block["signals"][sig] = {"auroc_correct": float(roc_auc_score(ok, conf)), **{
                T._coverage_key(c): TF.selective(conf, layer.threshold(ep, c, sig), ok, v["groups"], rng, v["y"] == 1, pred == 0)
                for c in T.COVERAGES}}
        res[ep] = block
    z = np.concatenate([dx["test"]["z"], dx["external"]["z"]])
    y = np.concatenate([dx["test"]["y"], dx["external"]["y"]])
    groups = dx["test"]["groups"] + dx["external"]["groups"]
    p = T.softmax_t(z, layer.dx["temperature"])
    ok = p.argmax(1) == y
    top3 = np.array([y[i] in np.argsort(-p[i])[:3] for i in range(len(y))])
    res["diagnosis"] = {"n": int(len(y)), "accuracy": float(ok.mean()), "top3_contains_truth": float(top3.mean()),
                        **{T._coverage_key(c): TF.selective(p.max(1), layer.dx["threshold"][T._coverage_key(c)], ok, groups, rng)
                           for c in T.COVERAGES}}
    return res


# ---------------------------------------------------------------------------------------------- 5. detector on pooled test
def detector_pooled():
    sys.path.insert(0, str(PILOT / "code"))
    from sweep_analysis import box_stats
    from eval_detectors import box_ap
    raw = rj(PILOT / "datasets/btxrd_pilot/gt.json")
    gbt = {i: {"fractured": bool(g["tumor"]), "boxes": [b[:4] for b in g["boxes"]], "role": g["role"]} for i, g in raw.items()}
    ids = {r: sorted(i for i, g in gbt.items() if g["role"] == r) for r in ("val", "test", "external")}
    pooled = sorted(ids["test"] + ids["external"])
    summ = rj(PILOT / "runs/summary_final/summary.json")["detector"]
    keys = ("box_precision@0.5", "box_recall@0.5", "f1@0.5", "image_hit_rate@0.3", "m_rate_fractured", "m_rate_nonfractured")
    out = {"n_images": len(pooled), "n_tumor": sum(gbt[i]["fractured"] for i in pooled)}
    for f in FOLDS:
        pre = "" if f == "0" else f"f{f}_"
        pred = rj(PILOT / f"runs/pred/{pre}fa_btxrd_cls1.json")["boxes"]
        e = summ[f]["btxrd"]
        o = {"own_threshold": e["own_best_threshold"], "v4_threshold": e["v4_threshold"]}
        for kind, thr in (("own", e["own_best_threshold"]), ("v4", e["v4_threshold"])):
            st = box_stats(pred, gbt, pooled, thr)
            o[kind] = {k: st[k] for k in keys}
        # sanity: the stored test numbers are reproduced
        chk = box_stats(pred, gbt, ids["test"], e["own_best_threshold"])
        assert abs(chk["f1@0.5"] - e["own_best_test"]["f1@0.5"]) < 1e-9, f
        o["box_AP50"] = {"test_center1": box_ap(pred, gbt, ids["test"], 0.5), "centers23": box_ap(pred, gbt, ids["external"], 0.5),
                         "pooled": box_ap(pred, gbt, pooled, 0.5)}
        out[f] = o
    return out


def main():
    center = build_vqa()
    for f in FOLDS:
        build_fold(f, list(ARMS.values()) + (list(FOLD0_EXTRA.values()) if f == "0" else []), center)
    vqa = str(OUT / "btxrd_vqa")
    for f in FOLDS:
        d = str(OUT / f"fold_{f}")
        for ref, new, tag in ((ARMS["J"], ARMS["JF"], "JF_vs_J"), (ARMS["D2"], ARMS["J"], "J_vs_D2")):
            if not (OUT / f"fold_{f}" / f"compare_btxrd_test_{tag}.json").exists():
                run("scripts.compare_btxrd", ref, new, "--role", "test", "--fold", f, "--dir", d,
                    "--out", f"compare_btxrd_test_{tag}", "--btxrd-vqa", vqa)
    d0 = str(OUT / "fold_0")
    if not (OUT / "fold_0/compare_btxrd_test_kg.json").exists():
        run("scripts.compare_btxrd", ARMS["J"], FOLD0_EXTRA["K"], FOLD0_EXTRA["K0"], "--role", "test", "--dir", d0,
            "--out", "compare_btxrd_test_kg", "--btxrd-vqa", vqa)
    if not (OUT / "fold_0/reference_pooled.json").exists():
        run("scripts.reference_analyze", ARMS["J"], "--out", "reference_pooled", "--dir", d0, "--btxrd-vqa", vqa, "--print-chars", "0")
    trust = {f: {k: trust_pooled(ARMS[k], f) for k in ("J", "JF")} for f in FOLDS}
    det = detector_pooled()
    # majority class (TRAIN) on the pooled diagnosis rows
    train = rj(SRC_VQA / "vqa_train.json")
    from collections import Counter
    maj = Counter(r["answer"] for r in train if r.get("canonical") == "diagnosis").most_common(1)[0][0]
    pooled_dx = [r for r in rj(OUT / "btxrd_vqa/vqa_test.json") if r.get("canonical") == "diagnosis"]
    c1 = [r for r in pooled_dx if r["center"] == 1]
    c23 = [r for r in pooled_dx if r["center"] != 1]
    acc = lambda rows: sum(r["answer"] == maj for r in rows) / len(rows)
    summary = {"majority_class": maj, "majority_accuracy": {"pooled": acc(pooled_dx), "center1": acc(c1), "center23": acc(c23)},
               "trust": trust, "detector": det}
    wj(OUT / "pooled_summary.json", summary)
    print(json.dumps({"majority": summary["majority_accuracy"], "written": str(OUT)}, indent=1))


if __name__ == "__main__":
    main()
