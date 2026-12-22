"""Report of the BTXRD cross-fitting test on fold 0 (15/12/2026).

    source v4_grounded_next/env.sh; $PY -m scripts.btcf_report

JFcf (TRAIN proposals of BTXRD out-of-fold) vs JF (BTXRD TRAIN proposals in-sample), same seed 42, fold 0.
JF seed 43 vs JF seed 42 is the seed-noise reference (only the training seed differs).
BTXRD is reported on the pooled test (centre 1 test + centres 2-3), as in the revised thesis, with the same functions
and paired bootstrap (scripts.pooled_btxrd_test.build_fold, scripts.compare_btxrd).
Writes runs/crossfit_yolo_joint_btcf/report_fold0.{json,md}.
"""
from __future__ import annotations

import json

from scripts import pooled_btxrd_test as PT
from vg.paths import RUNS

JF = "JF_v4cf_yolojoint_btxrd_r0.02"
CF = "JFcf_v4cf_yolojoint_btxrd_r0.02"
S43 = "JF_s43_v4cf_yolojoint_btxrd_r0.02"
OUTD = RUNS / "crossfit_yolo_joint_btcf"
LABEL = {JF: "JF (BTXRD train in-sample, seed 42)", CF: "JFcf (BTXRD train cross-fit, seed 42)", S43: "JF seed 43"}


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def ci(d):
    return f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}; {d['ci95'][1]:+.3f}]"


def main():
    center = PT.build_vqa()
    PT.build_fold("0", [CF, S43], center)
    d0 = PT.OUT / "fold_0"
    vqa = str(PT.OUT / "btxrd_vqa")
    for name, tag in ((CF, "JFcf_vs_JF"), (S43, "JFs43_vs_JF")):
        for role in ("test", "model_val"):
            out = d0 / f"compare_btxrd_{role}_{tag}.json"
            if not out.exists():
                PT.run("scripts.compare_btxrd", JF, name, "--role", role, "--fold", "0", "--dir", str(d0),
                       "--out", f"compare_btxrd_{role}_{tag}", "--btxrd-vqa", vqa)
    audit = PT.rj(OUTD / "r0.02/audit_fold0.json")
    fa = PT.rj(RUNS / "yolo_ablation/fold_0/compare_test_btcf.json")
    rep = {"audit": audit, "fracatlas_test": fa, "btxrd": {}}
    for role in ("test", "model_val"):
        rep["btxrd"][role] = {tag: PT.rj(d0 / f"compare_btxrd_{role}_{tag}.json") for tag in ("JFcf_vs_JF", "JFs43_vs_JF")}
    rep["btxrd_by_center"] = {n: PT.rj(d0 / f"{n}_btxrd_test.json")["metrics_by_center"] for n in (JF, CF, S43)}
    PT.wj(OUTD / "report_fold0.json", rep)

    L = ["# Thử cross-fitting BTXRD trên fold 0", ""]
    b, a = audit["btxrd"], audit["fracatlas"]
    L += ["## Proposal lúc huấn luyện (tỉ lệ ảnh có ít nhất một hộp)", "",
          "| Tập | Ảnh dương tính có hộp | Ảnh âm tính có hộp |", "|---|---:|---:|",
          f"| BTXRD train, in-sample (JF) | {b['train_insample']['box_rate_positive']:.3f} | {b['train_insample']['box_rate_negative']:.3f} |",
          f"| BTXRD train, cross-fit (JFcf) | {b['train_cf']['box_rate_positive']:.3f} | {b['train_cf']['box_rate_negative']:.3f} |",
          f"| BTXRD val (detector outer) | {b['val']['box_rate_positive']:.3f} | {b['val']['box_rate_negative']:.3f} |",
          f"| BTXRD test TT1 (detector outer) | {b['test']['box_rate_positive']:.3f} | {b['test']['box_rate_negative']:.3f} |",
          f"| FracAtlas train, cross-fit cũ (JF) | {a['train_cf_old']['box_rate_positive']:.3f} | {a['train_cf_old']['box_rate_negative']:.3f} |",
          f"| FracAtlas train, cross-fit mới (JFcf) | {a['train_cf_new']['box_rate_positive']:.3f} | {a['train_cf_new']['box_rate_negative']:.3f} |", ""]
    L += ["## FracAtlas test fold 0 (803 ảnh)", "", "| Mô hình | AUPRC | AUROC |", "|---|---:|---:|"]
    for n in (JF, CF, S43):
        m = fa["arms"][n]
        L.append(f"| {LABEL[n]} | {m['auprc']:.3f} | {m['auroc']:.3f} |")
    L += ["", "| Chênh so với JF | AUPRC [KTC 95%] | AUROC [KTC 95%] |", "|---|---:|---:|"]
    for n in (CF, S43):
        dd = fa["diff_vs_reference"][n]
        L.append(f"| {LABEL[n]} | {ci(dd['auprc'])} | {ci(dd['auroc'])} |")
    for role, title in (("test", "BTXRD test gộp (1.395 ảnh)"), ("model_val", "BTXRD val")):
        c = rep["btxrd"][role]
        L += ["", f"## {title}", "", "| Endpoint | Độ đo | JF | JFcf | JF seed 43 | JFcf − JF [KTC 95%] | seed 43 − JF [KTC 95%] |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for ep, ms in (("tumor", ("auroc", "auprc")), ("malignancy", ("auroc", "auprc")), ("diagnosis", ("accuracy", "balanced_accuracy"))):
            e1, e2 = c["JFcf_vs_JF"]["endpoints"][ep], c["JFs43_vs_JF"]["endpoints"][ep]
            for m in ms:
                L.append(f"| {ep} | {m} | {f3(e1['metrics'][JF][m])} | {f3(e1['metrics'][CF][m])} | {f3(e2['metrics'][S43][m])} | "
                         f"{ci(e1['diff_vs_reference'][CF][m])} | {ci(e2['diff_vs_reference'][S43][m])} |")
    L += ["", "## BTXRD test gộp theo trung tâm (AUROC có u / AUROC ác tính / độ chính xác chẩn đoán)", "",
          "| Mô hình | Trung tâm 1 | Trung tâm 2–3 |", "|---|---|---|"]
    for n in (JF, CF, S43):
        s = rep["btxrd_by_center"][n]
        cell = lambda x: f"{x['tumor']['auroc']:.3f} / {x['malignancy']['auroc']:.3f} / {x['diagnosis']['accuracy']:.3f}"
        L.append(f"| {LABEL[n]} | {cell(s['center1'])} | {cell(s['center23'])} |")
    (OUTD / "report_fold0.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
