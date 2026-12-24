"""External evaluation, step 3: metrics on GRAZPEDWRI-DX as locked in v4_grounded_next/runs/external_grazped/PROTOCOL.md.

Run: yolo_pilot/venv/bin/python -I ext_analyze.py
"""
import csv
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
EXT = ROOT / "v4_grounded_next/runs/external_grazped"
V4E = ROOT / "refactor_v2/reports/access_v1/external"
GZ = ROOT / ".evaluation_runtime/data/external_grazpedwri"
OUT = Path(__file__).resolve().parents[1] / "results/external_jf.json"
SUM = json.load(open(ROOT / "yolo_pilot/runs/summary_final/summary.json"))
FROZEN = json.load(open(EXT / "frozen_artifacts.json"))
YA = ROOT / "v4_grounded_next/runs/yolo_ablation"


def ap(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y); last = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def auroc(y, p):
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = np.cumsum(np.r_[0, cnt[:-1]])[inv] + (cnt[inv] - 1) / 2.0
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def ece(y, p, bins=15):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if s.any():
            e += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(e)


def youden(y, p):
    best, t_best = -1, 0.5
    for t in np.unique(p):
        z = p >= t; j = z[y == 1].mean() + (~z[y == 0]).mean() - 1
        if j > best:
            best, t_best = j, float(t)
    return t_best


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_boxes(ids):
    z = zipfile.ZipFile(GZ / "raw/folder_structure.zip"); out = {}
    for i in ids:
        root = ET.fromstring(z.read(f"pascalvoc/{i}.xml")); out[i] = []
        for o in root.iter("object"):
            if (o.findtext("name") or "").strip() == "fracture":
                bb = o.find("bndbox"); out[i].append([float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
    return out


def trust_conf(f, p, s):
    T = json.load(open(ROOT / FROZEN[str(f)]["trust_file"]))["endpoints"]["fracture"]["head_detector"]
    pc = np.clip(p, 1e-6, 1 - 1e-6); margin = np.abs(np.log(pc / (1 - pc))); yes = (p >= 0.5).astype(float)
    X = np.c_[margin, yes, s, yes * s]
    return 1 / (1 + np.exp(-(X @ np.array(T["coef"]) + T["intercept"]))), T["threshold"]["0.80"]


ids = json.load(open(V4E / "sample.json"))["ids"]
meta = {r["filestem"]: r for r in csv.DictReader(open(GZ / "raw/dataset.csv", encoding="utf-8-sig"))}
flag = lambda i, k: meta[i][k].strip() in ("1", "1.0")
y = np.array([flag(i, "fracture_visible") for i in ids]).astype(int)
groups = {"metal": np.array([flag(i, "metal") for i in ids]), "cast": np.array([flag(i, "cast") for i in ids]),
          "projection_1": np.array([meta[i]["projection"].strip() == "1" for i in ids])}
F = range(5)
J = [json.load(open(EXT / f"jf_fold{f}.json"))["rows"] for f in F]
P = {"JF": np.array([[J[f][i]["p"] for i in ids] for f in F]),
     "V4": np.array([[json.load(open(V4E / f"fold_{f}_V4.json"))["p_yes"][i] for i in ids] for f in F]),
     "Base": np.array([[json.load(open(V4E / f"fold_{f}_B.json"))["p_yes"][i] for i in ids] for f in F]),
     "YOLO-only": np.array([[J[f][i]["s_max_raw"] for i in ids] for f in F])}
M = np.array([[J[f][i]["m"] for i in ids] for f in F]); S = np.array([[J[f][i]["s_trust"] for i in ids] for f in F])
rng = np.random.default_rng(20261203); boots = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
res = {"n": len(ids), "prevalence": float(y.mean()), "arms": {}, "JF_minus": {}}
for a, pp in P.items():
    r = {"AUROC": float(np.mean([auroc(y, q) for q in pp])), "AUPRC": float(np.mean([ap(y, q) for q in pp])),
         "per_fold_AUROC": [auroc(y, q) for q in pp], "ensemble_AUROC": auroc(y, pp.mean(0)), "ensemble_AUPRC": ap(y, pp.mean(0))}
    if a != "YOLO-only":
        z = pp >= 0.5
        r.update(sens=float(z[:, y == 1].mean()), spec=float((~z[:, y == 0]).mean()),
                 brier=float(((pp - y) ** 2).mean()), ece=float(np.mean([ece(y, q) for q in pp])))
    res["arms"][a] = r
for a in ("V4", "Base", "YOLO-only"):
    dA = [np.mean([auroc(y[ix], P["JF"][f, ix]) - auroc(y[ix], P[a][f, ix]) for f in F]) for ix in boots]
    dP = [np.mean([ap(y[ix], P["JF"][f, ix]) - ap(y[ix], P[a][f, ix]) for f in F]) for ix in boots]
    res["JF_minus"][a] = {"AUROC": res["arms"]["JF"]["AUROC"] - res["arms"][a]["AUROC"], "AUROC_ci95": [float(x) for x in np.percentile(dA, [2.5, 97.5])],
                          "AUPRC": res["arms"]["JF"]["AUPRC"] - res["arms"][a]["AUPRC"], "AUPRC_ci95": [float(x) for x in np.percentile(dP, [2.5, 97.5])]}
# Youden threshold transferred from FracAtlas calibration of each fold
yt = []
for f in F:
    rows = json.load(open(YA / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_calibration.json"))["rows"]
    t = youden(np.array([r["y"] for r in rows]), np.array([r["p_final"] for r in rows])); z = P["JF"][f] >= t
    yt.append((t, z[y == 1].mean(), (~z[y == 0]).mean()))
res["JF_youden"] = {"thresholds": [t for t, _, _ in yt], "sens": float(np.mean([s for _, s, _ in yt])), "spec": float(np.mean([s for _, _, s in yt]))}
# proposals and misses
z = P["JF"] >= 0.5
res["proposals"] = {"fx_with_box": float(M[:, y == 1].mean()), "normal_with_box": float(M[:, y == 0].mean()),
                    "sens_with_box": float(z[:, y == 1][M[:, y == 1]].mean()), "sens_without_box": float(z[:, y == 1][~M[:, y == 1]].mean())}
# trust layer on the external cohort, parameters unchanged
cov, acc, npv, miss = [], [], [], []
for f in F:
    c, t = trust_conf(f, P["JF"][f], S[f]); a = c >= t; p = P["JF"][f]; ok = ((p >= 0.5) == (y == 1))
    neg = a & (p < 0.5)
    cov.append(a.mean()); acc.append(ok[a].mean()); npv.append((y[neg] == 0).mean() if neg.any() else np.nan); miss.append((neg & (y == 1)).sum() / (y == 1).sum())
res["trust"] = {"coverage": float(np.mean(cov)), "acc_all": float(np.mean([((P['JF'][f] >= .5) == (y == 1)).mean() for f in F])),
                "acc_answered": float(np.mean(acc)), "npv_released_no": float(np.nanmean(npv)), "fx_released_as_no": float(np.mean(miss))}
# detector boxes at the detector's own display threshold vs GRAZPEDWRI-DX fracture boxes
HAVE_XML = (GZ / "raw/folder_structure.zip").exists()  # box annotations of the dataset, not included in the repository
G = gt_boxes(ids) if HAVE_XML else {}; det = []
for f in F if HAVE_XML else ():
    thr = SUM["detector"][str(f)]["fracatlas"]["own_best_threshold"]
    Y = json.load(open(EXT / f"yolo_fold{f}.json"))["boxes"]; tp = fp = fn = 0; hit = []
    for i in ids:
        pb = [b for b in Y[i]["0"] if b[4] >= thr]; g = G[i]; used = set()
        for b in pb:
            k = max(range(len(g)), key=lambda j: iou(b, g[j]), default=None)
            if k is not None and k not in used and iou(b, g[k]) >= 0.5:
                tp += 1; used.add(k)
            else:
                fp += 1
        fn += len(g) - len(used)
        if g:
            hit.append(any(iou(b, x) >= 0.3 for b in pb for x in g))
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    det.append((pr, rc, 2 * pr * rc / max(pr + rc, 1e-9), float(np.mean(hit))))
if not HAVE_XML: print("folder_structure.zip not found: the stored box metrics are kept, everything else is recomputed")
res["detector_boxes"] = json.load(open(OUT))["detector_boxes"] if not HAVE_XML else {"precision": float(np.mean([d[0] for d in det])), "recall": float(np.mean([d[1] for d in det])),
                         "f1": float(np.mean([d[2] for d in det])), "image_hit_rate": float(np.mean([d[3] for d in det])),
                         "images_with_gt_boxes": int(sum(bool(G[i]) for i in ids))}
# subgroups
res["subgroups"] = {}
for g, sel in list(groups.items()) + [("no_metal", ~groups["metal"])]:
    if sel.sum() > 20 and 0 < y[sel].sum() < sel.sum():
        res["subgroups"][g] = {"n": int(sel.sum()), **{a: float(np.mean([auroc(y[sel], q[sel]) for q in P[a]])) for a in P}}
# post hoc, not in the locked protocol: top score of each detector class per image (0 if no box)
pc = {k: [] for k in ("fx", "les", "max", "les_above", "les_fx")}
for f in F:
    Y = json.load(open(EXT / f"yolo_fold{f}.json"))["boxes"]
    t0 = np.array([max([b[4] for b in Y[i]["0"]], default=0.0) for i in ids]); t1 = np.array([max([b[4] for b in Y[i]["1"]], default=0.0) for i in ids])
    pc["fx"].append(auroc(y, t0)); pc["les"].append(auroc(y, t1)); pc["max"].append(auroc(y, np.maximum(t0, t1)))
    pc["les_above"].append(float((t1 > t0).mean())); pc["les_fx"].append(float((t1[y == 1] >= 0.1).mean()))
res["post_hoc_class_scores"] = {"note": "post hoc, not in the locked protocol", "auroc_fracture_class": float(np.mean(pc["fx"])),
                                "auroc_lesion_class": float(np.mean(pc["les"])), "auroc_max_of_both": float(np.mean(pc["max"])),
                                "lesion_top_above_fracture_top_by_fold": pc["les_above"], "lesion_ge_0.1_on_fractured_by_fold": pc["les_fx"]}
OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items()}, indent=1)[:4000])
