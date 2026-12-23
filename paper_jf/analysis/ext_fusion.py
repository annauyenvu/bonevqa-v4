"""External cohort, post hoc (added 07/12/2026, not in the locked protocol): the detector-statistics baseline
(Base+statistics of pack1.py / seeds.py, fitted per fold on FracAtlas calibration + model-val, Base seed 42) applied
unchanged to the 2,000 GRAZPEDWRI-DX images, with the frozen detector boxes of external_grazped/yolo_fold<f>.json and
the stored Base predictions of the earlier V4 study. Paired bootstrap over images (2,000 resamples, seed 20261203)
as in ext_analyze.py.

Run: yolo_pilot/venv/bin/python -I ext_fusion.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
CAN = "Is there a fracture in this X-ray?"
PRED = ROOT / "yolo_pilot/runs/pred"
BASE = {42: lambda f: ROOT / f"refactor_v2/reports/local_noaux_refinement_v1/fold_{f}/B"}


def ap(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y); last = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fit_lr(X, y, C=1e4, iters=200):  # as in pack1.py
    X1 = np.c_[np.ones(len(X)), X]; w = np.zeros(X1.shape[1]); lam = np.r_[0.0, np.full(X.shape[1], 1.0 / C)]
    for _ in range(iters):
        z = X1 @ w; p = 1 / (1 + np.exp(-z)); g = X1.T @ (p - y) + lam * w
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(lam) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def apply_lr(w, X):
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), X] @ w)))


def detector_feats(f, ids):  # internal FracAtlas boxes of the fold's main detector, as in pack1.py
    pre = "" if f == 0 else f"f{f}_"
    B = json.load(open(PRED / f"{pre}fa_btxrd_cls0.json"))["boxes"]
    tau = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]
    F = []
    for i in ids:
        s = sorted((b[4] for b in B.get(i, [])), reverse=True); top3 = [x for x in s if x >= tau][:3]
        F.append([float(bool(top3)), len(top3), s[0] if s else 0.0, sum(s[:3])])
    return np.array(F)


EXT = ROOT / "v4_grounded_next/runs/external_grazped"
V4E = ROOT / "refactor_v2/reports/access_v1/external"
GZ = ROOT / ".evaluation_runtime/data/external_grazpedwri"
SW = ROOT / "v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02"
OUT = Path(__file__).resolve().parents[1] / "results/external_fusion.json"


def auroc(y, p):
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = np.cumsum(np.r_[0, cnt[:-1]])[inv] + (cnt[inv] - 1) / 2.0
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def ext_feats(f, ids):
    Y = json.load(open(EXT / f"yolo_fold{f}.json"))["boxes"]
    tau = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]
    F = []
    for i in ids:
        s = sorted((b[4] for b in Y[i]["0"]), reverse=True); top3 = [x for x in s if x >= tau][:3]
        F.append([float(bool(top3)), len(top3), s[0] if s else 0.0, sum(s[:3])])
    return np.array(F)


ids = json.load(open(V4E / "sample.json"))["ids"]
meta = {r["filestem"]: r for r in csv.DictReader(open(GZ / "raw/dataset.csv", encoding="utf-8-sig"))}
y = np.array([meta[i]["fracture_visible"].strip() in ("1", "1.0") for i in ids]).astype(int)
P = {"JF": [], "Base": [], "Base+statistics": []}; W = []
for f in range(5):
    bfit = {r["image_id"]: r for role in ("calibration", "model_val")
            for r in json.load(open(BASE[42](f) / f"{role}_predictions.json"))["records"] if r["question"] == CAN}
    idf = sorted(bfit); yf = np.array([int(bfit[i]["gt"] == "yes") for i in idf])
    w = fit_lr(np.c_[logit(np.array([bfit[i]["p_yes"] for i in idf])), detector_feats(f, idf)], yf); W.append(w.tolist())
    pb = np.array([json.load(open(V4E / f"fold_{f}_B.json"))["p_yes"][i] for i in ids])
    jf = json.load(open(EXT / f"jf_fold{f}.json"))["rows"]
    P["Base"].append(pb); P["JF"].append(np.array([jf[i]["p"] for i in ids]))
    P["Base+statistics"].append(apply_lr(w, np.c_[logit(pb), ext_feats(f, ids)]))
P = {a: np.array(v) for a, v in P.items()}
rng = np.random.default_rng(20261203); boots = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
res = {"note": "post hoc, not in the locked protocol", "n": len(ids), "fusion_weights_by_fold": W, "arms": {}, "contrasts": {}}
for a, pp in P.items():
    z = pp >= 0.5
    res["arms"][a] = {"AUROC": float(np.mean([auroc(y, q) for q in pp])), "AUPRC": float(np.mean([ap(y, q) for q in pp])),
                      "sens": float(z[:, y == 1].mean()), "spec": float((~z[:, y == 0]).mean())}
for a, b in (("JF", "Base+statistics"), ("Base+statistics", "Base")):
    dA = [np.mean([auroc(y[ix], P[a][f, ix]) - auroc(y[ix], P[b][f, ix]) for f in range(5)]) for ix in boots]
    res["contrasts"][f"{a} - {b}"] = {"AUROC": res["arms"][a]["AUROC"] - res["arms"][b]["AUROC"],
                                      "AUROC_ci95": [float(x) for x in np.percentile(dA, [2.5, 97.5])]}
OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("arms", "contrasts")}, indent=1))
