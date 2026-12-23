"""Shared loaders and statistics for the stored-prediction analyses (functions of ieee_access_jf_20261122/analysis/pack1.py)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
YA = ROOT / "v4_grounded_next/runs/yolo_ablation"
BDIR = ROOT / "refactor_v2/reports/local_noaux_refinement_v1"
PRED = ROOT / "yolo_pilot/runs/pred"
SW = ROOT / "v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02"
CF284 = ROOT / "v4_grounded_next/runs/crossfit_yolo_joint"
CAN = "Is there a fracture in this X-ray?"
comp = {im: k for k, c in enumerate(json.load(open(ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json"))["components"]) for im in c}


def ap(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y); last = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fit_lr(X, y, C=1e4, iters=200):
    """L2-penalised logistic regression by Newton steps (intercept unpenalised)."""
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


def ece(y, p, bins=15):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if s.any():
            e += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(e)


def rel_bins(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if s.any():
            out.append([float((a + b) / 2), float(p[s].mean()), float(y[s].mean()), int(s.sum())])
    return out


def risk_coverage(conf, correct):
    o = np.argsort(-conf, kind="mergesort"); c = correct[o]
    risk = np.cumsum(1 - c) / np.arange(1, len(c) + 1); cov = np.arange(1, len(c) + 1) / len(c)
    return cov, risk, float(risk.mean())


def detector_feats(f, ids):
    pre = "" if f == 0 else f"f{f}_"
    B = json.load(open(PRED / f"{pre}fa_btxrd_cls0.json"))["boxes"]
    tau = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]
    tau284 = json.load(open(CF284 / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]
    F = []
    for i in ids:
        s = sorted((b[4] for b in B.get(i, [])), reverse=True)
        top3 = [x for x in s if x >= tau][:3]
        F.append([float(bool(top3)), len(top3), s[0] if s else 0.0, sum(s[:3]), max([x for x in s if x >= tau284][:3], default=0.0)])
    return np.array(F)  # presence, count, top score, sum top-3, trust signal


def base_probs(f, role):
    return {r["image_id"]: float(r["p_yes"]) for r in json.load(open(BDIR / f"fold_{f}/B/{role}_predictions.json"))["records"] if r["question"] == CAN}


def jf_rows(f, role):
    return {r["image_id"]: r for r in json.load(open(YA / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_{role}.json"))["rows"]}


def trust_conf(f, p, s, signal):
    T = json.load(open(ROOT / f"v4_grounded_next/runs/joint/fold_{f}/trust_JF_v4cf_yolojoint_btxrd_r0.02.json"))["endpoints"]["fracture"][signal]
    margin = np.abs(logit(p)); yes = (p >= 0.5).astype(float)
    X = margin[:, None] if signal == "head" else np.c_[margin, yes, s, yes * s]
    return 1 / (1 + np.exp(-(X @ np.array(T["coef"]) + T["intercept"]))), T["threshold"]["0.80"]


import csv
GT = {f: json.load(open(ROOT / f"yolo_pilot/datasets/fa_fold{f}/gt.json")) for f in range(5)}
META = {r["image_id"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(ROOT / ".evaluation_runtime/data/fracatlas/FracAtlas/dataset.csv"))}
DISP = json.load(open(ROOT / "yolo_pilot/runs/summary_final/summary.json"))["detector"]


def auroc(y, p):
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = np.cumsum(np.r_[0, cnt[:-1]])[inv] + (cnt[inv] - 1) / 2.0
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)


def rows_named(f, name, role="test"):
    return {r["image_id"]: float(r["p_final"]) for r in json.load(open(YA / f"fold_{f}/{name}_{role}.json"))["rows"]}


def base_stats(f, bt, bfit, yfit, ids, cols=(0, 1, 2, 3)):
    """Base + detector statistics, fitted on calibration + model-val; returns test probabilities and calibration-role ones."""
    fit = sorted(bfit); cols = list(cols)
    w = fit_lr(np.c_[logit(np.array([bfit[i] for i in fit])), detector_feats(f, fit)[:, cols]], np.array([yfit[i] for i in fit]))
    g = lambda P, I: apply_lr(w, np.c_[logit(np.array([P[i] for i in I])), detector_feats(f, I)[:, cols]])
    return g(bt, ids), g


def load_all():
    """One row per FracAtlas test image, five folds concatenated."""
    D = {k: [] for k in ("id", "y", "fold", "cid", "m", "n", "smax", "state", "region", "hw", "area", "base", "stats", "jf", "jf43", "v4", "yolo")}
    CAL = []
    for f in range(5):
        jt = jf_rows(f, "test"); ids = sorted(jt); y = np.array([jt[i]["y"] for i in ids])
        bt = base_probs(f, "test"); bfit = base_probs(f, "calibration") | base_probs(f, "model_val")
        yfit = {i: int(GT[f][i]["fractured"]) for i in bfit}; ps, g = base_stats(f, bt, bfit, yfit, ids); F = detector_feats(f, ids)
        s43 = rows_named(f, "JF_s43_v4cf_yolojoint_btxrd_r0.02"); v4 = rows_named(f, "A_v4_sealed_frcnn")
        prop = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["test"]
        for k, i in enumerate(ids):
            gt = GT[f][i]; W, H = gt["size"]; bx = gt["boxes"]; P = prop[i]
            hit = any(iou(b, q) >= 0.3 for b in P for q in bx)
            st = ("correct" if hit else "off" if P else "missed") if y[k] else ("false" if P else "clean")
            rg = [r for r in ("hand", "leg", "hip", "shoulder") if META[i][r] == "1"]
            for key, v in dict(id=i, y=y[k], fold=f, cid=comp[i], m=bool(P), n=len(P), smax=F[k, 2], state=st, region=rg[0] if len(rg) == 1 else "mixed",
                               hw=int(META[i]["hardware"]), area=max([(q[2]-q[0])*(q[3]-q[1])/(W*H) for q in bx], default=np.nan), base=bt[i], stats=ps[k],
                               jf=jt[i]["p_final"], jf43=s43[i], v4=v4[i], yolo=F[k, 2]).items(): D[key].append(v)
        jc = jf_rows(f, "calibration"); cid_ = sorted(jc)
        CAL.append(dict(ids=cid_, y=np.array([jc[i]["y"] for i in cid_]), jf=np.array([jc[i]["p_final"] for i in cid_]), base=np.array([bfit[i] for i in cid_]), stats=g(bfit, cid_)))
    return {k: np.array(v) for k, v in D.items()}, CAL


def boots(D, B=2000, seed=20261223):
    g = [[np.where((D["fold"] == f) & (D["cid"] == c))[0] for c in np.unique(D["cid"][D["fold"] == f])] for f in range(5)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([q[j] for q in g for j in rng.integers(0, len(q), len(q))]) for _ in range(B)]


def mean_ap(y, p, fold, ix=None):
    if ix is not None: y, p, fold = y[ix], p[ix], fold[ix]
    return float(np.mean([ap(y[fold == f], p[fold == f]) for f in range(5)]))


def ci(v, a=95):
    v = np.asarray(v, float); return [float(x) for x in np.nanpercentile(v, [(100 - a) / 2, 100 - (100 - a) / 2])]
