"""Package 1 (post hoc, stored predictions only, no retraining): JF versus detector statistics, missed-fracture
control, calibration and selective-answering metrics on the five FracAtlas folds.

  - YOLO-only: highest fracture-class score of the fold's main detector (all boxes >= 0.001).
  - Late fusions of the region-free Base model with detector statistics (logistic regression, ridge C = 1e4, fitted
    per fold on the calibration + model-val roles; test never used): + presence, + count, + score, + all statistics
    (presence, count, top score, sum of top-3 scores); and the statistics without Base.
  - JF with a fallback when the detector gives no proposal: Base probability, max(JF, Base), or a logistic fusion of
    JF and Base fitted on calibration (JF has no stored model-val predictions).
  - Calibration (ECE 15 bins, Brier, reliability bins) of JF raw and Platt-scaled on calibration.
  - Selective answering: risk-coverage curves and AURC for three confidence signals (|p - 0.5|, the stored trust layer
    "head" and "head_detector"), and the false-negative risk of released "no" answers.
Paired bootstrap over FracAtlas components within folds (2,000 resamples).
Run: yolo_pilot/venv/bin/python -I pack1.py   (numpy only; logistic regression implemented below).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
YA = ROOT / "v4_grounded_next/runs/yolo_ablation"
BDIR = ROOT / "refactor_v2/reports/local_noaux_refinement_v1"
PRED = ROOT / "yolo_pilot/runs/pred"
SW = ROOT / "v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02"
CF284 = ROOT / "v4_grounded_next/runs/crossfit_yolo_joint"
OUT = Path(__file__).resolve().parents[1] / "results/pack1.json"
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


ARMS = ["YOLO-only", "Base", "Base+presence", "Base+count", "Base+score", "Base+statistics", "Statistics only",
        "JF", "JF, Base fallback", "JF, max fallback", "JF+Base fusion"]
per = {a: [] for a in ARMS}; Y, FOLD, CID, M = [], [], [], []
calib = {"raw": [], "platt": []}; rc = {"output": [], "head": [], "head_detector": []}; released = []
for f in range(5):
    jt, jc = jf_rows(f, "test"), jf_rows(f, "calibration")
    ids = sorted(jt); ids_fit = sorted(set(base_probs(f, "calibration")) | set(base_probs(f, "model_val")))
    bt = base_probs(f, "test"); bfit = base_probs(f, "calibration") | base_probs(f, "model_val")
    yfit = {r["image_id"]: int(r["y"]) for r in jc.values()}
    for role in ("model_val",):
        recs = json.load(open(BDIR / f"fold_{f}/B/{role}_predictions.json"))["records"]
        yfit |= {r["image_id"]: int(r["gt"] == "yes") for r in recs if r["question"] == CAN}
    y = np.array([jt[i]["y"] for i in ids]); pj = np.array([jt[i]["p_final"] for i in ids]); pb = np.array([bt[i] for i in ids])
    Ft = detector_feats(f, ids); Ff = detector_feats(f, ids_fit)
    yf = np.array([yfit[i] for i in ids_fit]); pbf = np.array([bfit[i] for i in ids_fit])
    def fus(cols, use_base=True):
        Xf = np.c_[logit(pbf), Ff[:, cols]] if use_base else Ff[:, cols]
        Xt = np.c_[logit(pb), Ft[:, cols]] if use_base else Ft[:, cols]
        return apply_lr(fit_lr(Xf, yf), Xt)
    m = Ft[:, 0] > 0
    # JF + Base fusion on calibration only
    cid = sorted(jc); pjc = np.array([jc[i]["p_final"] for i in cid]); pbc = np.array([bfit[i] for i in cid]); yc = np.array([jc[i]["y"] for i in cid])
    Fc = detector_feats(f, cid)
    wjb = fit_lr(np.c_[logit(pjc), logit(pbc), Fc[:, 0]], yc)
    scores = {"YOLO-only": Ft[:, 2], "Base": pb, "Base+presence": fus([0]), "Base+count": fus([1]), "Base+score": fus([2]),
              "Base+statistics": fus([0, 1, 2, 3]), "Statistics only": fus([0, 1, 2, 3], use_base=False), "JF": pj,
              "JF, Base fallback": np.where(m, pj, pb), "JF, max fallback": np.where(m, pj, np.maximum(pj, pb)),
              "JF+Base fusion": apply_lr(wjb, np.c_[logit(pj), logit(pb), Ft[:, 0]])}
    for a in ARMS:
        per[a].append(scores[a])
    Y.append(y); FOLD.append(np.full(len(y), f)); CID.append(np.array([comp[i] for i in ids])); M.append(m)
    # calibration of JF
    wp = fit_lr(logit(pjc)[:, None], yc)
    calib["raw"].append(pj); calib["platt"].append(apply_lr(wp, logit(pj)[:, None]))
    # selective answering on test
    correct = ((pj >= 0.5).astype(int) == y).astype(float)
    ch, th = trust_conf(f, pj, Ft[:, 4], "head"); cd, td = trust_conf(f, pj, Ft[:, 4], "head_detector")
    rc["output"].append((np.abs(pj - 0.5), correct)); rc["head"].append((ch, correct)); rc["head_detector"].append((cd, correct))
    released.append(dict(conf=cd, thr=td, p=pj, y=y, m=m))

y = np.concatenate(Y); fold = np.concatenate(FOLD); cid = np.concatenate(CID); m = np.concatenate(M)
S = {a: np.concatenate(v) for a, v in per.items()}
groups = [[np.where((fold == f) & (cid == c))[0] for c in np.unique(cid[fold == f])] for f in range(5)]
rng = np.random.default_rng(20261203); NB = 2000
boots = [np.concatenate([g[j] for g in groups for j in rng.integers(0, len(g), len(g))]) for _ in range(NB)]


def mean_fold(p, ix=None):
    ix = np.arange(len(y)) if ix is None else ix
    return float(np.mean([ap(y[ix][fold[ix] == f], p[ix][fold[ix] == f]) for f in range(5)]))


res = {"arms": {}, "JF_minus": {}}
BM = {a: np.array([mean_fold(S[a], ix) for ix in boots]) for a in ARMS}
for a in ARMS:
    p = S[a]; z = p >= 0.5
    res["arms"][a] = {"mean_fold_ap": mean_fold(p), "fold_ap": [ap(y[fold == f], p[fold == f]) for f in range(5)],
                      "sens": float(z[y == 1].mean()), "spec": float((~z[y == 0]).mean()),
                      "sens_no_box": float(z[(y == 1) & ~m].mean()), "sens_box": float(z[(y == 1) & m].mean()),
                      "n_fx_no_box": int(((y == 1) & ~m).sum())}
for a in ARMS:
    if a == "JF":
        continue
    d = BM["JF"] - BM[a]; est = res["arms"]["JF"]["mean_fold_ap"] - res["arms"][a]["mean_fold_ap"]
    res["JF_minus"][a] = {"diff": est, "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                          "folds_positive": int(sum(res["arms"]["JF"]["fold_ap"][f] > res["arms"][a]["fold_ap"][f] for f in range(5)))}
# calibration
res["calibration"] = {k: {"ece": ece(y, np.concatenate(v)), "brier": float(np.mean((np.concatenate(v) - y) ** 2)),
                          "reliability": rel_bins(y, np.concatenate(v))} for k, v in calib.items()}
# risk-coverage
res["risk_coverage"] = {}
for k, v in rc.items():
    conf = np.concatenate([a for a, _ in v]); cor = np.concatenate([b for _, b in v])
    cov, risk, aurc = risk_coverage(conf, cor)
    opt = np.sort(1 - cor); opt_aurc = float((np.cumsum(opt) / np.arange(1, len(opt) + 1)).mean())
    res["risk_coverage"][k] = {"aurc": aurc, "e_aurc": aurc - opt_aurc,
                               "curve": [[float(c), float(r)] for c, r in zip(cov[::40], risk[::40])]}
# released answers at the stored 80% threshold (head_detector)
conf = np.concatenate([r["conf"] for r in released]); thr = np.concatenate([np.full(len(r["y"]), r["thr"]) for r in released])
p = np.concatenate([r["p"] for r in released]); ans = conf >= thr; neg = ans & (p < 0.5)
res["released"] = {"coverage": float(ans.mean()), "acc_answered": float((((p >= 0.5) == (y == 1)) & ans).sum() / ans.sum()),
                   "released_no": int(neg.sum()), "npv_released_no": float((y[neg] == 0).mean()),
                   "missed_fx_released_no": int((neg & (y == 1)).sum()), "fx_total": int((y == 1).sum()),
                   "missed_fx_released_no_without_box": int((neg & (y == 1) & ~m).sum()),
                   "fx_without_box_deferred": float((~ans & (y == 1) & ~m).sum() / max(((y == 1) & ~m).sum(), 1))}
OUT.write_text(json.dumps(res, indent=1))
for a in ARMS:
    r = res["arms"][a]; d = res["JF_minus"].get(a)
    print(f"{a:20s} AP {r['mean_fold_ap']:.3f} sens {r['sens']:.3f} spec {r['spec']:.3f} sens|nobox {r['sens_no_box']:.3f}"
          + ("" if d is None else f"  JF-X {d['diff']:+.3f} [{d['ci95'][0]:+.3f};{d['ci95'][1]:+.3f}] folds+ {d['folds_positive']}"))
print(json.dumps({k: v for k, v in res.items() if k in ("released",)}, indent=0))
print({k: (round(v["ece"], 4), round(v["brier"], 4)) for k, v in res["calibration"].items()})
print({k: (round(v["aurc"], 4), round(v["e_aurc"], 4)) for k, v in res["risk_coverage"].items()})

# policy: additionally defer every "no" answer given without a proposal
mm = np.concatenate([r["m"] for r in released])
ans2 = ans & ~((p < 0.5) & ~mm); neg2 = ans2 & (p < 0.5)
res["released_defer_no_without_box"] = {"coverage": float(ans2.mean()), "acc_answered": float((((p >= 0.5) == (y == 1)) & ans2).sum() / ans2.sum()),
                                        "npv_released_no": float((y[neg2] == 0).mean()), "missed_fx_released_no": int((neg2 & (y == 1)).sum())}
OUT.write_text(json.dumps(res, indent=1))
print(res["released_defer_no_without_box"])
