"""Second external check on MURA v1.1 valid, protocol v2 (v4_grounded_next/runs/external_mura/PROTOCOL.md, post hoc,
locked 2026-12-07 before any prediction). Part A: false alarms on normal studies (with a FracAtlas internal
reference). Part B: label-shift stress test of the confidence layer on abnormal studies. No AUROC, AUPRC or
sensitivity against the MURA abnormal label is computed (withdrawn in protocol v2). Inputs from mura_ext.py.

Run: yolo_pilot/venv/bin/python -I mura_analyze.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
EXT = ROOT / "v4_grounded_next/runs/external_mura"
OUT = Path(__file__).resolve().parents[1] / "results/external_mura.json"
PRED = ROOT / "yolo_pilot/runs/pred"
SW = ROOT / "v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02"
YA = ROOT / "v4_grounded_next/runs/yolo_ablation"
BASE42 = ROOT / "refactor_v2/reports/local_noaux_refinement_v1"
CAN = "Is there a fracture in this X-ray?"
FROZEN = json.load(open(EXT / "frozen_artifacts.json"))
JFN = "JF_v4cf_yolojoint_btxrd_r0.02"
COVERED = {"XR_HAND", "XR_FINGER", "XR_WRIST", "XR_SHOULDER"}
F = range(5)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fit_lr(X, y, C=1e4, iters=200):  # as in pack1.py / ext_fusion.py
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


def feats(scores, tau):
    s = sorted(scores, reverse=True); top3 = [x for x in s if x >= tau][:3]
    return [float(bool(top3)), len(top3), s[0] if s else 0.0, sum(s[:3])]


def youden(y, p):
    best, t_best = -1, 0.5
    for t in np.unique(p):
        z = p >= t; j = z[y == 1].mean() + (~z[y == 0]).mean() - 1
        if j > best:
            best, t_best = j, float(t)
    return t_best


def trust(f, p, s):
    """Confidence of the stored layer and its 80% threshold -> (answered mask)."""
    T = json.load(open(ROOT / FROZEN[str(f)]["trust_file"]))["endpoints"]["fracture"]["head_detector"]
    pc = np.clip(p, 1e-6, 1 - 1e-6); margin = np.abs(np.log(pc / (1 - pc))); yes = (p >= 0.5).astype(float)
    c = 1 / (1 + np.exp(-(np.c_[margin, yes, s, yes * s] @ np.array(T["coef"]) + T["intercept"])))
    return c >= T["threshold"]["0.80"]


def fusion_weights(f):
    bfit = {r["image_id"]: r for role in ("calibration", "model_val")
            for r in json.load(open(BASE42 / f"fold_{f}/B/{role}_predictions.json"))["records"] if r["question"] == CAN}
    idf = sorted(bfit); B = json.load(open(PRED / f"{'' if f == 0 else f'f{f}_'}fa_btxrd_cls0.json"))["boxes"]
    tau = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]
    X = np.c_[logit(np.array([bfit[i]["p_yes"] for i in idf])), np.array([feats([b[4] for b in B.get(i, [])], tau) for i in idf])]
    return fit_lr(X, np.array([int(bfit[i]["gt"] == "yes") for i in idf])), tau, B


W = {f: fusion_weights(f) for f in F}

# ---------------- MURA predictions ----------------
rows = json.load(open(EXT / "cohort.json"))["rows"]
ids = [r["id"] for r in rows]; y = np.array([r["y"] for r in rows]); region = np.array([r["region"] for r in rows])
patients = sorted({r["patient"] for r in rows}); pidx = {p: k for k, p in enumerate(patients)}
pat = np.array([pidx[r["patient"]] for r in rows]); img_by_p = [np.where(pat == k)[0] for k in range(len(patients))]
J = [json.load(open(EXT / f"jf_fold{f}.json"))["rows"] for f in F]
Yb = [json.load(open(EXT / f"yolo_fold{f}.json"))["boxes"] for f in F]
R = {a: [json.load(open(EXT / f"refv2_fold{f}_{a}.json")) for f in F] for a in ("B", "V4")}
P = {"JF": np.array([[J[f][i]["p"] for i in ids] for f in F]),
     "Base": np.array([[R["B"][f]["p_yes"][i] for i in ids] for f in F]),
     "V4": np.array([[R["V4"][f]["p_yes"][i] for i in ids] for f in F])}
P["Base+statistics"] = np.array([apply_lr(W[f][0], np.c_[logit(P["Base"][f]), np.array([feats([b[4] for b in Yb[f][i]["0"]], W[f][1]) for i in ids])]) for f in F])
M = np.array([[J[f][i]["m"] for i in ids] for f in F]); S = np.array([[J[f][i]["s_trust"] for i in ids] for f in F])
ANS = np.array([trust(f, P["JF"][f], S[f]) for f in F])
YT = []
for f in F:
    cr = json.load(open(YA / f"fold_{f}/{JFN}_calibration.json"))["rows"]
    YT.append(youden(np.array([r["y"] for r in cr]), np.array([r["p_final"] for r in cr])))

nrm = y == 0; abn = y == 1
rng = np.random.default_rng(20261208)
boots = [np.concatenate([img_by_p[k] for k in rng.integers(0, len(patients), len(patients))]) for _ in range(2000)]


def spec(p, mask):
    return float((p[:, mask] < 0.5).mean())


res = {"protocol": "v2 (specificity on normal studies + label-shift stress test)", "n_images": len(ids),
       "normal_images": int(nrm.sum()), "abnormal_images": int(abn.sum()),
       "normal_patients": int(len({pat[i] for i in np.where(nrm)[0]}))}
A = {"specificity_0.5": {a: spec(pp, nrm) for a, pp in P.items()},
     "specificity_0.5_per_fold": {a: [float((pp[f, nrm] < 0.5).mean()) for f in F] for a, pp in P.items()}}
A["contrasts"] = {}
for b in ("Base", "Base+statistics", "V4"):
    d = []
    for ix in boots:
        m = ix[nrm[ix]]
        d.append(float((P["JF"][:, m] < 0.5).mean() - (P[b][:, m] < 0.5).mean()))
    A["contrasts"][f"JF - {b}"] = {"diff": A["specificity_0.5"]["JF"] - A["specificity_0.5"][b], "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                                   "folds_positive": int(sum((P["JF"][f, nrm] < 0.5).mean() > (P[b][f, nrm] < 0.5).mean() for f in F))}
A["jf_specificity_youden"] = {"thresholds": YT, "specificity": float(np.mean([(P["JF"][f, nrm] < YT[f]).mean() for f in F]))}
studies_n = sorted({r["study"] for r, n in zip(rows, nrm) if n}); sx = {s: k for k, s in enumerate(studies_n)}
st = np.array([sx[r["study"]] for r, n in zip(rows, nrm) if n])
A["study_false_alarm_any_image"] = {a: float(np.mean([np.bincount(st, weights=(pp[f, nrm] >= 0.5).astype(float), minlength=len(studies_n)).astype(bool).mean() for f in F]))
                                    for a, pp in P.items()}
A["jf_proposal_rate_normal"] = float(M[:, nrm].mean())
A["by_region"] = {g: {"normal_images": int((nrm & (region == g)).sum()), **{a: spec(pp, nrm & (region == g)) for a, pp in P.items()},
                      "jf_proposal_rate": float(M[:, nrm & (region == g)].mean())} for g in sorted(set(region))}
cov = np.isin(region, list(COVERED))
A["by_region_group"] = {k: {"normal_images": int((nrm & sel).sum()), **{a: spec(pp, nrm & sel) for a, pp in P.items()},
                            "jf_proposal_rate": float(M[:, nrm & sel].mean())}
                        for k, sel in (("covered_by_FracAtlas", cov), ("not_covered", ~cov))}
yes = P["JF"] >= 0.5
A["confidence_layer_normal"] = {"coverage": float(ANS[:, nrm].mean()), "acc_answered": float((~yes[:, nrm])[ANS[:, nrm]].mean()),
                                "released_false_yes_rate": float((ANS & yes)[:, nrm].mean())}
res["part_A_normal"] = A

# ---------------- FracAtlas internal reference (non-fractured test images) ----------------
ref = {a: [] for a in ("JF", "Base", "V4", "Base+statistics")}; refm, refc, reffy = [], [], []
for f in F:
    jr = {r["image_id"]: r for r in json.load(open(YA / f"fold_{f}/{JFN}_test.json"))["rows"]}
    ar = {r["image_id"]: r for r in json.load(open(YA / f"fold_{f}/A_v4_sealed_frcnn_test.json"))["rows"]}
    bt = {r["image_id"]: r for r in json.load(open(BASE42 / f"fold_{f}/B/test_predictions.json"))["records"] if r["question"] == CAN}
    n0 = sorted(i for i in jr if jr[i]["y"] == 0); w, tau, B = W[f]
    pj = np.array([jr[i]["p_final"] for i in n0]); pb = np.array([bt[i]["p_yes"] for i in n0])
    pf = apply_lr(w, np.c_[logit(pb), np.array([feats([b[4] for b in B.get(i, [])], tau) for i in n0])])
    for a, p in (("JF", pj), ("Base", pb), ("V4", np.array([ar[i]["p_final"] for i in n0])), ("Base+statistics", pf)):
        ref[a].append(float((p < 0.5).mean()))
    refm.append(float(np.mean([jr[i]["m"] for i in n0])))
    tt = FROZEN[str(f)]["tau_trust_signal_r0284"]
    s = np.array([max([b[4] for b in B.get(i, []) if b[4] >= tt][:3], default=0.0) for i in n0]); a_ = trust(f, pj, s)
    refc.append(float(a_.mean())); reffy.append(float((a_ & (pj >= 0.5)).mean()))
res["fracatlas_reference_normal"] = {"specificity_0.5": {a: float(np.mean(v)) for a, v in ref.items()},
                                     "jf_proposal_rate_normal": float(np.mean(refm)),
                                     "confidence_layer_coverage": float(np.mean(refc)), "released_false_yes_rate": float(np.mean(reffy))}

# ---------------- Part B: label-shift stress test ----------------
def shares(mask):
    return {"deferred": float((~ANS[:, mask]).mean()), "answered_yes": float((ANS & yes)[:, mask].mean()),
            "released_no": float((ANS & ~yes)[:, mask].mean()), "raw_yes": float(yes[:, mask].mean())}


d = [float((~ANS[:, ix[abn[ix]]]).mean() - (~ANS[:, ix[nrm[ix]]]).mean()) for ix in boots]
res["part_B_label_shift"] = {"abnormal": shares(abn), "normal": shares(nrm),
                             "deferral_abnormal_minus_normal": {"diff": shares(abn)["deferred"] - shares(nrm)["deferred"],
                                                                "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])]},
                             "jf_proposal_rate_abnormal": float(M[:, abn].mean())}
res["runtime_seconds"] = {"JF": [json.load(open(EXT / f"jf_fold{f}.json"))["seconds"] for f in F], **{a: [R[a][f]["seconds"] for f in F] for a in R}}
OUT.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
