"""GRAZPEDWRI-DX, post hoc, stored predictions and boxes only (review point 7): fracture-only detector Y1 (fold 0), joint Y2
with fracture class, lesion class and class-agnostic score; subgroups by age, cast, metal and projection; matched operating
points; prevalence-adjusted average precision.   yolo_pilot/venv/bin/python -I ext_extra.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/ext_extra.json"; E = ROOT / "v4_grounded_next/runs/external_grazped"; V = ROOT / "refactor_v2/reports/access_v1/external"
ids = json.load(open(V / "sample.json"))["ids"]; M = {r["filestem"]: r for r in csv.DictReader(open(ROOT / ".evaluation_runtime/data/external_grazpedwri/raw/dataset.csv", encoding="utf-8-sig"))}
y = np.array([M[i]["fracture_visible"].strip() in ("1", "1.0") for i in ids]).astype(int); n = len(ids); rng = np.random.default_rng(20261223); B = [rng.integers(0, n, n) for _ in range(1000)]
def flat(b): return np.array([b[i][0][4] if b[i] else 0. for i in ids])
Y2 = [json.load(open(E / f"yolo_fold{f}.json"))["boxes"] for f in range(5)]; Y1 = json.load(open(OUT.parent / "grazped_y1_fold0.json"))
s0 = [np.array([b[i]["0"][0][4] if b[i]["0"] else 0. for i in ids]) for b in Y2]; s1 = [np.array([b[i]["1"][0][4] if b[i]["1"] else 0. for i in ids]) for b in Y2]
neg = [i for i in Y1["fa_val"] if not GT[0][i]["fractured"]]; sv = np.sort([Y1["fa_val"][i][0][4] if Y1["fa_val"][i] else 0. for i in neg])
def tau(r): return min([t for t in np.unique(np.r_[sv, 1.0]) if (sv >= t).mean() <= r])
R = {"y1_tau": {str(r): float(tau(r)) for r in (.02, .284)}}; y1 = flat(Y1["grazped"])
t1 = np.array([Y1["fa_test"][i][0][4] if Y1["fa_test"][i] else 0. for i in Y1["fa_test"]]); yt = np.array([int(GT[0][i]["fractured"]) for i in Y1["fa_test"]])
R["y1_fold0"] = dict(internal_auroc=auroc(yt, t1), auroc=auroc(y, y1), ci=ci([auroc(y[b], y1[b]) for b in B]), **{f"rate_pos_{r}": float((y1[y == 1] >= tau(r)).mean()) for r in (.02, .284)}, **{f"rate_neg_{r}": float((y1[y == 0] >= tau(r)).mean()) for r in (.02, .284)})
R["y2_fold0"] = dict(fracture=auroc(y, s0[0]), lesion=auroc(y, s1[0]), agnostic=auroc(y, np.maximum(s0[0], s1[0])))
for nm, S in (("fracture", s0), ("lesion", s1), ("agnostic", [np.maximum(a, b) for a, b in zip(s0, s1)])):
    R["y2_" + nm] = dict(auroc=float(np.mean([auroc(y, s) for s in S])), ci=ci([np.mean([auroc(y[b], s[b]) for s in S]) for b in B]), per_fold=[auroc(y, s) for s in S])
tb = [json.load(open(ROOT / f"v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02/fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"] for f in range(5)]
R["y2_fracture_rate_pos_neg"] = [[float((s[y == k] >= t).mean()) for k in (1, 0)] for s, t in zip(s0, tb)]
P = {"JF": [np.array([json.load(open(E / f"jf_fold{f}.json"))["rows"][i]["p"] for i in ids]) for f in range(5)]}
for a, k in (("Base", "B"), ("V4", "V4")):
    P[a] = [np.array([json.load(open(V / f"fold_{f}_{k}.json"))["p_yes"][i] for i in ids]) for f in range(5)]
age = np.array([float(M[i]["age"]) for i in ids]); col = lambda c: np.array([M[i][c].strip() in ("1", "1.0") for i in ids])
sub = {"all": np.ones(n, bool), "age < 8": age < 8, "age 8-12": (age >= 8) & (age < 13), "age >= 13": age >= 13, "cast": col("cast"), "no cast": ~col("cast"), "metal": col("metal"), "no metal": ~col("metal"),
       "projection 1": np.array([M[i]["projection"].strip() == "1" for i in ids]), "projection 2": np.array([M[i]["projection"].strip() == "2" for i in ids])}
R["sub"] = {k: {"n": int(s.sum()), "pos": int(y[s].sum()), **{a: float(np.mean([auroc(y[s], p[s]) for p in pp])) for a, pp in P.items()}} for k, s in sub.items()}
def sens_spec(p, sp): return float((p[y == 1] > np.quantile(p[y == 0], sp, method="higher")).mean())
R["sens_at_spec"] = {a: {str(s): float(np.mean([sens_spec(p, s) for p in pp])) for s in (.8, .9, .95)} for a, pp in P.items()}
def apw(y, p, pi):  # average precision re-weighted to prevalence pi
    w = np.where(y == 1, pi / y.mean(), (1 - pi) / (1 - y.mean())); o = np.argsort(-p, kind="mergesort"); yy, ww = y[o], w[o]; tp = np.cumsum(yy * ww); fp = np.cumsum((1 - yy) * ww)
    return float(np.sum(np.diff(np.r_[0., tp / tp[-1]]) * tp / (tp + fp)))
R["ap_at_prev_0.178"] = {a: float(np.mean([apw(y, p, .178) for p in pp])) for a, pp in P.items()}; R["ap"] = {a: float(np.mean([ap(y, p) for p in pp])) for a, pp in P.items()}
OUT.write_text(json.dumps(R, indent=1)); print(json.dumps(R))
