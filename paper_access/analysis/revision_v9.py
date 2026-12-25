"""Part C of v4_grounded_next/runs/revision_v9/PROTOCOL.md: descriptive results from stored predictions.  yolo_pilot/venv/bin/python -I analysis/revision_v9.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from collections import Counter, defaultdict
from common import *
import re
OUT = Path(__file__).resolve().parents[1] / "results/revision_v9.json"; R = {}
src = (Path(__file__).resolve().parent / "qa_location.py").read_text(); exec(src[src.index("norm = lambda s"):src.index("S = {a: {}")])
# ---- C1 macro average, balanced accuracy, constant types, rule baseline
Q = ROOT / "v4_grounded_next/runs/qa_families"; RM = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json"))
A = {a: {} for a in ("BoneVQA", "Base", "Question-only")}; REC = {}; FO = {}
for f in range(5):
    for r in json.load(open(Q / f"JF_fold{f}.json"))["records"]: k = key(r); A["BoneVQA"][k] = r["pred"]; REC[k] = r["gt"]; FO[k] = f
    for r in json.load(open(BDIR / f"fold_{f}/B/test_predictions.json"))["records"]: A["Base"][key(r)] = r["pred"]
    tr = defaultdict(Counter)
    for r in json.load(open(RM[str(f)]["roles"]["train"]["path"])): tr[fam(r["question"])][norm(r["answer"])] += 1
    for k in REC:
        if FO[k] == f: A["Question-only"][k] = tr[fam(k[1])].most_common(1)[0][0]
K = sorted(REC); F = np.array([fam(k[1]) for k in K]); g = np.array([norm(REC[k]) for k in K]); im = np.array([k[0] for k in K]); u, inv = np.unique(im, return_inverse=True); by = [np.where(inv == j)[0] for j in range(len(u))]
rng = np.random.default_rng(20261223); BB = [np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(1000)]  # one question-level bootstrap for qa_location.py, revision_v9.py and revision_v9_rules.py: same seed, order and number of resamples
C = {a: np.array([norm(P[k]) == t for k, t in zip(K, g)], float) for a, P in A.items()}
fams = sorted(set(F)); R["n_types"] = {k: int((F == k).sum()) for k in fams}
gold = {k: Counter(g[F == k]) for k in fams}; R["top_share"] = {k: [v.most_common(1)[0][0], v.most_common(1)[0][1] / sum(v.values()), len(v)] for k, v in gold.items()}
fi = {k: F == k for k in fams}
def macro(c, ix, S): return float(np.mean([c[ix][F[ix] == k].mean() for k in S]))
allx = np.arange(len(K)); NC = [k for k in fams if R["top_share"][k][1] >= .95]; KEEP = [k for k in fams if k not in NC]
def pack(fn, arms=("Question-only", "Base", "BoneVQA")):
    e = {a: fn(C[a], allx) for a in arms}; b = {a: [fn(C[a], x) for x in BB] for a in arms}
    for a in arms: e[a + "_ci"] = ci(b[a])
    for q in arms[:-1]: e[f"BoneVQA-{q}"] = [e["BoneVQA"] - e[q], *ci(np.array(b["BoneVQA"]) - np.array(b[q]))]
    return e
R["near_constant"] = NC; keep = np.isin(F, KEEP)
R["micro_all"] = pack(lambda c, x: float(c[x].mean())); R["macro_all"] = pack(lambda c, x: macro(c, x, fams)); R["macro_keep"] = pack(lambda c, x: macro(c, x, KEEP)); R["micro_keep"] = pack(lambda c, x: float(c[x][keep[x]].mean())); R["n_keep"] = int(keep.sum())
YN = [k for k in fams if set(gold[k]) <= {"yes", "no"} and len(gold[k]) == 2]; R["yes_no_types"] = YN; pred = {a: np.array([norm(P[k]) for k in K]) for a, P in A.items()}
def bal(c, x, k): s = x[F[x] == k]; return float(np.mean([c[s][g[s] == t].mean() if (g[s] == t).any() else np.nan for t in ("yes", "no")]))
R["balanced"] = {k: dict(n=int(fi[k].sum()), yes=float((g[fi[k]] == "yes").mean()), **pack(lambda c, x: bal(c, x, k))) for k in YN}
R["balanced_macro"] = pack(lambda c, x: float(np.nanmean([bal(c, x, k) for k in YN])))
R["per_type"] = {k: {a: float(C[a][fi[k]].mean()) for a in C} for k in fams}
json.dump(R, open(OUT, "w"), indent=1)
for k in ("near_constant", "yes_no_types", "micro_all", "macro_all", "micro_keep", "macro_keep", "n_keep", "balanced_macro"): print(k, json.dumps(R[k]))
for k in fams: print(k, R["n_types"][k], R["top_share"][k], R["per_type"][k], R["balanced"].get(k, {}).get("BoneVQA"), R["balanced"].get(k, {}).get("Base"), R["balanced"].get(k, {}).get("Question-only"))
for k in fams:
    q = sorted({kk[1] for kk, x in zip(K, F) if x == k})[:6]; print(k, q, gold[k].most_common(4))
