"""Part C: a VQA baseline made of simple rules. Fracture presence, count and position come from the detector boxes that BoneVQA receives (tau(0.02), top 3); body region,
view and multi-scan images from logistic regression on frozen BiomedCLIP features fitted on TRAIN; answers are written with the FracAtlas templates.
    yolo_pilot/venv/bin/python -I analysis/revision_v9_rules.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from collections import Counter, defaultdict
from common import *
import re
OUT = Path(__file__).resolve().parents[1] / "results/revision_v9_rules.json"; R = {}
src = (Path(__file__).resolve().parent / "qa_location.py").read_text(); exec(src[src.index("norm = lambda s"):src.index("S = {a: {}")])
Q = ROOT / "v4_grounded_next/runs/qa_families"; RM = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json"))
z = np.load(ROOT / "refactor_v2/reports/access_v1/image_baselines/biomedclip_cls.npz"); E = dict(zip(z["ids"].tolist(), z["F"].astype(float)))
REG, VIEW = ("hand", "leg", "hip", "shoulder"), ("frontal", "lateral", "oblique"); NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven"]
def join(x): x = list(x); return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]
def cells(bx, W, H): return [cell(b, W, H) for b in bx]
CL = [f"{r}-{c}" for c in ("left", "center", "right") for r in ("upper", "middle", "lower")]
def uniq(cs): return sorted({c if c != "middle-center" else "center" for c in cs}, key=lambda c: CL.index("middle-center" if c == "center" else c))
def answer(k, q, regs, cs, n, views, multi):
    if k == "Fracture presence": return "yes" if n else "no"
    if k == "Abnormality": return "fracture" if n else "no abnormality"
    if k == "Fracture count": return NUM[min(n, 7)]
    if k == "Multiple fractures": return "yes" if n >= 2 else "no"
    if k == "Hardware": return "no"
    if k == "Modality": return "x-ray"
    if k == "Body region (open)": return join(regs)
    if k == "Body region (closed)": return "yes" if set(regs) == {r for r in REG if re.search(rf"\b{r}\b", q)} else "no"
    if k == "Region fractured": return "yes" if n and set(regs) == {r for r in REG if re.search(rf"\b{r}\b", q)} else "no"
    if k == "View": return "yes" if any(v in views for v in VIEW if v in q) else "no"
    if k == "Multiple scans": return "yes" if multi else "no"
    c = uniq(cs) or ["center"]
    if k == "Fracture location": return f"{join(c)} of the {join(regs)}"
    if not n: return f"No fracture is seen in the {join(regs)}."
    return (f"A fracture is seen in the {join(regs)} at the {join(c)}." if n == 1 else f"{NUM[min(n,7)].capitalize()} fractures are seen in the {join(regs)} at the {join(c)}.")
A, T, G_, FO = {}, {}, {}, {}; acc = []
for f in range(5):
    tr = json.load(open(RM[str(f)]["roles"]["train"]["path"])); one = {r["image_id"]: r for r in tr}; I = sorted(one); X = np.stack([E[i] for i in I]); mu, sd = X.mean(0), X.std(0) + 1e-9; X = np.c_[(X - mu) / sd]
    lab = {**{r: [int(META[i][r]) for i in I] for r in REG}, **{v: [int(META[i][v]) for i in I] for v in VIEW}, "multiscan": [int(META[i]["multiscan"]) for i in I]}
    clf = {k: fit_lr(X, np.array(v, float), C=.01) for k, v in lab.items()}
    rec = json.load(open(Q / f"JF_fold{f}.json"))["records"]; te = sorted({r["image_id"] for r in rec}); Xt = np.c_[(np.stack([E[i] for i in te]) - mu) / sd]
    p = {k: dict(zip(te, apply_lr(c, Xt))) for k, c in clf.items()}; prop = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["test"]
    for k in ("hand", "leg", "hip", "shoulder", "frontal", "lateral", "oblique", "multiscan"): acc.append((k, float(np.mean([(p[k][i] >= .5) == int(META[i][k]) for i in te]))))
    for r in rec:
        i, k = r["image_id"], fam(r["question"]); g = GT[f][i]; W, H = g["size"]; ql = r["question"].lower(); K_ = key(r); G_[K_] = r["gt"]; FO[K_] = f
        T[K_] = answer(k, ql, [x for x in REG if META[i][x] == "1"], cells(g["boxes"], W, H), len(g["boxes"]), [v for v in VIEW if META[i][v] == "1"], META[i]["multiscan"] == "1")
        rg = [x for x in REG if p[x][i] >= .5] or [max(REG, key=lambda x: p[x][i])]; bx = prop[i]
        A[K_] = answer(k, ql, rg, cells(bx, W, H), len(bx), [v for v in VIEW if p[v][i] >= .5], p["multiscan"][i] >= .5)
Kx = sorted(G_); F = np.array([fam(k[1]) for k in Kx]); gg = np.array([norm(G_[k]) for k in Kx]); c = np.array([norm(A[k]) == t for k, t in zip(Kx, gg)], float); t = np.array([norm(T[k]) == q for k, q in zip(Kx, gg)], float)
bone = {}; [bone.update({key(r): r["pred"] for r in json.load(open(Q / f"JF_fold{f}.json"))["records"]}) for f in range(5)]; b = np.array([norm(bone[k]) == q for k, q in zip(Kx, gg)], float)
im = np.array([k[0] for k in Kx]); u, inv = np.unique(im, return_inverse=True); order = np.argsort(inv, kind="mergesort"); cut = np.split(order, np.cumsum(np.bincount(inv))[:-1]); rng = np.random.default_rng(20261223); BB = [np.concatenate([cut[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(1000)]  # one question-level bootstrap for qa_location.py, revision_v9.py and revision_v9_rules.py: same seed, order and number of resamples
fams = sorted(set(F)); keep = ~np.isin(F, ["Hardware", "Modality", "Multiple fractures"]); FI = {k: (F == k) for k in fams}
R["template_check"] = {k: float(t[FI[k]].mean()) for k in fams}; R["classifiers"] = {k: float(np.mean([a for q, a in acc if q == k])) for k in dict(acc)}
def e(m): d = b - c; return dict(n=int(m.sum()), rules=float(c[m].mean()), bonevqa=float(b[m].mean()), diff=[float(d[m].mean()), *ci([d[x][m[x]].mean() for x in BB])])
R["types"] = {k: e(FI[k]) for k in fams}; R["all"] = e(np.ones(len(F), bool)); R["without_near_constant"] = e(keep)
mac = lambda v, x, S: float(np.mean([v[x][FI[k][x]].mean() for k in S])); a0 = np.arange(len(F))
R["macro"] = dict(rules=mac(c, a0, fams), bonevqa=mac(b, a0, fams), diff=[mac(b, a0, fams) - mac(c, a0, fams), *ci([mac(b, x, fams) - mac(c, x, fams) for x in BB])])
KK = [k for k in fams if k not in ("Hardware", "Modality", "Multiple fractures")]; R["macro_keep"] = dict(rules=mac(c, a0, KK), bonevqa=mac(b, a0, KK), diff=[mac(b, a0, KK) - mac(c, a0, KK), *ci([mac(b, x, KK) - mac(c, x, KK) for x in BB])])
GX = {"fracture": ("Fracture presence", "Fracture count", "Abnormality", "Description"), "location": ("Region fractured", "Fracture location"), "not fracture": ("Body region (open)", "Body region (closed)", "View", "Multiple scans")}
R["groups"] = {k: e(np.isin(F, v)) for k, v in GX.items()}
bal = lambda v, k: float(np.mean([v[FI[k] & (gg == x)].mean() for x in ("yes", "no")])); R["balanced"] = {k: dict(rules=bal(c, k), bonevqa=bal(b, k)) for k in ("Fracture presence", "Region fractured", "Body region (closed)", "View", "Multiple scans", "Hardware", "Multiple fractures")}
json.dump(R, open(OUT, "w"), indent=1)
for k in ("template_check", "classifiers", "types", "all", "without_near_constant", "macro", "macro_keep", "groups", "balanced"): print(k, json.dumps(R[k]))
bad = [(k, T[k], G_[k]) for k, x in zip(Kx, t) if not x]; print(len(bad), bad[:12])
def balx(v, x, k): q = x[FI[k][x]]; return float(np.mean([v[q][gg[q] == t_].mean() for t_ in ("yes", "no")]))
R["bal_diff"] = [balx(b, a0, "Fracture presence") - balx(c, a0, "Fracture presence"), *ci([balx(b, x, "Fracture presence") - balx(c, x, "Fracture presence") for x in BB])]; print("bal_diff", R["bal_diff"]); json.dump(R, open(OUT, "w"), indent=1)
