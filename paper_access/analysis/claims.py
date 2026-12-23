"""Audit of the claims of the revised paper: every headline contrast recomputed from stored predictions.  yolo_pilot/venv/bin/python -I claims.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
D, _ = load_all(); y, fo = D["y"], D["fold"]; ids = D["id"]; R = {}
P = {k: D[k].astype(float) for k in ("base", "stats", "jf", "jf43", "v4", "yolo")}
def arm(n): 
    r = {}; [r.update({(f, i): p for i, p in rows_named(f, n).items()}) for f in range(5)]
    return np.array([r[(f, i)] for f, i in zip(fo, ids)])
P["swap"] = arm("E2_v4_sealed_yolojoint"); P["retr"] = arm("D2_v4cf_yolojoint"); P["cf_frcnn"] = arm("B_v4cf_frcnn"); P["J"] = arm("J_v4cf_yolojoint_btxrd")
BB = boots(D, 2000)
def at(y, p, s=.95): t = np.quantile(p[y == 0], s, method="higher"); return float((p[y == 1] > t).mean())
M = {k: [ap(y[fo == f], p[fo == f]) for f in range(5)] for k, p in P.items()}
for k, v in M.items(): R["auprc " + k] = [round(x, 4) for x in v] + [round(float(np.mean(v)), 4)]
bs = {k: np.array([mean_ap(y, p, fo, b) for b in BB]) for k, p in P.items()}
for a, b in (("jf", "base"), ("jf43", "base"), ("jf", "v4"), ("jf43", "v4"), ("jf", "stats"), ("jf43", "stats"), ("stats", "base"), ("jf", "yolo"), ("v4", "base"), ("swap", "v4"), ("retr", "v4"), ("retr", "swap"), ("retr", "cf_frcnn"), ("cf_frcnn", "v4"), ("jf", "J")):
    d = bs[a] - bs[b]; pf = [M[a][f] - M[b][f] for f in range(5)]
    R[f"{a}-{b}"] = dict(diff=float(np.mean(pf)), ci95=ci(d), ci90=ci(d, 90), folds=[round(x, 3) for x in pf], p=float(2 * min((d <= 0).mean(), (d >= 0).mean())))
def pooled(fn, a, b): return [fn(y, P[a]) - fn(y, P[b]), *ci([fn(y[i], P[a][i]) - fn(y[i], P[b][i]) for i in BB[:1000]])]
sens = lambda y, p: float((p[y == 1] >= .5).mean()); spec = lambda y, p: float((p[y == 0] < .5).mean())
for a in ("base", "v4", "stats", "jf", "jf43"): R["ops " + a] = dict(auroc=auroc(y, P[a]), sens=sens(y, P[a]), spec=spec(y, P[a]), s95=at(y, P[a]), acc=float(((P[a] >= .5) == y).mean()))
for n, fn in (("auroc", auroc), ("sens", sens), ("spec", spec), ("s95", at)): 
    for b in ("base", "v4"): R[f"{n} jf-{b}"] = pooled(fn, "jf", b)
# Holm correction over the eight contrasts of the gain figure; a bootstrap p of 0 is set to its resolution, 1/2000
H8 = ["jf-base", "jf43-base", "jf-yolo", "jf-v4", "swap-v4", "retr-v4", "retr-swap", "jf-J"]; top = 0.0
for i, k in enumerate(sorted(H8, key=lambda k: R[k]["p"])): top = max(top, min(1.0, (8 - i) * max(R[k]["p"], 1 / 2000))); R[k]["holm8"] = round(top, 4)
(Path(__file__).resolve().parents[1] / "results/claims.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
