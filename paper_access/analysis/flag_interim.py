"""Analysis of the retrained flag control: interim (folds 0-2) and complete (0,1,2,3,4) (v4_grounded_next/runs/jf_controls/AMENDMENT_1.md).
yolo_pilot/venv/bin/python -I flag_interim.py [folds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
FS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]
D, _ = load_all(); keep = np.isin(D["fold"], FS); D = {k: v[keep] for k, v in D.items()}; y, fo = D["y"], D["fold"]
fl = {f: rows_named(f, "JFctrl_flag") for f in FS}; P = {k: D[k].astype(float) for k in ("jf", "jf43", "base", "stats")}; P["flag"] = np.array([fl[f][i] for f, i in zip(fo, D["id"])])
g = [[np.where((fo == f) & (D["cid"] == c))[0] for c in np.unique(D["cid"][fo == f])] for f in FS]; rng = np.random.default_rng(20261223)
BB = [np.concatenate([q[j] for q in g for j in rng.integers(0, len(q), len(q))]) for _ in range(2000)]
ma = lambda p, ix=slice(None): float(np.mean([ap(y[ix][fo[ix] == f], p[ix][fo[ix] == f]) for f in FS]))
R = {"folds": FS, "n": int(len(y)), "auprc": {k: [ap(y[fo == f], p[fo == f]) for f in FS] + [ma(p)] for k, p in P.items()}}
B = {k: np.array([ma(p, b) for b in BB]) for k, p in P.items()}
for a, b in (("jf", "flag"), ("jf43", "flag"), ("flag", "base"), ("jf", "base"), ("stats", "flag")):
    d = B[a] - B[b]; R[f"{a}-{b}"] = dict(diff=ma(P[a]) - ma(P[b]), folds=[R["auprc"][a][k] - R["auprc"][b][k] for k in range(len(FS))], ci95=ci(d), ci90=ci(d, 90))
m = D["m"].astype(bool); R["auroc_with_box"] = {k: auroc(y[m], P[k][m]) for k in P}; R["n_box"] = [int((m & (y == 1)).sum()), int((m & (y == 0)).sum())]
bx = np.array([[auroc(y[b[m[b]]], P[k][b[m[b]]]) - auroc(y[b[m[b]]], P["flag"][b[m[b]]]) for k in ("jf", "jf43")] for b in BB]); R["auroc_with_box_diff"] = {k: dict(diff=R["auroc_with_box"][k] - R["auroc_with_box"]["flag"], ci95=ci(bx[:, j])) for j, k in enumerate(("jf", "jf43"))}
R["ops"] = {k: dict(sens=float((p[y == 1] >= .5).mean()), spec=float((p[y == 0] < .5).mean()), yes_false_box=float((p[m & (y == 0)] >= .5).mean()), sens_no_box=float((p[~m & (y == 1)] >= .5).mean())) for k, p in P.items()}
R["corr_jf_flag"] = float(np.corrcoef(logit(P["jf"]), logit(P["flag"]))[0, 1]); R["agree_jf_flag"] = float(((P["jf"] >= .5) == (P["flag"] >= .5)).mean()); R["agree_jf_jf43"] = float(((P["jf"] >= .5) == (P["jf43"] >= .5)).mean())
(Path(__file__).resolve().parents[1] / ("results/flag_interim.json" if FS == [0, 1, 2] else "results/flag_folds_" + "".join(map(str, FS)) + ".json")).write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
