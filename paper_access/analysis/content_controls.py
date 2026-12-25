"""Part B of jf_controls/PROTOCOL.md: content interventions on trained JF, all available folds, seeds 42 and 43.
Effects are averaged over random draws at the metric level, then over folds.   yolo_pilot/venv/bin/python -I content_controls.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
P = ROOT / "v4_grounded_next/runs/jf_controls/preds"; OUT = Path(__file__).resolve().parents[1] / "results/content_controls.json"
CONDS = ["constant", "grey", "swap_any", "swap_fp", "swap_tp", "placebo", "oracleloc", "removed"]; NB = 2000; R = {}
rng = np.random.default_rng(20261223)
def summ(v, lo=2.5, hi=97.5):
    v = np.array(v, float); return [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))]
def run(files):
    T = []
    for p in files:
        d = json.load(open(p)); ids = list(d["y"]); y = np.array([d["y"][i] for i in ids]); has = np.array([i in d["with"]["real"][0] for i in ids]); c = np.array([comp[i] for i in ids])
        base = np.array([d["with"]["real"][0].get(i, d["without"]["real"][0].get(i, np.nan)) for i in ids]); V = {"real": [base]}
        for k in CONDS: V[k] = [np.array([x[i] if h else b for i, h, b in zip(ids, has, base)]) for x in d["with"][k]]
        for k in ("added", "added_constant"): V[k] = [np.array([b if h else x[i] for i, h, b in zip(ids, has, base)]) for x in d["without"][k]]
        T.append(dict(y=y, has=has, c=c, V=V, pool=d["pool"]))
    def boot():
        o = []
        for t in T:
            u, inv = np.unique(t["c"], return_inverse=True); g = [np.where(inv == k)[0] for k in range(len(u))] if "g" not in t else t["g"]; t["g"] = g
            o.append(np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]))
        return o
    full = [np.arange(len(t["y"])) for t in T]; B = [boot() for _ in range(NB)]
    apm = lambda ix, k: float(np.mean([np.mean([ap(t["y"][i], v[i]) for v in t["V"][k]]) for t, i in zip(T, ix)]))
    def within(ix, k):   # pooled over folds, the definition of strata_reliability.py
        yy = np.concatenate([t["y"][i[t["has"][i]]] for t, i in zip(T, ix)])
        return float(np.mean([auroc(yy, np.concatenate([t["V"][k][d][i[t["has"][i]]] for t, i in zip(T, ix)])) for d in range(len(T[0]["V"][k]))]))
    r = {"folds": len(T), "pool": [t["pool"] for t in T], "auprc": {}, "auroc_with_box": {}, "dp_flip": {}, "added": {}}
    B2 = B[:NB]; ref = [apm(b, "real") for b in B2]; refw = [within(b, "real") for b in B2]; a0, w0 = apm(full, "real"), within(full, "real")
    r["auprc"]["real"] = [a0]; r["auroc_with_box"]["real"] = [w0, *summ(refw)]
    for k in CONDS:
        d = [apm(b, k) - q for b, q in zip(B2, ref)]; m = apm(full, k)
        r["auprc"][k] = dict(value=m, diff=m - a0, ci95=summ(d), ci90=summ(d, 5, 95), folds=[float(np.mean([ap(t["y"], v) for v in t["V"][k]]) - ap(t["y"], t["V"]["real"][0])) for t in T])
        dw = [within(b, k) - q for b, q in zip(B2, refw)]; mw = within(full, k); r["auroc_with_box"][k] = dict(value=mw, diff=mw - w0, ci95=summ(dw))
        for nm, cls in (("fractured", 1), ("normal", 0)):
            q = [(t["has"] & (t["y"] == cls)) for t in T]
            dp = np.concatenate([np.mean([v[s] - t["V"]["real"][0][s] for v in t["V"][k]], 0) for t, s in zip(T, q)])
            fl = np.concatenate([np.mean([(v[s] >= .5) != (t["V"]["real"][0][s] >= .5) for v in t["V"][k]], 0) for t, s in zip(T, q)])
            ys = np.concatenate([np.mean([v[s] >= .5 for v in t["V"][k]], 0) for t, s in zip(T, q)]); y0 = np.concatenate([t["V"]["real"][0][s] >= .5 for t, s in zip(T, q)])
            r["dp_flip"][f"{k}|{nm}"] = dict(n=int(len(dp)), dp=float(dp.mean()), flip=float(fl.mean()), yes=float(ys.mean()), yes_real=float(y0.mean()))
    for nm, cls in (("fractured", 1), ("normal", 0)):
        q = [(~t["has"]) & (t["y"] == cls) for t in T]; e = {}
        for k in ("real", "added", "added_constant"):
            x = np.concatenate([t["V"][k][0][s] >= .5 for t, s in zip(T, q)]); cc = np.concatenate([t["c"][s] for t, s in zip(T, q)]); u, inv = np.unique(cc, return_inverse=True)
            bs = [np.bincount(inv, x, len(u))[z].sum() / np.bincount(inv, minlength=len(u))[z].sum() for z in (rng.integers(0, len(u), len(u)) for _ in range(NB))]
            e[k] = dict(n=int(len(x)), yes=float(x.mean()), ci95=summ(bs), mean_p=float(np.concatenate([t["V"][k][0][s] for t, s in zip(T, q)]).mean()))
        r["added"][nm] = e
    return r
for s in (42, 43):
    fs = sorted(P.glob(f"content_fold*_s{s}.json"))
    if fs: R[f"seed{s}"] = run(fs)
OUT.write_text(json.dumps(R, indent=1))
for s, r in R.items():
    print("==", s, "folds", r["folds"], "AUPRC", r["auprc"]["real"], "AUROC|box", r["auroc_with_box"]["real"])
    for k in CONDS: print(k, json.dumps(r["auprc"][k]), json.dumps(r["auroc_with_box"][k]), "| fx", json.dumps(r["dp_flip"][k + "|fractured"]), "| nl", json.dumps(r["dp_flip"][k + "|normal"]))
    print(json.dumps(r["added"]))
