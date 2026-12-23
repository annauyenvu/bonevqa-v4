"""JF with class-agnostic boxes on GRAZPEDWRI-DX: AUROC against the locked run (image bootstrap, mean of five checkpoints).
    yolo_pilot/venv/bin/python -I ext_agnostic_stats.py"""
import csv, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; ROOT = Path("/Users/uyen/Downloads/BONEVQA"); E = ROOT / "v4_grounded_next/runs/external_grazped"
ids = json.load(open(ROOT / "refactor_v2/reports/access_v1/external/sample.json"))["ids"]; M = {r["filestem"]: r for r in csv.DictReader(open(ROOT / ".evaluation_runtime/data/external_grazpedwri/raw/dataset.csv", encoding="utf-8-sig"))}
y = np.array([M[i]["fracture_visible"].strip() in ("1", "1.0") for i in ids]).astype(int); n = len(ids)
def rankdata(s): u, k, c = np.unique(s, return_inverse=True, return_counts=True); return (np.cumsum(c) - (c - 1) / 2)[k]
def auc(y, s): r = rankdata(s); p = y.sum(); return (r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))
F = [f for f in range(5) if (H / f"results/grazped_jf_agnostic_fold{f}.json").exists()]; A, L, W = [], [], []
for f in F:
    a = json.load(open(H / f"results/grazped_jf_agnostic_fold{f}.json")); r = json.load(open(E / f"jf_fold{f}.json"))["rows"]
    L.append(np.array([r[i]["p"] for i in ids])); A.append(np.array([a["p"].get(i, r[i]["p"]) for i in ids])); W.append(np.array([i in a["p"] for i in ids]))
def m(S, ix=slice(None)): return float(np.mean([auc(y[ix], s[ix]) for s in S]))
rng = np.random.default_rng(20261223); B = [rng.integers(0, n, n) for _ in range(1000)]; q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
R = dict(folds=F, locked=m(L), agnostic=m(A), agnostic_ci=q([m(A, b) for b in B]), diff=m(A) - m(L), diff_ci=q([m(A, b) - m(L, b) for b in B]), diff_folds=[float(auc(y, a) - auc(y, l)) for a, l in zip(A, L)],
         box_rate_fractured=[float(w[y == 1].mean()) for w in W], box_rate_normal=[float(w[y == 0].mean()) for w in W],
         sens=[float(np.mean([(s[y == 1] >= .5).mean() for s in S])) for S in (L, A)], spec=[float(np.mean([(s[y == 0] < .5).mean() for s in S])) for S in (L, A)])
V = ROOT / "refactor_v2/reports/access_v1/external"
def load(p): d = json.load(open(p))["p_yes"]; return np.array([d[i] for i in ids], float)
for nm in ("B", "V4"):
    S = [load(V / f"fold_{f}_{nm}.json") for f in F]; R[f"auroc_{nm}"] = m(S); R[f"diff_{nm}"] = [m(A) - m(S), *q([m(A, b) - m(S, b) for b in B])]
json.dump(R, open(H / "results/ext_agnostic_stats.json", "w"), indent=1); print(json.dumps(R, indent=1))
