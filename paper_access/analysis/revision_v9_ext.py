"""Part C: AUPRC on GRAZPEDWRI-DX with paired differences; FracAtlas folds 1-4 only; BTXRD without the four near-duplicates.  yolo_pilot/venv/bin/python -I analysis/revision_v9_ext.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/revision_v9_ext.json"; R = {}
E = ROOT / "v4_grounded_next/runs/external_grazped"; V = ROOT / "refactor_v2/reports/access_v1/external"; ids = json.load(open(V / "sample.json"))["ids"]
M = {r["filestem"]: r for r in csv.DictReader(open(ROOT / ".evaluation_runtime/data/external_grazpedwri/raw/dataset.csv", encoding="utf-8-sig"))}
y = np.array([M[i]["fracture_visible"].strip() in ("1", "1.0") for i in ids]).astype(int); n = len(ids); rng = np.random.default_rng(20261224); B = [rng.integers(0, n, n) for _ in range(1000)]
P = {"BoneVQA": [np.array([json.load(open(E / f"jf_fold{f}.json"))["rows"][i]["p"] for i in ids]) for f in range(5)]}
for a, k in (("Base", "B"), ("Initial", "V4")): P[a] = [np.array([json.load(open(V / f"fold_{f}_{k}.json"))["p_yes"][i] for i in ids]) for f in range(5)]
Y2 = [json.load(open(E / f"yolo_fold{f}.json"))["boxes"] for f in range(5)]; P["Detector"] = [np.array([b[i]["0"][0][4] if b[i]["0"] else 0. for i in ids]) for b in Y2]
X = {a: [np.mean([ap(y[b], p[b]) for p in pp]) for b in B] for a, pp in P.items()}; m = {a: float(np.mean([ap(y, p) for p in pp])) for a, pp in P.items()}
R["grazped_auprc"] = {a: dict(auprc=m[a], ci=ci(X[a]), folds=[ap(y, p) for p in P[a]], **({} if a == "BoneVQA" else dict(jf_minus=[m["BoneVQA"] - m[a], *ci(np.array(X["BoneVQA"]) - np.array(X[a]))]))) for a in P}; R["prevalence"] = float(y.mean())
D, _ = load_all(); yy, fo = D["y"], D["fold"]; BB = boots(D, 1000)
def m4(p, ix=None):
    q, w, f = (yy, p, fo) if ix is None else (yy[ix], p[ix], fo[ix]); return float(np.mean([ap(q[f == k], w[f == k]) for k in (1, 2, 3, 4)]))
Z = {a: D[a].astype(float) for a in ("base", "stats", "jf", "jf43", "yolo", "v4")}
ST = json.load(open(OUT.parent / "stats_same_boxes.json"))["models"]; R["stats_models"] = {k: v.get("folds") for k, v in ST.items() if isinstance(v, dict)}
b4 = {a: np.array([m4(p, b) for b in BB]) for a, p in Z.items()}; v4 = {a: m4(p) for a, p in Z.items()}
R["folds1to4"] = {"value": v4, **{f"{a}-{b}": [v4[a] - v4[b], *ci(b4[a] - b4[b])] for a, b in (("jf", "base"), ("jf43", "base"), ("jf", "yolo"), ("jf", "stats"), ("jf", "v4"))}}
print(json.dumps(R, indent=0)[:3500]); json.dump(R, open(OUT, "w"), indent=1)
