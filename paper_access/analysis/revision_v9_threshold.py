"""Part B: use of region content at r = 0.284 against r = 0.02, five folds, seed 42.  yolo_pilot/venv/bin/python -I analysis/revision_v9_threshold.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
RES = Path(__file__).resolve().parents[1] / "results"; V = ROOT / "v4_grounded_next/runs"; fs = [f for f in range(5) if (V / f"revision_v9/preds/r284_fold{f}.json").exists()]; T = {}
def fold(p, K):
    d = json.load(open(p)); ids = list(d["y"]); y = np.array([d["y"][i] for i in ids]); w, o = d["with"], d["without"]["real"][0]; has = np.array([i in w["real"][0] for i in ids]); base = np.array([w["real"][0].get(i, o.get(i, np.nan)) for i in ids]); assert np.isfinite(base).all()
    return dict(y=y, has=has, c=np.array([comp[i] for i in ids]), ids=ids, real=[base], **{k: [np.array([x[i] if h else b for i, h, b in zip(ids, has, base)]) for x in w[k]] for k in K})
K = ("constant", "placebo", "swap_any", "removed"); T["0.284"] = [fold(V / f"revision_v9/preds/r284_fold{f}.json", K) for f in fs]; T["0.02"] = [fold(V / f"jf_controls/preds/content_fold{f}_s42.json", K) for f in fs]
for a, b in zip(T["0.284"], T["0.02"]):
    ix = [b["ids"].index(i) for i in a["ids"]]; assert (b["y"][ix] == a["y"]).all()
    for k in ("real",) + K: b[k] = [v[ix] for v in b[k]]
    b["has"], b["y"], b["c"], b["ids"] = b["has"][ix], a["y"], a["c"], a["ids"]
for f, a in zip(fs, T["0.284"]):                          # parity with the stored test predictions
    s = {r["image_id"]: r["p_final"] for r in json.load(open(YA / f"fold_{f}/J_v4cf_yolojoint_btxrd_test.json"))["rows"]}; print("fold", f, "max diff to stored own-box predictions", max(abs(s[i] - p) for i, p in zip(a["ids"], a["real"][0])))
rng = np.random.default_rng(20261223); G = [[np.where(t["c"] == c)[0] for c in np.unique(t["c"])] for t in T["0.02"]]; BB = [[np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]) for g in G] for _ in range(2000)]; full = [np.arange(len(t["y"])) for t in T["0.02"]]  # resamples of content_controls.py, seed 42
m = lambda r, k, B: float(np.mean([np.mean([ap(t["y"][b], v[b]) for v in t[k]]) for t, b in zip(T[r], B)])); R = {"folds": fs}; bs = {}
for r in T:
    b0 = np.array([m(r, "real", b) for b in BB]); R[r] = {"own": m(r, "real", full), "n_box": [[int((t["has"] & (t["y"] == c)).sum()) for c in (1, 0)] for t in T[r]]}
    R[r]["box_on_fractured_share"] = float(sum(x[0] for x in R[r]["n_box"]) / sum(sum(x) for x in R[r]["n_box"]))
    for k in K:
        d = np.array([m(r, k, b) for b in BB]) - b0; bs[r, k] = d; R[r][k] = dict(diff=m(r, k, full) - R[r]["own"], ci95=ci(d), ci90=ci(d, 90), folds=[float(np.mean([ap(t["y"], v) for v in t[k]]) - ap(t["y"], t["real"][0])) for t in T[r]])
R["interaction"] = {k: dict(diff=R["0.284"][k]["diff"] - R["0.02"][k]["diff"], ci95=ci(bs["0.284", k] - bs["0.02", k]), folds=[a - b for a, b in zip(R["0.284"][k]["folds"], R["0.02"][k]["folds"])]) for k in K}
json.dump(R, open(RES / "revision_v9_threshold.json", "w"), indent=1); [print(k, json.dumps(v)) for k, v in R.items()]
