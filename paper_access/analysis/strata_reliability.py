"""Stored-prediction analyses for the revision (no inference): detector-state strata, sensitivity at matched specificity,
released-negative risk, selective answering at equal coverage with and without detector input, site and lesion-size
subgroups, detector operating points per fold, late fusion of image-only classifiers with the detector statistics,
duplicate-sensitivity.   yolo_pilot/venv/bin/python -I strata_reliability.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/strata_reliability.json"
D, CAL = load_all(); y, fo, st = D["y"], D["fold"], D["state"]; n = len(y); B = boots(D); A = ("base", "stats", "jf", "jf43"); R = {}
IB = ROOT / "refactor_v2/reports/access_v1/image_baselines"
# ---- fold table
pr = json.load(open(ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json"))
R["folds"] = []
for f in range(5):
    g = GT[f]; row = {}
    for role, key in (("train", "train"), ("val", "model_val"), ("cal", "calibration"), ("test", "test")):
        s = [i for i, v in g.items() if v["role"] == role]; row[key] = [len(s), int(sum(g[i]["fractured"] for i in s))]
    row["test_components"] = len({comp[i] for i, v in g.items() if v["role"] == "test"}); R["folds"].append(row)
# ---- detector operating points on test
R["detector_points"] = []
for f in range(5):
    pre = "" if f == 0 else f"f{f}_"; bx = json.load(open(PRED / f"{pre}fa_btxrd_cls0.json"))["boxes"]
    tau = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]; row = {"fold": f}
    s = np.where(fo == f)[0]
    for nm, t in (("display", DISP[str(f)]["fracatlas"]["own_best_threshold"]), ("proposal", tau)):
        tp = tot = det = 0; fired = []
        for j in s:
            b = [q for q in bx.get(D["id"][j], []) if q[4] >= t][:3]; gt = GT[f][D["id"][j]]["boxes"]; fired.append(bool(b))
            tot += len(gt); det += len(b); tp += sum(any(iou(q, g) >= .5 for q in b) for g in gt)
        fired = np.array(fired); row[nm] = dict(threshold=t, fpr_test=float(fired[y[s] == 0].mean()), sens_image=float(fired[y[s] == 1].mean()), recall_iou50=tp / tot)
    R["detector_points"].append(row)
# ---- strata by detector state at the proposal level
R["strata"] = {}
for k in ("correct", "off", "missed", "false", "clean"):
    s = st == k; want = 1 if k in ("correct", "off", "missed") else 0; e = {"n": int(s.sum())}
    for a in A:
        c = ((D[a] >= .5).astype(int) == want).astype(float); e[a] = [float(c[s].mean()), *ci([c[ix][s[ix]].mean() for ix in B])]
    for a, b in (("jf", "base"), ("jf", "stats"), ("jf43", "stats")):
        d = ((D[a] >= .5).astype(int) == want).astype(float) - ((D[b] >= .5).astype(int) == want).astype(float)
        e[f"{a}-{b}"] = [float(d[s].mean()), *ci([d[ix][s[ix]].mean() for ix in B])]
    R["strata"][k] = e
# discrimination inside the two availability strata, pooled over folds after within-fold rank normalisation is not needed: AUROC pooled
R["within"] = {}
for nm, s in (("with proposal", D["m"]), ("without proposal", ~D["m"])):
    e = {"n": int(s.sum()), "pos": int(y[s].sum())}
    for a in A + ("yolo",):
        e[a] = [auroc(y[s], D[a][s]), *ci([auroc(y[ix][s[ix]], D[a][ix][s[ix]]) for ix in B])]
    for a, b in (("jf", "base"), ("jf", "stats"), ("jf", "yolo"), ("jf43", "yolo"), ("jf43", "base")):
        e[f"{a}-{b}"] = [e[a][0] - e[b][0], *ci([auroc(y[ix][s[ix]], D[a][ix][s[ix]]) - auroc(y[ix][s[ix]], D[b][ix][s[ix]]) for ix in B])]
    R["within"][nm] = e
# ---- sensitivity at matched specificity (threshold on the fold's negatives of test: descriptive, same rule for all models)
def sens_at(p, ix, sp):
    out = []
    for f in range(5):
        i = ix[fo[ix] == f]; t = np.quantile(p[i][y[i] == 0], sp, method="higher"); out.append((p[i][y[i] == 1] > t).mean())
    return float(np.mean(out))
R["sens_at_spec"] = {}; full = np.arange(n)
for sp in (.90, .95, .97):
    e = {a: [sens_at(D[a], full, sp), *ci([sens_at(D[a], ix, sp) for ix in B[:1000]])] for a in A + ("yolo", "v4")}
    for a, b in (("jf", "stats"), ("jf", "base")):
        e[f"{a}-{b}"] = [e[a][0] - e[b][0], *ci([sens_at(D[a], ix, sp) - sens_at(D[b], ix, sp) for ix in B[:1000]])]
    R["sens_at_spec"][str(sp)] = e
# ---- equivalence of the fusion and JF
R["equivalence"] = {}
for a, b in (("jf", "stats"), ("jf43", "stats"), ("jf", "jf43"), ("jf", "base"), ("stats", "base")):
    v = [mean_ap(y, D[a], fo, ix) - mean_ap(y, D[b], fo, ix) for ix in B]
    R["equivalence"][f"{a}-{b}"] = dict(diff=mean_ap(y, D[a], fo) - mean_ap(y, D[b], fo), ci95=ci(v), ci90=ci(v, 90))
# ---- selective answering at 80% target coverage; thresholds from calibration
conf = {}
def add(nm, p, c, thr): conf[nm] = (p, c, thr)
C = {k: np.zeros(n) for k in ("jf_trust", "jf_margin", "base_margin", "stats_margin", "jf_basemargin")}; T = {k: np.zeros(n, bool) for k in C}
for f in range(5):
    s = fo == f; k = CAL[f]; F284 = detector_feats(f, list(D["id"][s]))[:, 4]; Fc = detector_feats(f, k["ids"])[:, 4]
    for nm, te, ca in (("jf_trust", trust_conf(f, D["jf"][s], F284, "head_detector")[0], trust_conf(f, k["jf"], Fc, "head_detector")[0]),
                       ("jf_margin", np.abs(logit(D["jf"][s])), np.abs(logit(k["jf"]))), ("base_margin", np.abs(logit(D["base"][s])), np.abs(logit(k["base"]))),
                       ("stats_margin", np.abs(logit(D["stats"][s])), np.abs(logit(k["stats"]))), ("jf_basemargin", np.abs(logit(D["base"][s])), np.abs(logit(k["base"])))):
        C[nm][s] = te; T[nm][s] = te >= np.quantile(ca, .20)
P = {"jf_trust": "jf", "jf_margin": "jf", "base_margin": "base", "stats_margin": "stats", "jf_basemargin": "jf"}
def sel(nm, keep, ix=None):
    ix = full if ix is None else ix; p = D[P[nm]][ix]; k = keep[ix]; yy = y[ix]; a = (p >= .5).astype(int); neg = k & (a == 0)
    return dict(coverage=float(k.mean()), accuracy=float((a == yy)[k].mean()), npv=float((yy[neg] == 0).mean()), released_no=float((neg & (yy == 1)).sum() / (yy == 1).sum()), sens_kept=float((a[k & (yy == 1)] == 1).mean()))
R["selective80"] = {}
for nm in C:
    e = sel(nm, T[nm]); b = [sel(nm, T[nm], ix) for ix in B[:1000]]; R["selective80"][nm] = {k: [e[k], *ci([q[k] for q in b])] for k in e}
# equal coverage exactly 80% within each fold
def top(nm, q):
    k = np.zeros(n, bool)
    for f in range(5):
        s = np.where(fo == f)[0]; o = s[np.argsort(-C[nm][s], kind="mergesort")]; k[o[:int(round(q * len(s)))]] = True
    return k
R["equal_coverage"] = {str(q): {nm: sel(nm, top(nm, q)) for nm in C} for q in (.5, .6, .7, .8, .9)}
# largest coverage with released-negative share of fractures <= 5% and <= 10%
R["safety_coverage"] = {}
for nm in C:
    e = {}
    for lim in (.02, .05, .10):
        best = 0
        for q in np.arange(.01, 1.001, .01):
            if sel(nm, top(nm, q))["released_no"] <= lim: best = q
        e[str(lim)] = round(float(best), 2)
    R["safety_coverage"][nm] = e
# always defer a "no" without a box
k = T["jf_trust"] & ~((~D["m"]) & (D["jf"] < .5)); R["defer_no_box_negatives"] = sel("jf_trust", k)
# ---- subgroups
R["site"] = {}; R["size"] = {}
for r in ("hand", "leg", "hip", "shoulder", "mixed"):
    s = D["region"] == r; e = {"n": int(s.sum()), "pos": int(y[s].sum()), "coverage": float(T["jf_trust"][s].mean())}
    q = T["jf_trust"] & s; e["accuracy_answered"] = float((((D["jf"] >= .5) == y)[q]).mean()); e["released_no"] = float((q & (y == 1) & (D["jf"] < .5)).sum() / max(1, y[s].sum())); e["proposal_rate_pos"] = float(D["m"][s & (y == 1)].mean())
    for a in A: e[a] = dict(auprc=ap(y[s], D[a][s]), sens=float((D[a][s & (y == 1)] >= .5).mean()), spec=float((D[a][s & (y == 0)] < .5).mean()))
    R["site"][r] = e
q1, q2 = np.nanquantile(D["area"], [1/3, 2/3]); R["size_cuts"] = [float(q1), float(q2)]
for nm, s in (("small", D["area"] <= q1), ("medium", (D["area"] > q1) & (D["area"] <= q2)), ("large", D["area"] > q2)):
    e = {"n": int(s.sum()), "proposal_rate": float(D["m"][s].mean()), "released_no": float((T["jf_trust"] & s & (D["jf"] < .5)).sum() / s.sum()), "coverage": float(T["jf_trust"][s].mean())}
    for a in A: e[a] = float((D[a][s] >= .5).mean())
    v = (D["jf"] >= .5).astype(float) - (D["base"] >= .5); e["jf-base"] = [float(v[s].mean()), *ci([v[ix][s[ix]].mean() for ix in B])]
    R["size"][nm] = e
# ---- image-only classifiers fused with the same statistics (5-fold out-of-fold within test: no calibration predictions stored)
lr = json.load(open(IB / "biomedclip_lr.json")); cl = {"BiomedCLIP-LR": np.concatenate([[lr[str(f)][i] for i in D["id"][fo == f]] for f in range(5)]),
      "MobileNetV3": np.concatenate([[json.load(open(IB / f"mobilenet_fold{f}.json"))["p_yes"][i] for i in D["id"][fo == f]] for f in range(5)])}
feats = np.concatenate([detector_feats(f, list(D["id"][fo == f]))[:, :4] for f in range(5)]); R["image_only"] = {}
half = np.array([hash_ % 2 for hash_ in D["cid"]])
for nm, p in list(cl.items()) + [("Base", D["base"])]:
    q = np.zeros(n)
    for f in range(5):
        for h in (0, 1):
            tr = (fo == f) & (half != h); te = (fo == f) & (half == h); q[te] = apply_lr(fit_lr(np.c_[logit(p[tr]), feats[tr]], y[tr]), np.c_[logit(p[te]), feats[te]])
    v = [mean_ap(y, D["jf"], fo, ix) - mean_ap(y, q, fo, ix) for ix in B[:1000]]
    R["image_only"][nm] = dict(alone=mean_ap(y, p, fo), with_statistics=mean_ap(y, q, fo), jf_minus=[mean_ap(y, D["jf"], fo) - mean_ap(y, q, fo), *ci(v)], note="two-fold cross-fitted fusion inside each test fold, components kept together")
# ---- duplicates
dc = json.load(open(OUT.parent / "dup_check.json")); near = np.isin(D["id"], dc["loose"]["fa_images_with_cross_component_neighbour"]); siz = {c: int((D["cid"] == c).sum()) for c in set(D["cid"])}; single = np.array([siz[c] == 1 for c in D["cid"]])
R["duplicates"] = {nm: {"n": int(s.sum()), **{a: mean_ap(y[s], D[a][s], fo[s]) for a in A}} for nm, s in (("all", np.ones(n, bool)), ("singletons", single), ("no loose neighbour", ~near), ("both", single & ~near))}
OUT.write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=None)[:200])
for k in ("folds", "detector_points", "strata", "within", "sens_at_spec", "equivalence", "selective80", "equal_coverage", "safety_coverage", "defer_no_box_negatives", "site", "size", "size_cuts", "image_only", "duplicates"):
    print("==", k)
    v = R[k]
    for a in (v.items() if isinstance(v, dict) else enumerate(v)): print(a[0], json.dumps(a[1], default=str).replace('"', '')[:900])
