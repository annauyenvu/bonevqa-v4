"""Question families for Base / V4 / JF, the blank and swapped image controls, and a position test: the 158 location questions and
the 450 descriptions of fractured images name the position of the fracture on a 3x3 grid, so region and position are scored apart.
    yolo_pilot/venv/bin/python -I qa_location.py"""
import re, sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from collections import Counter, defaultdict
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/qa_location.json"; Q = ROOT / "v4_grounded_next/runs/qa_families"; C = ROOT / "v4_grounded_next/runs/jf_controls/preds"
RM = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json")); rng = np.random.default_rng(20261223)
norm = lambda s: " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split()); key = lambda r: (r["image_id"], r["question"])
def fam(q):
    l = q.lower()
    for k, v in (("is the ", "Region fractured"), ("multiple fractures", "Multiple fractures"), ("how many", "Fracture count"), ("where is the frac", "Fracture location"), ("abnormality", "Abnormality"), ("describe", "Description"), ("body region", "Body region (open)"), ("x-ray of the", "Body region (closed)"), ("view", "View"), ("more than one scan", "Multiple scans"), ("hardware", "Hardware"), ("type of imaging", "Modality")):
        if k == "is the ": 
            if l.startswith(k) and "fractured" in l: return v
        elif k in l: return v
    return "Fracture presence" if q == CAN else "Other"
POS = re.compile(r"(upper|middle|lower)-(left|center|right)|\bcenter\b")
pos = lambda s: frozenset(m[0] for m in POS.finditer(str(s).lower())); reg = lambda s: frozenset(r for r in ("hand", "leg", "hip", "shoulder") if r in str(s).lower())
def cell(b, W, H):
    x, y = (b[0]+b[2])/2/W, (b[1]+b[3])/2/H; r = ("upper", "middle", "lower")[min(2, int(y*3))]; c = ("left", "center", "right")[min(2, int(x*3))]
    return "center" if (r, c) == ("middle", "center") else f"{r}-{c}"
S = {a: {} for a in ("JF", "V4", "Base", "JF blank", "Base blank", "JF swap", "Base swap", "Blind", "Detector rule")}; REC = {}; LOC = {}
for f in range(5):
    for r in json.load(open(Q / f"JF_fold{f}.json"))["records"]: S["JF"][key(r)] = r["pred"]; REC[key(r)] = (r["gt"], f)
    for r in json.load(open(Q / f"V4_fold{f}.json"))["records"]: S["V4"][key(r)] = r["pred"]
    for r in json.load(open(BDIR / f"fold_{f}/B/test_predictions.json"))["records"]: S["Base"][key(r)] = r["pred"]
    for a, k in (("JF", "blank"), ("B", "blank"), ("JF", "swap"), ("B", "swap")):
        p = C / f"families_{a}_{k}_fold{f}.json"
        if p.exists():
            for r in json.load(open(p))["records"]: S[("JF" if a == "JF" else "Base") + " " + k][key(r)] = r["pred"]
    tr = defaultdict(Counter); tp = defaultdict(Counter)
    for r in json.load(open(RM[str(f)]["roles"]["train"]["path"])):
        k = fam(r["question"]); tr[k][norm(r["answer"])] += 1
        if k in ("Fracture location", "Description") and pos(r["answer"]): tp[k][pos(r["answer"])] += 1
    prop = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["test"]
    for k_, (g, ff) in REC.items():
        if ff != f: continue
        k = fam(k_[1]); S["Blind"][k_] = tr[k].most_common(1)[0][0]
        if k in ("Fracture location", "Description") and pos(g):
            G = GT[f][k_[0]]; bx = prop[k_[0]]; LOC[k_] = dict(gold=pos(g), geo=frozenset(cell(b, *G["size"]) for b in G["boxes"]), prior=tp[k].most_common(1)[0][0],
                det=frozenset(cell(b, *G["size"]) for b in bx), m=bool(bx), hit=any(iou(b, q) >= .3 for b in bx for q in G["boxes"]))
K = sorted(REC); F = np.array([fam(k[1]) for k in K]); im = np.array([k[0] for k in K]); u, inv = np.unique(im, return_inverse=True); byc = [np.where(inv == j)[0] for j in range(len(u))]
B = [np.concatenate([byc[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(1000)]  # one question-level bootstrap for qa_location.py, revision_v9.py and revision_v9_rules.py: same seed, order and number of resamples
cor = {a: np.array([norm(P[k]) == norm(REC[k][0]) for k in K], float) for a, P in S.items() if len(P) == len(K)}; R = {"n": len(K), "arms": list(cor), "families": {}, "position": {}}
G3 = {"presence-dependent": ("Fracture presence", "Fracture count", "Abnormality", "Description"), "location-dependent": ("Region fractured", "Fracture location"), "not about fracture": ("Body region (open)", "Body region (closed)", "View", "Multiple scans"), "Content: Anatomy": ("Body region (closed)", "Body region (open)", "Fracture location"), "Content: Morphology": ("Multiple fractures", "Fracture count"), "Content: Pathology": ("Fracture presence", "Region fractured", "Abnormality"),
      "Content: Extended": ("Hardware", "View", "Multiple scans", "Modality", "Description"), "Level: General": ("Fracture presence", "Abnormality"), "Level: Specific": ("Region fractured",), "Level: Details": ("Multiple fractures", "Fracture count", "Fracture location"),
      "Level: Extended": ("Body region (closed)", "Body region (open)", "Hardware", "View", "Multiple scans", "Modality", "Description"), "All questions": tuple(set(F))}
for nm, fs in [(k, (k,)) for k in sorted(set(F))] + list(G3.items()):
    s = np.isin(F, fs); e = {"n": int(s.sum()), **{a: float(c[s].mean()) for a, c in cor.items()}}
    for a, b in (("JF", "Base"), ("JF", "Blind")): d = cor[a] - cor[b]; e[f"{a}-{b}"] = [float(d[s].mean()), *ci([d[ix][s[ix]].mean() for ix in B])]
    R["families"][nm] = e
L = sorted(LOC); print("rule check: gold == grid cell of boxes", np.mean([LOC[k]["gold"] == LOC[k]["geo"] for k in L]), len(L))
ok = {a: np.array([pos(P[k]) == LOC[k]["gold"] for k in L], float) for a, P in S.items() if a in cor and a != "Blind"}; ok["Prior"] = np.array([LOC[k]["prior"] == LOC[k]["gold"] for k in L], float)
ok["Detector rule"] = np.array([(LOC[k]["det"] or LOC[k]["prior"]) == LOC[k]["gold"] for k in L], float); rg = {a: np.array([reg(P[k]) == reg(REC[k][0]) for k in L], float) for a, P in S.items() if a in cor and a != "Blind"}
fr = {a: np.array([bool(pos(P[k])) for k in L], float) for a, P in S.items() if a in cor and a != "Blind"}
off = np.array([LOC[k]["gold"] != frozenset(["center"]) for k in L]); hit = np.array([LOC[k]["hit"] for k in L]); lq = np.array([fam(k[1]) == "Fracture location" for k in L]); li = np.array([k[0] for k in L]); lu, linv = np.unique(li, return_inverse=True); lb = [np.where(linv == j)[0] for j in range(len(lu))]
LB = [np.concatenate([lb[j] for j in rng.integers(0, len(lu), len(lu))]) for _ in range(1000)]
for nm, s in (("all", np.ones(len(L), bool)), ("location questions", lq), ("descriptions", ~lq), ("centre", ~off), ("off centre", off), ("correct box", hit), ("correct box, off centre", hit & off), ("no correct box", ~hit)):
    e = {"n": int(s.sum()), "position": {a: float(v[s].mean()) for a, v in ok.items()}, "region": {a: float(v[s].mean()) for a, v in rg.items()}, "states a position": {a: float(v[s].mean()) for a, v in fr.items()}}
    for a, b in (("JF", "Base"), ("JF", "Prior"), ("JF", "Detector rule")): d = ok[a] - ok[b]; e[f"{a}-{b}"] = [float(d[s].mean()), *ci([d[ix][s[ix]].mean() for ix in LB])]
    R["position"][nm] = e
R["position_counts"] = {"gold": Counter(" + ".join(sorted(LOC[k]["gold"])) for k in L).most_common(12), "JF": Counter(" + ".join(sorted(pos(S["JF"][k]))) or "none stated" for k in L).most_common(12)}
OUT.write_text(json.dumps(R, indent=1))
for k in ("families", "position"): 
    for a, b in R[k].items(): print(a, json.dumps(b).replace('"', ''))
print(R["position_counts"])
