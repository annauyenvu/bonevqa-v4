"""Which question templates presuppose the label? Share of fractured images and majority answer per template; diagnosis confusion matrix of JF.
    yolo_pilot/venv/bin/python -I qa_audit.py"""
import re, sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from collections import Counter, defaultdict
from common import *
src = (Path(__file__).resolve().parent / "qa_location.py").read_text(); a = src.index("def fam(q):"); b = src.index("POS = re.compile"); exec(src[a:b])
A = defaultdict(lambda: [0, 0, Counter(), Counter()])
for f in range(5):
    for r in json.load(open(ROOT / f"v4_grounded_next/runs/qa_families/JF_fold{f}.json"))["records"]:
        k = fam(r["question"]); y = int(GT[f][r["image_id"]]["fractured"]); A[k][0] += 1; A[k][1] += y; A[k][2 + y][r["gt"].lower()] += 1
R = {"templates": {k: dict(n=v[0], fractured=v[1] / v[0], top_normal=v[2].most_common(1), top_fractured=v[3].most_common(1)) for k, v in A.items()}}
C = Counter(); J = ROOT / "v4_grounded_next/runs/joint"
for f in range(5):
    for s in ("test", "external"):
        for x in json.load(open(J / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_btxrd_{s}.json"))["rows"]["diagnosis"]: C[(x["gt"], x["pred"])] += 1
R["confusion"] = [[g, p, n / 5] for (g, p), n in sorted(C.items())]
json.dump(R, open(Path(__file__).resolve().parents[1] / "results/qa_audit.json", "w"), indent=1)
for k, v in R["templates"].items(): print(k, v)
