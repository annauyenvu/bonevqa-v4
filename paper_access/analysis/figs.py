"""Figures of the manuscript; numbers come from results/*.json and the stored predictions.  yolo_pilot/venv/bin/python -I analysis/figs.py [concept evidence mech cases]
Palette: slots 1-3 of the validated categorical palette, neutral grey for references; identity is never carried by color alone."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
PAPER = Path(__file__).resolve().parents[1]; OUT = PAPER / "figures"; OUT.mkdir(exist_ok=True); RES = PAPER / "results"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTE, GRID, S1, S2, S3, GREY = "#1f2933", "#6b7280", "#e5e7eb", "#2a78d6", "#eb6834", "#1baf7a", "#8a929e"

def fig_concept():
    fig, ax = plt.subplots(figsize=(7.6, 3.5)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    def box(x, y, w, h, t, fc="#ffffff", ec=INK, fs=5.9, bold=False, ls="-", lw=.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)); ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal", linespacing=1.3, zorder=3)
    def arr(p, q, c=INK, ls="-"): ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", mutation_scale=7, color=c, lw=.9, ls=ls, shrinkA=0, shrinkB=0), zorder=4)
    def ln(*pts, c=INK): ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=.9, zorder=1)
    box(.005, .60, .10, .20, "Radiograph\nI", "#f3f4f6", bold=True); box(.005, .30, .10, .14, "Question\nQ", "#f3f4f6", bold=True); box(.145, .50, .105, .16, "Detector\nboxes,\nscores", "#f3f4f6")
    box(.305, .76, .215, .15, "Global visual evidence G\ntokens of the whole image", "#e6effa", S1); box(.305, .51, .215, .15, "Local visual evidence L\npixels inside the boxes", "#e3f5ee", S3); box(.305, .26, .215, .15, "Detector evidence S\npresence, count, scores", "#fdeae2", S2)
    box(.575, .47, .115, .23, "Answering\nmodel", "#f3f4f6", bold=True); box(.575, .26, .115, .13, "Answer A,\nconfidence C", "#ffffff")
    ln((.105, .70), (.125, .70)); ln((.125, .835), (.125, .58)); arr((.125, .835), (.305, .835)); arr((.125, .58), (.145, .58)); ln((.25, .58), (.277, .58)); arr((.277, .585), (.305, .585)); ln((.277, .585), (.277, .335)); arr((.277, .335), (.305, .335))
    ln((.52, .835), (.632, .835)); arr((.632, .835), (.632, .70)); arr((.52, .585), (.575, .585), S3); ln((.52, .335), (.547, .335), (.547, .52), c=S2); arr((.547, .52), (.575, .52), S2); arr((.632, .47), (.632, .39))
    ln((.055, .30), (.055, .18), (.72, .18), (.72, .585)); arr((.72, .585), (.69, .585))
    ax.text(.412, .46, "every crop also reveals\nthat a box exists", ha="center", va="center", fontsize=5.9, color=MUTE, style="italic")
    box(.005, .02, .71, .09, "Offline only: lesion annotations (detector training, leakage audit, oracle and placebo boxes, scoring)", "#ffffff", MUTE, 5.3, ls="--")
    ax.text(.868, .945, "Three situations", ha="center", fontsize=8.0, weight="bold", color=INK)
    for k, (h, a, b) in enumerate((("1  Detector is right", "L: fracture visible   S: box", "both lead to “yes”"), ("2  Detector is wrong", "L: normal bone   S: box", "pixels say “no”, signal says “yes”"), ("3  Detector misses", "L: none   S: no box", "only G can still find the fracture"))):
        y = .68 - k * .265; ax.add_patch(FancyBboxPatch((.745, y), .25, .225, boxstyle="round,pad=0,rounding_size=0.012", fc="#fafafa", ec=MUTE, lw=.7)); ax.text(.757, y + .172, h, fontsize=7.3, weight="bold", color=INK, va="center"); ax.text(.757, y + .108, a, fontsize=6.2, color=INK, va="center"); ax.text(.757, y + .048, b, fontsize=6.0, color=INK, va="center", style="italic")
    fig.savefig(OUT / "fig1_concept.png", dpi=300, bbox_inches="tight"); plt.close(fig)

def fig_evidence():
    D, _ = load_all(); G = json.load(open(ROOT / "paper_jf/results/pack1.json"))["arms"]; f = D["fold"]; pf = lambda p: [ap(D["y"][f == k], p[f == k]) for k in range(5)]
    P = []
    for k in range(5):
        ids = list(D["id"][f == k]); bf = base_probs(k, "calibration") | base_probs(k, "model_val"); yf = {i: int(GT[k][i]["fractured"]) for i in bf}; bt = {i: v for i, v in zip(ids, D["base"][f == k])}; P.append(base_stats(k, bt, bf, yf, ids, cols=(0,))[0])
    ST = json.load(open(RES / "stats_same_boxes.json"))["models"]["stau"]["folds"]
    rows = [("Base", "whole image", pf(D["base"]), GREY), ("Detector only", "top box score", pf(D["yolo"]), S2), ("Base + presence", "one number from the detector", [ap(D["y"][f == k], P[k]) for k in range(5)], S2), ("Base + S$_τ$", "scores of the same boxes", ST, S2), ("Base + S", "scores of all boxes", pf(D["stats"]), S2), ("BoneVQA", "region crops", pf(D["jf"]), S1), ("BoneVQA, seed 43", "region crops", pf(D["jf43"]), S1)]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    for i, (a, b, v, c) in enumerate(rows[::-1]):
        m = np.mean(v); ax.plot([min(v), max(v)], [i] * 2, color=c, lw=1.2, zorder=1); ax.plot(v, [i] * 5, "o", ms=3, mfc="white", mec=c, mew=.8, zorder=2); ax.plot(m, i, "D", ms=6, color=c, mec="white", mew=.6, zorder=3); ax.text(.905, i, f"{m:.3f}", va="center", fontsize=8.0, color=INK)
        ax.text(.652, i + .13, a, ha="right", va="center", fontsize=7.5, color=INK); ax.text(.652, i - .23, b, ha="right", va="center", fontsize=6.4, color=MUTE)
    ax.set_yticks([]); ax.set_xlim(.66, .935); ax.set_ylim(-.6, 6.6); ax.set_xlabel("Fracture AUPRC (diamond: mean; circles: folds)", fontsize=7.4); ax.tick_params(labelsize=7.3); ax.grid(axis="x", color=GRID, lw=.5, zorder=0); ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig4_evidence.png", dpi=300, bbox_inches="tight"); plt.close(fig); print([(r[0], round(float(np.mean(r[2])), 4)) for r in rows])

def fig_gain():
    R = json.load(open(RES / "claims.json")); K = [("jf-base", "BoneVQA − Base", "all of the regions"), ("jf43-base", "Seed 43 − Base", "second training seed"), ("jf-yolo", "BoneVQA − detector alone", "whole-image path"), ("jf-v4", "BoneVQA − initial version", "all development steps"), ("swap-v4", "Swap − initial version", "new detector, no retraining"), ("retr-v4", "Retrained − initial version", "new detector, retrained"), ("retr-swap", "Retrained − swap", "adaptation, same boxes at test"), ("jf-J", "r = 0.02 − r = 0.284", "proposal threshold")]
    fig, ax = plt.subplots(figsize=(3.5, 3.0)); n = len(K); fm = lambda v: f"{v:+.3f}".replace("-", "−")
    for i, (k, a, b) in enumerate(K):
        yy = n - 1 - i; e = R[k]; col = S1 if i < 4 else S2; ax.plot(e["ci95"], [yy] * 2, color=col, lw=1.4, zorder=2); ax.plot(e["diff"], yy, "o" if i < 4 else "s", ms=4.2, color=col, mec="white", mew=.5, zorder=3)
        ax.text(-.018, yy + .14, a, ha="right", va="center", fontsize=7.3, color=INK); ax.text(-.018, yy - .24, b, ha="right", va="center", fontsize=6.4, color=MUTE); ax.text(.150, yy, f"{fm(e['diff'])}  {sum(x > 0 for x in e['folds'])}/5", va="center", fontsize=7.1, color=INK)
    ax.axvline(0, color=MUTE, lw=.7, zorder=1); ax.axhline(3.5, color=GRID, lw=.8); ax.text(.150, n - .42, "mean  folds > 0", fontsize=6.4, color=MUTE, va="center"); ax.set_yticks([]); ax.set_xlim(-.015, .148); ax.set_ylim(-.6, n - .3); ax.set_xticks([0, .05, .1]); ax.set_xlabel("Difference in fracture AUPRC (95% interval)", fontsize=7.4); ax.tick_params(labelsize=7.3); ax.grid(axis="x", color=GRID, lw=.5, zorder=0); ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "fig3_gain.png", dpi=300, bbox_inches="tight"); plt.close(fig)

def fig_mech():
    C = json.load(open(RES / "content_controls.json")); S = json.load(open(RES / "strata_reliability.json"))["strata"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.7), gridspec_kw=dict(width_ratios=[1.0, .85, 1.5], wspace=.38))
    K = [("constant", "Constant token"), ("grey", "Grey crop"), ("swap_any", "Crops of other images"), ("swap_fp", "Crops of false boxes"), ("swap_tp", "Crops with a fracture"), ("placebo", "Moved off the fracture"), ("oracleloc", "Moved onto the fracture"), ("removed", "Region removed")]
    for i, (k, l) in enumerate(K[::-1]):
        for s, d, mk, col in ((42, .14, "o", S1), (43, -.14, "s", S2)):
            if f"seed{s}" in C: e = C[f"seed{s}"]["auprc"][k]; a.plot(e["ci95"], [i + d] * 2, color=col, lw=1.1); a.plot(e["diff"], i + d, mk, ms=3, color=col, label=f"seed {s}" if i == 0 else None)
    a.axvspan(-.02, .02, color="#eef0f3", zorder=0, lw=0); a.axvline(0, color=MUTE, lw=.6); a.set_yticks(range(8), [l for _, l in K[::-1]], fontsize=6.8); a.tick_params(axis="x", labelsize=6.7); a.set_xlabel("ΔAUPRC against BoneVQA (shaded: ±0.02)", fontsize=7.2); a.set_title("(a) Changing the region content", fontsize=8.2, loc="left"); a.legend(frameon=False, fontsize=6.6, loc="upper left"); a.grid(axis="x", color=GRID, lw=.5, zorder=0)
    A = C["seed42"]["added"]; x = np.arange(3); lab = ["none", "real\ncrop", "constant\ntoken"]
    for nm, d, col, h in (("normal", -.19, S2, ""), ("fractured", .19, S1, "///")):
        v = [A[nm][k]["yes"] * 100 for k in ("real", "added", "added_constant")]; b.bar(x + d, v, .35, color=col, hatch=h, edgecolor="white", lw=.5, label=nm, zorder=2)
        for xi, vi in zip(x + d, v): b.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=6.6, color=INK)
    b.set_xticks(x, lab, fontsize=6.6); b.set_xlabel("Content of the added box", fontsize=7.1); b.set_ylim(0, 125); b.set_yticks([0, 50, 100]); b.tick_params(axis="y", labelsize=6.7); b.set_ylabel("Answers “yes” (%)", fontsize=7.2); b.set_title("(b) Adding a box", fontsize=8.2, loc="left"); b.legend(frameon=False, fontsize=6.6, loc="upper left", ncol=2, columnspacing=.8, handlelength=1.2)
    L = [("correct", "correct\nbox"), ("off", "box\noff target"), ("missed", "no box\n(miss)"), ("false", "false\nbox"), ("clean", "no\nbox")]; x = np.arange(5)
    for j, (k, l, col, h) in enumerate((("base", "Base", GREY, ""), ("stats", "Base + S", S2, "///"), ("jf", "BoneVQA", S1, ""))):
        v = [S[s][k] for s, _ in L]; c.bar(x + (j - 1) * .27, [q[0] * 100 for q in v], .25, color=col, hatch=h, edgecolor="white", lw=.5, label=l, zorder=2)
        c.errorbar(x + (j - 1) * .27, [q[0] * 100 for q in v], yerr=[[max(0, q[0] - q[1]) * 100 for q in v], [max(0, q[2] - q[0]) * 100 for q in v]], fmt="none", ecolor=INK, elinewidth=.6, zorder=3)
    c.set_xticks(x, [f"{l}\n(n={S[s]['n']:,})" for s, l in L], fontsize=6.6); c.text(1, -39, "Fractured images", ha="center", fontsize=7.1, color=INK); c.text(3.5, -39, "Normal images", ha="center", fontsize=7.1, color=INK); c.set_ylim(0, 125); c.set_yticks([0, 50, 100]); c.tick_params(axis="y", labelsize=6.7); c.set_ylabel("Correct answers (%)", fontsize=7.2); c.set_title("(c) When the detector is right, wrong or silent", fontsize=8.2, loc="left"); c.legend(frameon=False, fontsize=6.6, ncol=3, loc="upper left", columnspacing=.9, handlelength=1.2)
    fig.savefig(OUT / "fig5_mechanism.png", dpi=300, bbox_inches="tight"); plt.close(fig)

def fig_cases():
    from PIL import Image
    D, _ = load_all(); Q = {}
    for k in range(5):
        for r in json.load(open(ROOT / f"v4_grounded_next/runs/qa_families/JF_fold{k}.json"))["records"]:
            if r["question"].lower().startswith(("describe", "where is the frac")): Q.setdefault(r["image_id"], []).append((r["question"], r["gt"], r["pred"]))
    rng = np.random.default_rng(11); ix = np.arange(len(D["y"])); pick = []
    limb = np.isin(D["region"], ["hand", "leg"])
    def choose(m): return int(rng.choice(ix[m & limb]))           # drawn at random among the images that meet the stated condition
    pick.append(("Detector right", choose((D["state"] == "correct") & (D["jf"] >= .5) & (D["base"] < .5) & (D["hw"] == 0))))
    pick.append(("Detector wrong", choose((D["state"] == "false") & (D["jf"] >= .5) & (D["base"] < .5) & (D["hw"] == 0))))
    pick.append(("Detector silent", choose((D["state"] == "missed") & (D["jf"] < .5) & (D["base"] >= .5) & (D["hw"] == 0))))
    off = np.array([D["state"][i] == "correct" and D["hw"][i] == 0 and any("center" not in g.replace("-center", "") and "center" in p and "left" not in p and "right" not in p and "upper" not in p and "lower" not in p for _, g, p in Q.get(D["id"][i], [])) for i in ix]); pick.append(("Position not used", choose(off)))
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.75))
    for ax, (t, i), l in zip(axes, pick, "abcd"):
        iid, k = D["id"][i], int(D["fold"][i]); im = Image.open(ROOT / f"yolo_pilot/datasets/fa_fold{k}/images/test/{iid}.jpg").convert("L"); ax.imshow(im, cmap="gray")
        for g in GT[k][iid]["boxes"]: ax.add_patch(Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1], fill=False, ec="#22c55e", lw=1.2, ls="--"))
        for q in json.load(open(SW / f"fold_{k}/proposals_fold{k}.json"))["test"][iid]: ax.add_patch(Rectangle((q[0], q[1]), q[2]-q[0], q[3]-q[1], fill=False, ec="#ef4444", lw=1.2))
        ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_title(f"({l}) {t}", fontsize=8.0, loc="left", color=INK, weight="bold")
        tx = f"Truth: {'fracture' if D['y'][i] else 'no fracture'}\nBase p = {D['base'][i]:.2f};  Base + S p = {D['stats'][i]:.2f}\nBoneVQA p = {D['jf'][i]:.2f}"
        if l == "d": q = [z for z in Q[iid] if "center" in z[2]][0]; import textwrap; tx = "\n".join(textwrap.wrap("Reference: " + q[1], 38) + textwrap.wrap("BoneVQA: " + q[2], 38)); 
        ax.text(0, -.04, tx, transform=ax.transAxes, fontsize=6.5, va="top", color=INK, linespacing=1.35); print(l, iid, k, tx.replace("\n", " | "))
    fig.subplots_adjust(wspace=.08); fig.savefig(OUT / "fig6_cases.png", dpi=250, bbox_inches="tight"); plt.close(fig)

def fig_regime():
    F0 = YA / "fold_0"; q = lambda n: json.load(open(F0 / f"{n}_test.json"))["metrics"]["auprc"]; fac = json.load(open(ROOT / "paper_jf/results/regime_factorial_fold0.json"))["arms"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.25)); x = np.arange(3); w = .27
    for k, (lab, keys) in enumerate({"Swap at inference": ["A", "E", "E2"], "Retrained, in-sample proposals": ["A", "C", "C2"], "Retrained, cross-fitted proposals": ["B", "D", "D2"]}.items()):
        v = [fac[c]["auprc"] for c in keys]; a.plot(x + (k - 1) * w, v, ls="none", marker="os^"[k], ms=6, color=[S1, S2, S3][k], label=lab, zorder=3)
        for xi, vi in zip(x + (k - 1) * w, v): a.text(xi, vi + .0045, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.4, color=INK)
    for xi in x: a.axvspan(xi - .43, xi + .43, color="#f3f4f6", zorder=0, lw=0)
    a.set_xticks(x, ["Faster R-CNN", "YOLOv8,\nFracAtlas only", "YOLOv8,\njoint"], fontsize=7.8); a.set_xlim(-.5, 2.5); a.set_ylim(.72, .845); a.set_ylabel("Fracture AUPRC (fold 0 test)", fontsize=7.8); a.tick_params(axis="y", labelsize=7.3); a.grid(axis="y", color=GRID, lw=.5, zorder=0); a.legend(frameon=False, fontsize=6.8, loc="upper left"); a.set_title("(a) Detector and training regime (r = 0.284)", fontsize=8.4, loc="left")
    N = [("r = 0.02", "D2_sweep_r0.02"), ("r = 0.15", "D2_sweep_r0.15"), ("r = 0.284", "D2_v4cf_yolojoint"), ("no\nthreshold", "D2_sweep_rmax")]
    for lab, suf, col, mk in (("Own boxes", "", S1, "o"), ("Placebo boxes", "_placebo", S2, "s"), ("Oracle boxes", "_oracleloc", S3, "^")): b.plot(range(4), [q(n + suf) for _, n in N], color=col, marker=mk, ms=4.5, lw=1.4, label=lab, zorder=3)
    b.set_xticks(range(4), [l for l, _ in N], fontsize=7.8); b.tick_params(axis="y", labelsize=7.3); b.set_ylim(.69, .88); b.set_ylabel("Fracture AUPRC (fold 0 test)", fontsize=7.8); b.grid(axis="y", color=GRID, lw=.5, zorder=0); b.legend(frameon=False, fontsize=6.8, loc="upper right"); b.set_title("(b) Proposal threshold (joint, cross-fitted, retrained)", fontsize=8.4, loc="left")
    fig.savefig(OUT / "fig3_regime.png", dpi=300, bbox_inches="tight"); plt.close(fig)

for k in sys.argv[1:] or ["concept", "regime", "evidence", "mech", "cases"]: {"concept": fig_concept, "regime": fig_regime, "evidence": fig_evidence, "gain": fig_gain, "mech": fig_mech, "cases": fig_cases}[k]()
