"""Figures of v9: threshold (main text) and regime panel (supplement). Style of figs_v6.py.
Figures of the manuscript; numbers come from results/*.json and the stored predictions.  yolo_pilot/venv/bin/python -I analysis/figs.py [concept evidence mech cases]
Palette: slots 1-3 of the validated categorical palette, neutral grey for references; identity is never carried by color alone."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
PAPER = Path(__file__).resolve().parents[1]; OUT = PAPER / "figures"; OUT.mkdir(exist_ok=True); RES = PAPER / "results"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTE, GRID, S1, S2, S3, GREY = "#1f2933", "#6b7280", "#e5e7eb", "#2a78d6", "#eb6834", "#1baf7a", "#8a929e"

def fig_threshold():
    R = json.load(open(RES / "revision_v9_threshold.json")); F0 = YA / "fold_0"; q = lambda n: json.load(open(F0 / f"{n}_test.json"))["metrics"]["auprc"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.24)); K = [("placebo", "Moved off the fracture"), ("swap_any", "Crops of other images"), ("constant", "Constant token")]
    for i, (k, l) in enumerate(K[::-1]):
        for t, d, mk, col in (("0.02", .17, "o", S1), ("0.284", -.17, "s", S2)):
            e = R[t][k]; a.plot(e["ci95"], [i + d] * 2, color=col, lw=1.5, zorder=2); a.plot(e["folds"], [i + d] * 5, "o" if mk == "o" else "s", ms=2.6, mfc="white", mec=col, mew=.7, zorder=3); a.plot(e["diff"], i + d, mk, ms=5.2, color=col, mec="white", mew=.5, zorder=4, label=f"r = {t}" if i == 0 else None)
    a.axvspan(-.02, .02, color="#eef0f3", zorder=0, lw=0); a.axvline(0, color=MUTE, lw=.6, zorder=1); a.set_yticks(range(3), [l for _, l in K[::-1]], fontsize=7.4); a.set_ylim(-.55, 2.95); a.tick_params(axis="x", labelsize=7); a.grid(axis="x", color=GRID, lw=.5, zorder=0); a.set_xlabel("ΔAUPRC against own regions (shaded: ±0.02)", fontsize=7.4); a.set_title("(a) Two thresholds, five folds", fontsize=8.4, loc="left"); a.legend(frameon=False, fontsize=6.9, loc="upper left", ncol=2, columnspacing=1, handletextpad=.3)
    N = [("r = 0.02", "D2_sweep_r0.02"), ("r = 0.15", "D2_sweep_r0.15"), ("r = 0.284", "D2_v4cf_yolojoint"), ("no\nthreshold", "D2_sweep_rmax")]
    for lab, suf, col, mk in (("Own boxes", "", S1, "o"), ("Moved off the fracture", "_placebo", S2, "s"), ("Moved onto the fracture", "_oracleloc", S3, "^")): b.plot(range(4), [q(n + suf) for _, n in N], color=col, marker=mk, ms=4.5, lw=1.4, label=lab, zorder=3)
    b.set_xticks(range(4), [l for l, _ in N], fontsize=7.2); b.tick_params(axis="y", labelsize=7); b.set_ylim(.69, .90); b.set_ylabel("Fracture AUPRC", fontsize=7.4); b.grid(axis="y", color=GRID, lw=.5, zorder=0); b.legend(frameon=False, fontsize=6.8, loc="upper right"); b.set_title("(b) Four thresholds, fold 0 only", fontsize=8.4, loc="left")
    fig.savefig(OUT / "fig7_threshold.png", dpi=300, bbox_inches="tight"); plt.close(fig)

def fig_regime_a():
    F0 = YA / "fold_0"; q = lambda n: json.load(open(F0 / f"{n}_test.json"))["metrics"]["auprc"]; fac = json.load(open(ROOT / "paper_jf/results/regime_factorial_fold0.json"))["arms"]
    fig, a = plt.subplots(figsize=(4.2, 2.45)); x = np.arange(3); w = .27
    for k, (lab, keys) in enumerate({"Swap at inference": ["A", "E", "E2"], "Retrained, in-sample proposals": ["A", "C", "C2"], "Retrained, cross-fitted proposals": ["B", "D", "D2"]}.items()):
        v = [fac[c]["auprc"] for c in keys]; a.plot(x + (k - 1) * w, v, ls="none", marker="os^"[k], ms=6, color=[S1, S2, S3][k], label=lab, zorder=3)
        for xi, vi in zip(x + (k - 1) * w, v): a.text(xi, vi + .0045, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.4, color=INK)
    for xi in x: a.axvspan(xi - .43, xi + .43, color="#f3f4f6", zorder=0, lw=0)
    a.set_xticks(x, ["Faster R-CNN", "YOLOv8,\nFracAtlas only", "YOLOv8,\njoint"], fontsize=7.8); a.set_xlim(-.5, 2.5); a.set_ylim(.72, .845); a.set_ylabel("Fracture AUPRC (fold 0 test)", fontsize=7.8); a.tick_params(axis="y", labelsize=7.3); a.grid(axis="y", color=GRID, lw=.5, zorder=0); a.legend(frameon=False, fontsize=6.8, loc="upper left"); a.set_title("Detector and training regime (r = 0.284)", fontsize=8.4, loc="left")
    fig.savefig(OUT / "fig3_regime_a.png", dpi=300, bbox_inches="tight"); plt.close(fig)

for k in sys.argv[1:] or ["threshold", "regime_a"]: {"threshold": fig_threshold, "regime_a": fig_regime_a}[k]()
