"""External evaluation, step 2 (sealed V4 interpreter): JF on GRAZPEDWRI-DX with the frozen detector boxes.

    source v4_grounded_next/env.sh
    $PY <this file> run <fold>   |   $PY <this file> parity

Run without -I: the sealed environment needs the PYTHONPATH set by env.sh (open_clip).

Proposals: top-3 class-0 boxes with score >= tau(0.02) of the fold (frozen_artifacts.json), canonical question.
Trust signal: top class-0 score among boxes >= tau(0.284), as in the trust-layer fit.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
sys.path[:0] = [str(ROOT / "v4_grounded_next"), str(ROOT / "refactor_v2")]
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from vg.kg import load_kg_arm  # noqa: E402
from vg.paths import CANONICAL_Q  # noqa: E402

OUT = ROOT / "v4_grounded_next/runs/external_grazped"
CACHE = ROOT / "v4_grounded_next/cache/grazped8"
FROZEN = json.load(open(OUT / "frozen_artifacts.json"))


def top(boxes, tau, k=None):
    b = [x for x in boxes if x[4] >= tau]
    return b[:k] if k else b


def infer(model, images, props):
    batch = {"images": images, "questions": [CANONICAL_Q] * len(images), "proposals": props,
             "proposal_source": ["detector_full"] * len(images), "image_ids": [f"x{i}" for i in range(len(images))],
             "component_ids": None}
    with torch.no_grad():
        return [float(v) for v in model.infer(batch)["p_final"]]


def run(fold):
    dest = OUT / f"jf_fold{fold}.json"
    if dest.exists():
        return
    torch.set_num_threads(6)
    fz = FROZEN[str(fold)]
    model, info, sha = load_kg_arm(fz["jf_tag"], str(fold), "cpu")
    assert sha == fz["jf_checkpoint_sha256"], "checkpoint changed since the protocol was locked"
    Y = json.load(open(OUT / f"yolo_fold{fold}.json"))["boxes"]
    ids = sorted(Y); rows = {}; t0 = time.time()
    for off in range(0, len(ids), 8):
        b = ids[off:off + 8]
        ims = [ImageOps.exif_transpose(Image.open(CACHE / f"{i}.png")).convert("RGB") for i in b]
        props = [top(Y[i]["0"], fz["tau_proposal_r002"], 3) for i in b]
        for i, p, pr in zip(b, infer(model, ims, props), props):
            c0 = Y[i]["0"]
            rows[i] = {"p": p, "m": bool(pr), "n": len(pr), "s_max_raw": c0[0][4] if c0 else 0.0,
                       "s_trust": max([x[4] for x in top(c0, fz["tau_trust_signal_r0284"], 3)], default=0.0)}
        if off % 200 == 0:
            print(fold, off, round(time.time() - t0), flush=True)
    dest.write_text(json.dumps({"fold": str(fold), "checkpoint_sha256": sha, "seconds": time.time() - t0, "rows": rows}))


def parity():
    """Fold 0 FracAtlas test, first 80 canonical images: stored proposals + this inference path vs stored p_final."""
    from vg.trainer import FoldData
    fz = FROZEN["0"]
    model, info, sha = load_kg_arm(fz["jf_tag"], "0", "cpu")
    stored = {r["image_id"]: r["p_final"] for r in json.load(open(ROOT / "v4_grounded_next/runs/yolo_ablation/fold_0/JF_v4cf_yolojoint_btxrd_r0.02_test.json"))["rows"]}
    data = FoldData("0", "insample_v4", str(ROOT / "v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02/fold_0/proposals_fold0.json"))
    idx = data.canonical_indices("test")[:80]; d = []
    for off in range(0, len(idx), 8):
        recs, ims, b = data.eval_batch("test", idx[off:off + 8])
        # same images re-read the way the external run reads them (8-bit grey PNG round trip is not applied here: JPEG source)
        ps = infer(model, ims, b["proposals"])
        d += [abs(p - stored[r["image_id"]]) for p, r in zip(ps, recs)]
    print("parity: n", len(d), "max |dp|", max(d), "mean |dp|", sum(d) / len(d))


if __name__ == "__main__":
    parity() if sys.argv[1] == "parity" else run(sys.argv[2])
