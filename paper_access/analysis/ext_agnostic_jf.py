"""JF on GRAZPEDWRI-DX with class-agnostic proposals (post hoc, review point 7): boxes of either class of the joint detector that pass
their own r = 0.02 level, top three by score; everything else as in ext_jf.py.
    source v4_grounded_next/env.sh; $PY ext_agnostic_jf.py <fold>"""
import json, sys, time
from pathlib import Path
ROOT = Path("/Users/uyen/Downloads/BONEVQA"); sys.path[:0] = [str(ROOT / "v4_grounded_next"), str(ROOT / "refactor_v2")]
import torch
from PIL import Image
from vg.kg import load_kg_arm
f = sys.argv[1]; E = ROOT / "v4_grounded_next/runs/external_grazped"; dst = Path(__file__).resolve().parents[1] / f"results/grazped_jf_agnostic_fold{f}.json"
if dst.exists(): sys.exit()
torch.set_num_threads(3); fz = json.load(open(E / "frozen_artifacts.json"))[f]; model, _, sha = load_kg_arm(fz["jf_tag"], f, "cpu"); assert sha == fz["jf_checkpoint_sha256"]
Y = json.load(open(E / f"yolo_fold{f}.json"))["boxes"]; t0 = fz["tau_proposal_r002"]
t1 = json.load(open(ROOT / f"v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02/btxrd_fold{f}/proposals_btxrd_insample.json"))["thresholds"]["outer"]
P = {i: sorted([b for b in v["0"] if b[4] >= t0] + [b for b in v["1"] if b[4] >= t1], key=lambda b: -b[4])[:3] for i, v in Y.items()}
ids = [i for i in sorted(Y) if P[i]]; out = {}; s = time.time()          # images without a box keep the stored JF prediction
for k in range(0, len(ids), 8):
    c = ids[k:k+8]; ims = [Image.open(ROOT / f"v4_grounded_next/cache/grazped8/{i}.png").convert("RGB") for i in c]
    with torch.no_grad(): z = model.infer({"images": ims, "questions": ["Is there a fracture in this X-ray?"] * len(c), "proposals": [P[i] for i in c], "proposal_source": ["detector_full"] * len(c), "image_ids": [f"x{j}" for j in range(len(c))], "component_ids": None})["p_final"].tolist()
    out.update(zip(c, z))
dst.write_text(json.dumps({"tau0": t0, "tau1": t1, "n_with_box": len(ids), "p": out})); print("agnostic", f, len(ids), round(time.time() - s), flush=True)
