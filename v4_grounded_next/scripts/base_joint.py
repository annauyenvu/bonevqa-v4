"""Base (no region module) in the joint training regime: runs/jf_controls/AMENDMENT_2_BASE_JOINT.md.

    $PY -m scripts.base_joint train --arm V4-CF <arguments of scripts.train_joint>
    $PY -m scripts.base_joint eval  <arguments of scripts.eval_arm>
    $PY -m scripts.base_joint parity --fold 0 --limit 120      # sealed Base checkpoint against its stored predictions

With vnext_enabled = false, VNextGroundedModel._encode returns the core of BoneVQAModel, i.e. Base.  The only addition here is the
output key that the evaluation reads (p_final = sigmoid of the fracture logit); no computation of the model changes.
"""
import runpy
import sys

import torch

import vg.model as M

OV = '{"vnext_enabled": false}'
_encode = M.VNextGroundedModel._encode


def encode(self, nb):
    core = _encode(self, nb)
    if not self.cfg["vnext_enabled"]:
        assert not hasattr(self, "local_tokens")
        core["p_local"] = core["p_final"] = core["fracture_prob"] = torch.sigmoid(core["fracture_logit"].float())
    return core


M.VNextGroundedModel._encode = encode


def parity(argv):
    import argparse
    from vg.paths import CANONICAL_Q, V4_REPORT, read_json
    from vg.trainer import FoldData, build_model, evaluate_canonical
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", default="0"); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--proposals-file", required=True)
    a = ap.parse_args(argv); torch.set_num_threads(6)
    model, _ = build_model("V4-CF", a.fold, overrides={"vnext_enabled": False})
    S = torch.load(V4_REPORT / f"fold_{a.fold}/B/LAST.pt", map_location="cpu", weights_only=False)["state"]
    own = model.state_dict(); assert not set(S) - set(own)
    model.load_state_dict(S, strict=False); model.eval()
    _, rows = evaluate_canonical(model, FoldData(a.fold, "insample_v4", a.proposals_file), "test", limit=a.limit)
    ref = {r["image_id"]: r["p_yes"] for r in read_json(V4_REPORT / f"fold_{a.fold}/B/test_predictions.json")["records"] if r["question"] == CANONICAL_Q}
    print("PARITY n", len(rows), "max |dp|", max(abs(r["p_final"] - ref[r["image_id"]]) for r in rows), "with box", sum(r["m"] for r in rows))


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "parity":
        parity(rest)
    else:
        name = {"train": "scripts.train_joint_ctrl", "eval": "scripts.eval_arm"}[mode]
        sys.argv = [name] + (["--overrides", OV] if mode == "train" else []) + rest
        runpy.run_module(name, run_name="__main__")
