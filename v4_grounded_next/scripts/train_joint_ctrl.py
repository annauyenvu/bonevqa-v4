"""Retrained controls of the JF regime (runs/jf_controls/PROTOCOL.md): scripts.train_joint with model overrides.

    source v4_grounded_next/env.sh
    $PY -m scripts.train_joint_ctrl --overrides '{"vg_token_mode": "flag"}' <arguments of scripts.train_joint>

The overrides reach vg.trainer.build_model and are written to started.json (where load_arm reads them); nothing else changes.
"""
import argparse
import json

import scripts.train_joint as T

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--overrides", default="{}")
own, rest = ap.parse_known_args()
OV = json.loads(own.overrides)
_build, _dump = T.build_model, T.dump_json
T.build_model = lambda arm, fold, device="cpu": _build(arm, fold, device=device, overrides=OV)


def dump(path, obj, **k):
    if isinstance(obj, dict) and "overrides" in obj:
        obj = {**obj, "overrides": OV}
    return _dump(path, obj, **k)


T.dump_json = dump
p = argparse.ArgumentParser()
p.add_argument("--arm", required=True); p.add_argument("--tag", required=True); p.add_argument("--fold", default="0")
p.add_argument("--seed", type=int, default=42); p.add_argument("--device", default="cpu"); p.add_argument("--threads", type=int, default=6)
p.add_argument("--proposals-file", required=True); p.add_argument("--btxrd-vqa", required=True); p.add_argument("--btxrd-proposals", required=True)
p.add_argument("--btxrd-train-key", default="train_insample_audit_only"); p.add_argument("--max-updates", type=int, default=None)
p.add_argument("--eval-limit", type=int, default=None); p.add_argument("--no-save", action="store_true")
T.main(p.parse_args(rest))
