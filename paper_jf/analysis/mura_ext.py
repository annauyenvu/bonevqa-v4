"""Second external check on MURA v1.1 valid (post hoc, protocol v2 in v4_grounded_next/runs/external_mura/PROTOCOL.md,
locked 2026-12-07 before any prediction): specificity on normal studies and a label-shift stress test of the
confidence layer. Metrics: mura_analyze.py.

    yolo_pilot/venv/bin/python -I mura_ext.py freeze        # hashes of every frozen file -> frozen_artifacts.json
    yolo_pilot/venv/bin/python -I mura_ext.py prep          # cohort.json + 8-bit grey PNG cache
    yolo_pilot/venv/bin/python -I mura_ext.py yolo <fold>   # all YOLOv8 boxes of the fold's main detector
    source v4_grounded_next/env.sh; $PY mura_ext.py jf <fold>                 # JF (sealed V4 interpreter, no -I)
    source v4_grounded_next/env.sh; $PY mura_ext.py refv2 <fold> <B|V4>      # Base / V4 of the earlier study (cwd BONEVQA)

The JF, YOLOv8 and Base/V4 calls are the GRAZPEDWRI-DX ones (ext_yolo.py, ext_jf.py,
refactor_v2/experiments/access_external_v1.py); only the image list and the output folder change.
"""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
MURA = ROOT / "MURA-v1.1"
OUT = ROOT / "v4_grounded_next/runs/external_mura"
CACHE = ROOT / "v4_grounded_next/cache/mura8"
GZF = ROOT / "v4_grounded_next/runs/external_grazped/frozen_artifacts.json"
SEALED = ROOT / "refactor_v2/reports/local_noaux_refinement_v1"
CAN = "Is there a fracture in this X-ray?"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "yolo_pilot/.ultralytics"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cohort():
    return json.load(open(OUT / "cohort.json"))


def freeze():
    dest = OUT / "frozen_artifacts.json"
    if dest.exists():
        return
    gz = json.load(open(GZF)); fz = {}
    for f in "01234":
        d = dict(gz[f])
        for k, path in (("jf_checkpoint_sha256", None), ("detector_sha256", ROOT / d["detector"]), ("trust_sha256", ROOT / d["trust_file"])):
            if path is not None:
                assert sha(path) == d[k], (f, k)
        rec = json.load(open(SEALED / f"fold_{f}/detector/receipt.json"))
        d.update(base_checkpoint=str(SEALED / f"fold_{f}/B/LAST.pt"), base_sha256=sha(SEALED / f"fold_{f}/B/LAST.pt"),
                 v4_checkpoint=str(SEALED / f"fold_{f}/local_real_noaux/LAST.pt"), v4_sha256=sha(SEALED / f"fold_{f}/local_real_noaux/LAST.pt"),
                 v4_detector=rec["checkpoint"], v4_detector_sha256=sha(rec["checkpoint"]))
        fz[f] = d
    fz["protocol_sha256"] = sha(OUT / "PROTOCOL.md")
    dest.write_text(json.dumps(fz, indent=1))


def load8(p):
    """Same rule as ext_yolo.load8: 16-bit -> 8-bit over the full range, then EXIF transpose."""
    import numpy as np
    from PIL import Image, ImageOps
    im = Image.open(p)
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, dtype=np.float64); a = a / (65535.0 if a.max() > 255 else 255.0) * 255.0
        im = Image.fromarray(a.astype(np.uint8))
    return ImageOps.exif_transpose(im).convert("RGB")


def prep():
    import numpy as np
    lab = {r[0]: int(r[1]) for r in csv.reader(open(MURA / "valid_labeled_studies.csv"))}
    rows, nongrey = [], 0
    CACHE.mkdir(parents=True, exist_ok=True)
    for (p,) in csv.reader(open(MURA / "valid_image_paths.csv")):
        parts = p.split("/")  # MURA-v1.1/valid/XR_WRIST/patient11185/study1_positive/image1.png
        iid = "__".join(parts[2:5] + [Path(parts[5]).stem]); study = p.rsplit("/", 1)[0] + "/"
        rows.append({"id": iid, "path": p, "region": parts[2], "patient": parts[3], "study": study, "y": lab[study]})
        dst = CACHE / f"{iid}.png"
        if not dst.exists():
            im = load8(ROOT / p); a = np.asarray(im)
            nongrey += int(not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])))
            im.convert("L").save(dst)
    assert len({r["id"] for r in rows}) == len(rows)
    (OUT / "cohort.json").write_text(json.dumps({"n_images": len(rows), "n_studies": len({r["study"] for r in rows}),
                                                 "n_patients": len({r["patient"] for r in rows}), "rgb_not_grey": nongrey, "rows": rows}))
    print(len(rows), "images; RGB images with unequal channels:", nongrey)


def yolo(fold):
    dest = OUT / f"yolo_fold{fold}.json"
    if dest.exists():
        return
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    fz = json.load(open(OUT / "frozen_artifacts.json"))[str(fold)]
    assert sha(ROOT / fz["detector"]) == fz["detector_sha256"]
    model = YOLO(str(ROOT / fz["detector"])); ids = [r["id"] for r in cohort()["rows"]]; out = {}
    for off in range(0, len(ids), 16):
        chunk = ids[off:off + 16]
        for i, r in zip(chunk, model.predict([str(CACHE / f"{i}.png") for i in chunk], imgsz=640, conf=0.001, iou=0.7, max_det=100, device="cpu", verbose=False)):
            d = {"0": [], "1": []}
            for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                d[str(int(c))].append([*b, float(s)])
            for k in d:
                d[k].sort(key=lambda x: -x[4])
            out[i] = d
    dest.write_text(json.dumps({"fold": str(fold), "n": len(out), "boxes": out})); print("yolo fold", fold, len(out))


def jf(fold):
    dest = OUT / f"jf_fold{fold}.json"
    if dest.exists():
        return
    sys.path[:0] = [str(ROOT / "v4_grounded_next"), str(ROOT / "refactor_v2")]
    import torch
    from PIL import Image, ImageOps
    from vg.kg import load_kg_arm
    torch.set_num_threads(6)
    fz = json.load(open(OUT / "frozen_artifacts.json"))[str(fold)]
    model, info, s = load_kg_arm(fz["jf_tag"], str(fold), "cpu")
    assert s == fz["jf_checkpoint_sha256"], "checkpoint changed since the protocol was locked"
    Y = json.load(open(OUT / f"yolo_fold{fold}.json"))["boxes"]; ids = [r["id"] for r in cohort()["rows"]]

    def top(bx, tau, k=None):
        b = [x for x in bx if x[4] >= tau]
        return b[:k] if k else b
    rows = {}; t0 = time.time()
    for off in range(0, len(ids), 8):
        b = ids[off:off + 8]
        ims = [ImageOps.exif_transpose(Image.open(CACHE / f"{i}.png")).convert("RGB") for i in b]
        props = [top(Y[i]["0"], fz["tau_proposal_r002"], 3) for i in b]
        batch = {"images": ims, "questions": [CAN] * len(b), "proposals": props, "proposal_source": ["detector_full"] * len(b),
                 "image_ids": [f"x{k}" for k in range(len(b))], "component_ids": None}
        with torch.no_grad():
            ps = [float(v) for v in model.infer(batch)["p_final"]]
        for i, p, pr in zip(b, ps, props):
            c0 = Y[i]["0"]
            rows[i] = {"p": p, "m": bool(pr), "n": len(pr), "s_max_raw": c0[0][4] if c0 else 0.0,
                       "s_trust": max([x[4] for x in top(c0, fz["tau_trust_signal_r0284"], 3)], default=0.0)}
        if off % 400 == 0:
            print(fold, off, round(time.time() - t0), flush=True)
    dest.write_text(json.dumps({"fold": str(fold), "checkpoint_sha256": s, "seconds": time.time() - t0, "rows": rows}))


def refv2(fold, arm):
    """Base or V4 of the earlier V4 study, called as in refactor_v2/experiments/access_external_v1.run (refactor_v2 read-only)."""
    dest = OUT / f"refv2_fold{fold}_{arm}.json"
    if dest.exists():
        return
    sys.path.insert(0, str(ROOT / "refactor_v2"))
    import torch
    from PIL import Image
    from experiments.thesis_v4_checks_v1 import load_detector
    from experiments.vnext_model_v1 import VNextModel
    from src.data.fracatlas_vqa import FracAtlasVQADataset as DS
    from src.preprocessing import canonicalize_raster
    torch.set_num_threads(6)
    fz = json.load(open(OUT / "frozen_artifacts.json"))[str(fold)]
    ck = fz["base_checkpoint"] if arm == "B" else fz["v4_checkpoint"]
    assert sha(ck) == fz["base_sha256" if arm == "B" else "v4_sha256"]
    model = VNextModel.load(ck, device="cpu").eval(); det = load_detector(fold) if arm == "V4" else None
    ids = [r["id"] for r in cohort()["rows"]]; res, nb, t0 = {}, {}, time.time()
    for off in range(0, len(ids), 8):
        b = ids[off:off + 8]; ims = [canonicalize_raster(Image.open(CACHE / f"{i}.png")) for i in b]; qs = [CAN] * len(b)
        with torch.no_grad():
            if det is None:
                out = model.predict_batch({"images": ims, "questions": qs})
            else:
                bx = [det.predict(im) or [] for im in ims]; nb.update({i: len(x) for i, x in zip(b, bx)})
                out = model.predict_batch({"images": ims, "questions": qs, "boxes": [x or None for x in bx],
                                           "masks": [DS._boxes_to_masks(x, im.size) if x else [] for x, im in zip(bx, ims)]})
        res.update({i: float(o["p_yes"]) for i, o in zip(b, out)})
        if off % 400 == 0:
            print(fold, arm, off, round(time.time() - t0), flush=True)
    dest.write_text(json.dumps({"fold": str(fold), "arm": arm, "seconds": time.time() - t0, "p_yes": res, "n_boxes": nb}))


if __name__ == "__main__":
    c = sys.argv[1]
    {"freeze": freeze, "prep": prep}.get(c, lambda: {"yolo": yolo, "jf": jf}[c](sys.argv[2]) if c != "refv2" else refv2(sys.argv[2], sys.argv[3]))()
