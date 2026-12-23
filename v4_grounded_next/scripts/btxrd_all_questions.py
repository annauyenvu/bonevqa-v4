"""Đáp án của BoneVQA (JF) cho các câu BTXRD ngoài ba câu chính, trên tập test gộp (test trung tâm 1 + trung tâm 2, 3).

    source v4_grounded_next/env.sh
    $PY -m scripts.btxrd_all_questions --fold 0        # -> runs/qa_families/JF_btxrd_fold0.json

Chỉ suy luận, CPU, cùng checkpoint và cùng vùng đề xuất (mức 0,10) với scripts.eval_joint.  Câu đóng: argmax trên toàn bộ kho
đáp án; câu mở: sinh tham lam.  PARITY câu đầu của mỗi câu chính được chạy lại và phải trùng kết quả đã lưu.
"""
import argparse, json, time
import torch
from scripts.mechanism_tests import load_arm
from vg.joint import JointFoldData
from vg.paths import ROOT, RUNS, dump_json
PARITY = 32


def main(a):
    torch.set_num_threads(a.threads)
    f = a.fold
    out = RUNS / "qa_families" / f"{'SMOKE_' if a.limit else ''}JF_btxrd_fold{f}.json"
    assert a.limit or not out.exists(), out
    sw = RUNS / "crossfit_yolo_joint_sweep"
    model, _, sha = load_arm(f"final_fold{f}/V4-CF_yolojoint_btxrd_r0.02", f, "cpu")
    data = JointFoldData(f, "insample_v4", str(sw / f"r0.02/fold_{f}/proposals_fold{f}.json"),
                         str(ROOT / "yolo_pilot/datasets/btxrd_vqa"), str(sw / f"r0.10/btxrd_fold{f}/proposals_btxrd_insample.json"))
    model.eval()
    vocab = {i: w for w, i in model.answer_to_idx.items()}
    t0, records, parity = time.time(), [], {"tumor": 0.0, "malignancy": 0.0, "diagnosis_mismatch": 0}

    @torch.no_grad()
    def run(role, idx, kind):
        for off in range(0, len(idx), 8):
            recs, b = data.bt_eval_batch(role, idx[off:off + 8])
            r = model.infer(b)
            if kind == "OPEN":
                yield from zip(recs, [g["text"] for g in model.generate_open(r["core"], r["core"]["q_texts"])])
            else:
                yield from zip(recs, torch.softmax(r["logits_closed"], -1))

    for role in ("test", "external"):
        saved = json.load(open(RUNS / f"joint/fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_btxrd_{role}.json"))
        assert saved["checkpoint_sha256"] == sha and saved["btxrd_proposals_sha256"] == data.btxrd_proposals_sha256
        y, n = model.answer_to_idx["yes"], model.answer_to_idx["no"]
        for ep in ("tumor", "malignancy", "diagnosis"):
            old = {x["image_id"]: x for x in saved["rows"][ep]}
            for rec, z in run(role, data.bt_indices(role, ep)[:PARITY], "OPEN" if ep == "diagnosis" else "CLOSED"):
                o = old[rec["image_id"]]
                if ep == "diagnosis":
                    parity["diagnosis_mismatch"] += z != o["pred"]
                else:
                    parity[ep] = max(parity[ep], abs(float(z[y] / (z[y] + z[n])) - o["p_yes"]))
        print(role, "parity", parity, flush=True)
        for kind in ("CLOSED", "OPEN"):
            idx = [i for i, r in enumerate(data.bt[role].records) if r["canonical"] is None and r["answer_type"] == kind][: a.limit]
            for rec, z in run(role, idx, kind):
                records.append({"image_id": rec["image_id"], "role": role, "question": rec["question"], "answer_type": kind,
                                "gt": rec["answer"], "pred": z if kind == "OPEN" else vocab[int(z.argmax())]})
            print(role, kind, len(records), round(time.time() - t0), "s", flush=True)
    assert parity["tumor"] < 1e-3 and parity["malignancy"] < 1e-3 and parity["diagnosis_mismatch"] == 0, parity
    dump_json(out, {"arm": "JF", "fold": f, "checkpoint_sha256": sha, "btxrd_proposals_sha256": data.btxrd_proposals_sha256,
                    "parity": parity, "seconds": time.time() - t0, "records": records})


ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--limit", type=int)
main(ap.parse_args())
