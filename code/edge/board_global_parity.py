#!/usr/bin/env python3
"""E11-EDGE-P1 Tasks D/E — board OpenCV DNN Global parity on 20 fixed queries."""
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = "/root/e11_edge_p1"
MODEL = os.path.join(ROOT, "model", "global_seed42_opset10_raw.onnx")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
MANIFEST = os.path.join(ROOT, "model", "E11_EDGE_MODEL_EXPORT_MANIFEST.json")
GATE = {
    "output_dim": 128,
    "cos_min": 0.9999,
    "max_abs_diff": 1e-3,
}


def l2(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), np.float32(1e-12))


def identity_max(S, gid, n):
    M = np.full((S.shape[0], n), -np.inf, np.float32)
    for j, g in enumerate(gid):
        M[:, g] = np.maximum(M[:, g], S[:, j])
    return M


def main():
    man = json.load(open(MANIFEST, encoding="utf-8"))
    pre = man["preprocessing"]
    mean = np.asarray(pre["normalize"]["mean"], np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(pre["normalize"]["std"], np.float32).reshape(1, 3, 1, 1)

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    net = cv2.dnn.readNetFromONNX(MODEL)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    host = np.load(os.path.join(DATA, "host_embeddings_f32.npy")).astype(np.float32)
    gallery = np.load(os.path.join(DATA, "gallery_embeddings_f32.npy")).astype(np.float32)
    ggid = np.load(os.path.join(DATA, "gallery_identity_indices.npy")).astype(int)
    n_ids = int(ggid.max()) + 1
    refs = list(csv.DictReader(open(os.path.join(RES, "E11_EDGE_HOST_REFERENCE.csv"),
                                    encoding="utf-8-sig")))
    qman = list(csv.DictReader(open(os.path.join(DATA, "query_manifest.csv"),
                                    encoding="utf-8-sig")))
    assert len(host) == len(refs) == len(qman) == 20

    rows = []
    for i in range(20):
        x_host = np.load(os.path.join(DATA, "x_host_%02d.npy" % i)).astype(np.float32)
        blob = np.ascontiguousarray(x_host.reshape(1, 3, 112, 112))
        net.setInput(blob)
        raw = net.forward().astype(np.float32)
        e_same = l2(raw)[0]

        img = cv2.imread(os.path.join(DATA, "q%02d.jpg" % i))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rs = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_LINEAR)
        x_act = rs.transpose(2, 0, 1).astype(np.float32) / 255.0
        x_act = (x_act - mean.reshape(3, 1, 1)) / std.reshape(3, 1, 1)
        input_maxdiff = float(np.max(np.abs(x_act - x_host)))
        blob2 = np.ascontiguousarray(x_act.reshape(1, 3, 112, 112))
        net.setInput(blob2)
        raw2 = net.forward().astype(np.float32)
        e_act = l2(raw2)[0]

        ref = host[i]
        cos_same = float(np.dot(e_same, ref) / (np.linalg.norm(e_same) * np.linalg.norm(ref) + 1e-12))
        cos_act = float(np.dot(e_act, ref) / (np.linalg.norm(e_act) * np.linalg.norm(ref) + 1e-12))
        md_same = float(np.max(np.abs(e_same - ref)))
        md_act = float(np.max(np.abs(e_act - ref)))
        finite = bool(np.isfinite(e_same).all() and np.isfinite(e_act).all())

        M = identity_max((e_same.reshape(1, -1) @ gallery.T).astype(np.float32), ggid, n_ids)
        order = np.argsort(-M[0])
        idx_true = int(qman[i]["identity_index"])
        top1 = int(order[0])
        true_rank = int(np.where(order == idx_true)[0][0]) + 1
        gate_same = bool(e_same.shape[0] == GATE["output_dim"] and finite and
                         cos_same >= GATE["cos_min"] and md_same <= GATE["max_abs_diff"])
        gate_act = bool(e_act.shape[0] == GATE["output_dim"] and finite and
                        cos_act >= GATE["cos_min"] and md_act <= GATE["max_abs_diff"])
        rows.append({
            "idx": i, "identity": qman[i]["identity"], "identity_index": idx_true,
            "output_dim": int(e_same.shape[0]), "finite": finite,
            "cos_same_tensor": round(cos_same, 8), "maxdiff_same_tensor": round(md_same, 8),
            "cos_actual_preprocess": round(cos_act, 8), "maxdiff_actual_preprocess": round(md_act, 8),
            "input_maxdiff_cv2_vs_host": round(input_maxdiff, 8),
            "host_top1": refs[i]["top1_pred"], "board_top1": top1,
            "top1_match": int(top1 == int(refs[i]["top1_pred"])),
            "host_true_rank": refs[i]["true_rank"], "board_true_rank": true_rank,
            "rank1_match": int(top1 == idx_true and int(refs[i]["rank1"]) == 1),
            "score_true": round(float(M[0, idx_true]), 6),
            "score_top1": round(float(M[0, top1]), 6),
            "gate_same_tensor": gate_same, "gate_actual_preprocess": gate_act,
        })

    out = os.path.join(RES, "E11_EDGE_NUMERICAL_PARITY.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), restval="")
        w.writeheader(); w.writerows(rows)
    print("PARITY_ROWS", len(rows))
    print("GATE_SAME_PASS", sum(r["gate_same_tensor"] for r in rows), "/20")
    print("GATE_ACTUAL_PASS", sum(r["gate_actual_preprocess"] for r in rows), "/20")
    print("TOP1_MATCH", sum(r["top1_match"] for r in rows), "/20")
    print("COS_SAME_MIN", min(r["cos_same_tensor"] for r in rows))
    print("COS_ACTUAL_MIN", min(r["cos_actual_preprocess"] for r in rows))
    print("MAXDIFF_SAME", max(r["maxdiff_same_tensor"] for r in rows))
    print("MAXDIFF_ACTUAL", max(r["maxdiff_actual_preprocess"] for r in rows))
    print("INPUT_MAXDIFF", max(r["input_maxdiff_cv2_vs_host"] for r in rows))
    print("WROTE", out)


if __name__ == "__main__":
    main()
