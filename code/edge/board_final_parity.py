#!/usr/bin/env python3
"""E11-EDGE-P1-FINAL Task B — board numerical parity on FULL actual-ROI path.

Frozen-equivalent preprocessing (Pillow BILINEAR fixed-point prec=22 + ImageNet norm)
executed on board from the original ROI JPEG. No PC-precomputed tensor is used for the
embedding path; x_host_*.npy is loaded ONLY to report input-tensor difference.
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, '/root/e11_edge_p1/scripts')
import pillow_equiv as P  # noqa: E402

ROOT = '/root/e11_edge_p1'
MODEL = os.path.join(ROOT, 'model', 'global_seed42_opset10_raw.onnx')
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
MANIFEST = os.path.join(ROOT, 'model', 'E11_EDGE_MODEL_EXPORT_MANIFEST.json')
OUT = os.path.join(RES, 'E11_EDGE_FINAL_NUMERICAL_PARITY.csv')
GATE_DIM, GATE_COS, GATE_MD = 128, 0.9999, 1e-3


def l2(x):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def identity_max(S, gid, n):
    M = np.full((S.shape[0], n), -np.inf, np.float32)
    for j, g in enumerate(gid):
        M[:, g] = np.maximum(M[:, g], S[:, j])
    return M


def main():
    man = json.load(open(MANIFEST, encoding='utf-8'))
    pre = man['preprocessing']
    mean, std = pre['normalize']['mean'], pre['normalize']['std']
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    net = cv2.dnn.readNetFromONNX(MODEL)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    host = np.load(os.path.join(DATA, 'host_embeddings_f32.npy')).astype(np.float64)
    gallery = np.load(os.path.join(DATA, 'gallery_embeddings_f32.npy')).astype(np.float64)
    ggid = np.load(os.path.join(DATA, 'gallery_identity_indices.npy')).astype(int)
    n_ids = int(ggid.max()) + 1
    qman = list(csv.DictReader(open(os.path.join(DATA, 'query_manifest.csv'),
                                    encoding='utf-8-sig')))
    refs = list(csv.DictReader(open(os.path.join(RES, 'E11_EDGE_HOST_REFERENCE.csv'),
                                    encoding='utf-8-sig')))

    rows = []
    for i in range(20):
        img = cv2.imread(os.path.join(DATA, 'q%02d.jpg' % i))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r = P.resize_bilinear_pillow_matrix(rgb, 112, 112)
        t = P.to_input_tensor(r, mean, std)
        xh = np.load(os.path.join(DATA, 'x_host_%02d.npy' % i)).astype(np.float32)
        input_md = float(np.max(np.abs(t[0] - xh)))

        net.setInput(t)
        raw = net.forward().astype(np.float64)
        e = l2(raw)[0]
        ref = host[i]
        cos = float(np.dot(e, ref) / (np.linalg.norm(e) * np.linalg.norm(ref)))
        md = float(np.max(np.abs(e - ref)))
        finite = bool(np.isfinite(e).all())

        M = identity_max((e.reshape(1, -1) @ gallery.T).astype(np.float32), ggid, n_ids)
        order = np.argsort(-M[0])
        top1 = int(order[0])
        idx_true = int(qman[i]['identity_index'])
        true_rank = int(np.where(order == idx_true)[0][0]) + 1
        host_top1 = int(refs[i]['top1_pred'])
        host_rank = int(refs[i]['true_rank'])
        host_r1 = int(refs[i]['rank1'])

        rows.append({
            'idx': i, 'identity': qman[i]['identity'], 'identity_index': idx_true,
            'roi_shape': '%dx%d' % (img.shape[1], img.shape[0]),
            'output_dim': int(e.shape[0]), 'finite': finite,
            'input_maxdiff_vs_frozen_host': round(input_md, 10),
            'cosine_vs_frozen_host': round(cos, 10),
            'max_abs_diff_vs_frozen_host': round(md, 10),
            'board_top1': top1, 'host_top1': host_top1,
            'top1_agreement': int(top1 == host_top1),
            'board_true_rank': true_rank, 'host_true_rank': host_rank,
            'true_rank_agreement': int(true_rank == host_rank),
            'board_rank1_correct': int(top1 == idx_true),
            'host_rank1_correct': host_r1,
            'rank1_correct': int(top1 == idx_true),
            'gate_pass': bool(e.shape[0] == GATE_DIM and finite and
                              cos >= GATE_COS and md <= GATE_MD),
        })

    with open(OUT, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), restval='')
        w.writeheader(); w.writerows(rows)

    npass = sum(r['gate_pass'] for r in rows)
    print('GATE_PASS %d/20' % npass)
    print('COS_MIN %.10f' % min(r['cosine_vs_frozen_host'] for r in rows))
    print('MAXDIFF_MAX %.3e' % max(r['max_abs_diff_vs_frozen_host'] for r in rows))
    print('INPUT_MAXDIFF_MAX %.3e' % max(r['input_maxdiff_vs_frozen_host'] for r in rows))
    print('TOP1_AGREEMENT %d/20' % sum(r['top1_agreement'] for r in rows))
    print('TRUE_RANK_AGREEMENT %d/20' % sum(r['true_rank_agreement'] for r in rows))
    print('BOARD_RANK1_CORRECT %d/20' % sum(r['board_rank1_correct'] for r in rows))
    print('HOST_RANK1_CORRECT %d/20' % sum(r['host_rank1_correct'] for r in rows))
    print('WROTE', OUT)


if __name__ == '__main__':
    main()