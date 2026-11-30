#!/usr/bin/env python3
"""E11-EDGE-P1-FINAL Task D — cached-feature fusion + retrieval on board.

Frozen Global embeddings (computed on board in Task C) + frozen FV1024 of cached descriptors
+ 72 frozen Gallery templates / 16 identities. alpha=0.5 score fusion, identity-max.
This measures CACHED FEATURE MATCHING AND FUSION COST ONLY. It is NOT full online GL-FVF:
Hessian-affine front-end and local CNN inference are not executed.
"""
import csv
import json
import os
import time

import numpy as np

ROOT = '/root/e11_edge_p1'
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
ALPHA = 0.5


def l2(x):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def identity_max(S, gid, n):
    M = np.full((S.shape[0], n), -np.inf)
    for j, g in enumerate(gid):
        M[:, g] = np.maximum(M[:, g], S[:, j])
    return M


def main():
    qman = list(csv.DictReader(open(os.path.join(DATA, 'query_manifest.csv'),
                                    encoding='utf-8-sig')))
    hostref = list(csv.DictReader(open(os.path.join(RES, 'E11_EDGE_FUSION_HOST_REFERENCE.csv'),
                                       encoding='utf-8-sig')))
    g_emb = np.load(os.path.join(DATA, 'gallery_embeddings_f32.npy')).astype(np.float64)
    g_fv = np.load(os.path.join(DATA, 'gallery_fv_f32.npy')).astype(np.float64)
    ggid = np.load(os.path.join(DATA, 'gallery_identity_indices.npy')).astype(int)
    n_ids = int(ggid.max()) + 1
    q_global = np.load(os.path.join(DATA, 'host_embeddings_f32.npy')).astype(np.float64)
    q_fv = np.load(os.path.join(DATA, 'fv_reference_20.npy')).astype(np.float64)
    counts = np.load(os.path.join(DATA, 'cached_desc_counts_20.npy')).astype(int)

    rows = []
    for i in range(20):
        ge = l2(q_global[i].reshape(1, -1))[0]
        zero = bool(counts[i] == 0 or np.linalg.norm(q_fv[i]) == 0)
        lv = np.zeros(1024) if zero else l2(q_fv[i].reshape(1, -1))[0]

        t0 = time.monotonic(); S_G = ge @ g_emb.T; t_g = (time.monotonic() - t0) * 1000
        t0 = time.monotonic()
        S_L = np.zeros(len(g_fv)) if zero else lv @ g_fv.T
        t_l = (time.monotonic() - t0) * 1000
        t0 = time.monotonic(); S_F = ALPHA * S_G + (1 - ALPHA) * S_L
        t_f = (time.monotonic() - t0) * 1000
        t0 = time.monotonic()
        M_G = identity_max(S_G.reshape(1, -1), ggid, n_ids)[0]
        M_L = identity_max(S_L.reshape(1, -1), ggid, n_ids)[0] if not zero else None
        M_F = identity_max(S_F.reshape(1, -1), ggid, n_ids)[0]
        t_i = (time.monotonic() - t0) * 1000
        idx_true = int(qman[i]['identity_index'])
        ref = hostref[i]
        rows.append({
            'idx': i, 'identity': qman[i]['identity'], 'identity_index': idx_true,
            'n_desc': int(counts[i]), 'zero_descriptor': int(zero),
            'fallback_to_global': int(zero),
            'global_top1': int(np.argmax(M_G)),
            'local_top1': '' if zero else int(np.argmax(M_L)),
            'fusion_top1': int(np.argmax(M_F)),
            'global_rank1_correct': int(np.argmax(M_G) == idx_true),
            'fusion_rank1_correct': int(np.argmax(M_F) == idx_true),
            'host_global_top1': int(ref['global_top1']),
            'host_fusion_top1': int(ref['fusion_top1']),
            'global_top1_agreement': int(int(np.argmax(M_G)) == int(ref['global_top1'])),
            'fusion_top1_agreement': int(int(np.argmax(M_F)) == int(ref['fusion_top1'])),
            'global_score_true': round(float(M_G[idx_true]), 8),
            'fusion_score_true': round(float(M_F[idx_true]), 8),
            'host_global_score_true': ref['global_score_true'],
            'host_fusion_score_true': ref['fusion_score_true'],
            'global_score_absdiff': round(abs(float(M_G[idx_true]) -
                                             float(ref['global_score_true'])), 10),
            'fusion_score_absdiff': round(abs(float(M_F[idx_true]) -
                                             float(ref['fusion_score_true'])), 10),
            'global_cosine_ms': round(t_g, 4),
            'local_cosine_ms': round(t_l, 4),
            'fusion_ms': round(t_f, 4),
            'identity_max_ms': round(t_i, 4),
            'cached_fusion_total_ms': round(t_g + t_l + t_f + t_i, 4),
        })

    out = os.path.join(RES, 'E11_EDGE_CACHED_FUSION_RETRIEVAL.csv')
    with open(out, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), restval='')
        w.writeheader(); w.writerows(rows)
    tot = np.array([r['cached_fusion_total_ms'] for r in rows], float)
    print('GLOBAL_TOP1_AGREE %d/20' % sum(r['global_top1_agreement'] for r in rows))
    print('FUSION_TOP1_AGREE %d/20' % sum(r['fusion_top1_agreement'] for r in rows))
    print('MAX_SCORE_ABSDIFF %.3e' % max(max(r['global_score_absdiff'],
                                             r['fusion_score_absdiff']) for r in rows))
    print('ZERO_DESC %d/20  FALLBACK %d/20' %
          (sum(r['zero_descriptor'] for r in rows), sum(r['fallback_to_global'] for r in rows)))
    print('CACHED_FUSION_MEAN_MS %.4f MEDIAN %.4f' % (tot.mean(), float(np.median(tot))))
    print('BOARD_G_R1 %d/20 BOARD_F_R1 %d/20' %
          (sum(r['global_rank1_correct'] for r in rows),
           sum(r['fusion_rank1_correct'] for r in rows)))
    print('WROTE', out)


if __name__ == '__main__':
    main()