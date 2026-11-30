# -*- coding: utf-8 -*-
"""Host reference for cached-feature fusion + retrieval (Task D)."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import csv
import json
import os

import numpy as np
import sys
sys.path.insert(0, _P(r'E11\scripts'))
import e11f_common as C  # noqa: E402

P1 = _P(r'E11_EDGE_P1')
DATA = os.path.join(P1, 'assets', 'data')
RES = os.path.join(P1, 'results')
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
    g_emb = np.load(os.path.join(DATA, 'gallery_embeddings_f32.npy')).astype(np.float64)
    g_fv = np.load(os.path.join(DATA, 'gallery_fv_f32.npy')).astype(np.float64)
    ggid = np.load(os.path.join(DATA, 'gallery_identity_indices.npy')).astype(int)
    n_ids = int(ggid.max()) + 1

    host_q = np.load(os.path.join(DATA, 'host_embeddings_f32.npy')).astype(np.float64)
    q_fv = np.load(os.path.join(DATA, 'fv_reference_20.npy')).astype(np.float64)
    counts = np.load(os.path.join(DATA, 'cached_desc_counts_20.npy')).astype(int)

    rows = []
    for i in range(20):
        ge = l2(host_q[i].reshape(1, -1))[0]
        lv = q_fv[i]
        zero = int(counts[i] == 0 or np.linalg.norm(lv) == 0)
        if zero:
            lv = np.zeros(1024)
        lv = l2(lv.reshape(1, -1))[0] if not zero else lv

        S_G = ge @ g_emb.T
        S_L = lv @ g_fv.T if not zero else np.zeros(len(g_fv))
        S_F = ALPHA * S_G + (1 - ALPHA) * S_L

        M_G = identity_max(S_G.reshape(1, -1), ggid, n_ids)[0]
        M_F = identity_max(S_F.reshape(1, -1), ggid, n_ids)[0]
        py = int(np.argmax(M_G)); pf = int(np.argmax(M_F))
        rows.append({
            'idx': i, 'identity': qman[i]['identity'],
            'identity_index': int(qman[i]['identity_index']),
            'n_desc': int(counts[i]), 'zero_descriptor': zero,
            'global_top1': py, 'fusion_top1': pf,
            'global_true_rank': int(np.where(np.argsort(-M_G) ==
                                             int(qman[i]['identity_index']))[0][0]) + 1,
            'fusion_true_rank': int(np.where(np.argsort(-M_F) ==
                                             int(qman[i]['identity_index']))[0][0]) + 1,
            'global_score_true': round(float(M_G[int(qman[i]['identity_index'])]), 8),
            'fusion_score_true': round(float(M_F[int(qman[i]['identity_index'])]), 8),
            'global_rank1_correct': int(py == int(qman[i]['identity_index'])),
            'fusion_rank1_correct': int(pf == int(qman[i]['identity_index'])),
            'fallback_to_global': zero,
        })
    out = os.path.join(RES, 'E11_EDGE_FUSION_HOST_REFERENCE.csv')
    with open(out, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), restval='')
        w.writeheader(); w.writerows(rows)
    print('HOST_G_R1', sum(r['global_rank1_correct'] for r in rows),
          'HOST_F_R1', sum(r['fusion_rank1_correct'] for r in rows),
          'ZERO_DESC', sum(r['zero_descriptor'] for r in rows))
    print('wrote', out)


if __name__ == '__main__':
    main()