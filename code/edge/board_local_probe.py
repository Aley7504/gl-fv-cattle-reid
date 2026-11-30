#!/usr/bin/env python3
"""E11-EDGE-P1 Task G — board local-component probe (CNN load status + cached FV encoder)."""
import csv
import os
import time

import numpy as np

ROOT = '/root/e11_edge_p1'
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
MODEL = os.path.join(ROOT, 'model')


def logsumexp(a, axis=1):
    m = np.max(a, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))


def fisher(x, means, variances, weights, batch_size=512):
    x = np.asarray(x, np.float64)
    k, d = means.shape
    if len(x) == 0:
        return np.zeros(2 * k * d, np.float32)
    g1, g2 = np.zeros((k, d)), np.zeros((k, d))
    constant = (np.log(weights) - 0.5 * (d * np.log(2 * np.pi) + np.log(variances).sum(axis=1)))
    for start in range(0, len(x), batch_size):
        z = (x[start:start + batch_size, None, :] - means[None]) / np.sqrt(variances)[None]
        lp = constant[None] - 0.5 * (z * z).sum(axis=2)
        q = np.exp(lp - logsumexp(lp, axis=1))
        g1 += np.einsum('bk,bkd->kd', q, z)
        g2 += np.einsum('bk,bkd->kd', q, z * z - 1)
    v = np.concatenate([(g1 / (len(x) * np.sqrt(weights[:, None]))).ravel(),
                        (g2 / (len(x) * np.sqrt(2 * weights[:, None]))).ravel()])
    v = np.sign(v) * np.sqrt(np.abs(v))
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v).astype(np.float32)


def main():
    rows = []
    cnn_status = {
        'AffNet': 'BLOCKED: OpenCV 3.4.9 ONNX importer unsupported op',
        'OriNet': 'BLOCKED: OpenCV 3.4.9 ONNX importer unsupported op',
        'HardNet++': 'BLOCKED: OpenCV 3.4.9 ONNX importer unsupported op',
    }
    for comp, status in cnn_status.items():
        rows.append({'component': comp, 'idx': '', 'status': 'BLOCKED',
                     'max_abs_diff': '', 'cosine': '', 'elapsed_ms': '',
                     'note': status})

    with np.load(os.path.join(DATA, 'fv_codebook.npz'), allow_pickle=False) as z:
        center = z['center']; components = z['components']; whiten = bool(z['whiten'])
        scale = z['scale'] if 'scale' in z.files else None
        means = z['means']; variances = z['variances']; weights = z['weights']
    refs = np.load(os.path.join(DATA, 'fv_reference_20.npy')).astype(np.float32)
    diffs, coss, times = [], [], []
    for i in range(20):
        d = np.load(os.path.join(DATA, 'cached_desc_%02d.npy' % i)).astype(np.float64)
        t0 = time.monotonic()
        z2 = (d - center) @ components.T
        if whiten and scale is not None:
            z2 = z2 / np.sqrt(np.maximum(scale, np.finfo(float).eps))
        fv = fisher(z2, means, variances, weights)
        dt = (time.monotonic() - t0) * 1000
        ref = refs[i]
        md = float(np.max(np.abs(fv.astype(np.float64) - ref.astype(np.float64))))
        cs = float(np.dot(fv, ref) / (np.linalg.norm(fv) * np.linalg.norm(ref) + 1e-12))
        diffs.append(md); coss.append(cs); times.append(dt)
        rows.append({'component': 'FV1024_cached_desc', 'idx': i, 'status': 'OK',
                     'max_abs_diff': round(md, 8), 'cosine': round(cs, 8),
                     'elapsed_ms': round(dt, 4),
                     'note': 'pure NumPy FV from frozen PCA32/GMM16 codebook'})
    rows.append({'component': 'FV1024_summary', 'idx': '', 'status': 'OK',
                 'max_abs_diff': round(max(diffs), 8), 'cosine': round(min(coss), 8),
                 'elapsed_ms': round(float(np.mean(times)), 4),
                 'note': 'max_abs_diff=worst; cosine=min; elapsed_ms=mean over 20'})
    rows.append({'component': 'fusion_retrieval_cached_features', 'idx': '', 'status': 'N/A',
                 'max_abs_diff': '', 'cosine': '', 'elapsed_ms': '',
                 'note': 'not measured; not needed for minimal component probe'})
    rows.append({'component': 'full_online_GL_FVF', 'idx': '', 'status': 'BLOCKED',
                 'max_abs_diff': '', 'cosine': '', 'elapsed_ms': '',
                 'note': 'Hessian-affine front-end not rewritten; local CNN ONNX unsupported by OpenCV 3.4.9'})
    out = os.path.join(RES, 'E11_EDGE_LOCAL_COMPONENT_PROBE.csv')
    with open(out, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), restval='')
        w.writeheader(); w.writerows(rows)
    print('FV_MAXDIFF', max(diffs), 'FV_COS_MIN', min(coss), 'FV_MEAN_MS', float(np.mean(times)))
    print('WROTE', out)


if __name__ == '__main__':
    main()
