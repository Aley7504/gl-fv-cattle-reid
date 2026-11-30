import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)


def _X(*parts):
    """Resolve a path next to GLFV_ROOT; override with GLFV_EXTERNAL_ROOT."""
    base = _os.environ.get('GLFV_EXTERNAL_ROOT') or _os.path.dirname(GLFV_ROOT)
    return _os.path.join(base, *parts)



# -*- coding: utf-8 -*-
"""Farm full-frame paired contrasts on the 240/240 de-duplicated protocol.

Same settings as E12-GATE0 Task B: identity-cluster paired bootstrap B = 10,000 seed 20260922,
Monte-Carlo sign-flip B = 100,000. Prints the two contrasts used in Table S10.
"""
import csv
import os

import numpy as np

MAN = _P('FarmExternalEval', r'_v3', r'tmp_manifest.csv')
FULL = _P('FarmExternalEval', r'_full', r'features_44_full.npz')
EX = {'033', '034', '035', '036'}
ALPHA = 0.5


def norm(p):
    return str(p).replace('\\', '/')


def l2(A):
    A = np.asarray(A, float)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


man = list(csv.DictReader(open(MAN, encoding='utf-8-sig')))
z = np.load(FULL, allow_pickle=True)
pos = {norm(p): i for i, p in enumerate(z['paths'])}
keep = [i for i, r in enumerate(man)
        if os.path.basename(str(r['video'])).split('.')[0] not in EX]
sel = np.array([pos[norm(man[i]['image_path'])] for i in keep])
ids = [man[i]['identity'] for i in keep]
uids = sorted(set(ids))
gid = {u: j for j, u in enumerate(uids)}
gall = [k for k, i in enumerate(keep) if man[i]['split'] == 'gallery']
qry = [k for k, i in enumerate(keep) if man[i]['split'] == 'query']
true = np.array([gid[ids[k]] for k in qry])
gal_ids = np.array([gid[ids[k]] for k in gall])


def ident(S):
    M = np.full((S.shape[0], len(uids)), -np.inf)
    for j, g in enumerate(gal_ids):
        M[:, g] = np.maximum(M[:, g], S[:, j])
    return M


def hit1(S):
    M = ident(S)
    r = np.empty(M.shape[0], int)
    for i in range(M.shape[0]):
        r[i] = 1 + int(np.sum(M[i] > M[i][true[i]] + 1e-12))
    return (r == 1).astype(float)


groups = {}
for i, t in enumerate(true):
    groups.setdefault(t, []).append(i)
w = np.array([len(v) for v in groups.values()], float)


def boot(a, b):
    A = np.array([np.mean(a[v]) for v in groups.values()])
    B = np.array([np.mean(b[v]) for v in groups.values()])
    d = (A - B) * w
    point = d.sum() / w.sum()
    rng = np.random.default_rng(20260922)
    idx = rng.integers(0, len(w), size=(10000, len(w)))
    vals = d[idx].sum(axis=1) / w[idx].sum(axis=1)
    return round(float(point * 100), 4), [round(float(x), 2) for x in np.percentile(vals * 100, [2.5, 97.5])]


def signflip(a, b, B=100000):
    d = np.array([np.mean(a[v]) - np.mean(b[v]) for v in groups.values()])
    T = abs(float(d.sum()))
    rng = np.random.default_rng(20260922)
    ext = 0
    for _ in range(10):
        s = rng.integers(0, 2, size=(B // 10, len(d))) * 2 - 1
        ext += int((np.abs(s @ d) >= T - 1e-12).sum())
    return round((1 + ext) / (B + 1), 6)


FV = np.asarray(z['fv'], float)[sel]
SL = l2(FV[gall]) @ l2(FV[qry]).T
L1 = hit1(SL.T)
G1 = []
F1 = []
for k in ('E42', 'E43', 'E44'):
    G = l2(np.asarray(z[k], float)[sel][gall]) @ l2(np.asarray(z[k], float)[sel][qry]).T
    G1.append(hit1(G.T))
    F1.append(hit1((ALPHA * G + (1 - ALPHA) * SL).T))
G1 = np.mean(G1, axis=0)
F1 = np.mean(F1, axis=0)

import json

out = {'source_cache': FULL, 'n_query': len(qry), 'n_gallery': len(gall),
       'n_identity': len(uids), 'bootstrap': 'identity-cluster paired B=10000 seed 20260922',
       'signflip': 'Monte-Carlo B=100000 seed 20260922', 'contrasts': {}}
for label, a, b in (('fusion_minus_global', F1, G1), ('fusion_minus_local', F1, L1)):
    pt, ci = boot(a, b)
    p = signflip(a, b)
    out['contrasts'][label] = {'effect_pp': pt, 'ci_lo_pp': ci[0], 'ci_hi_pp': ci[1], 'raw_p': p}
    print('%-20s %+.4f pp  CI [%.2f, %.2f]  raw p = %.6f' % (label, pt, ci[0], ci[1], p))

dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'reports', 'E12_PHASE2B_FULLFRAME_CONTRASTS.json')
json.dump(out, open(dst, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('wrote', dst)
