# -*- coding: utf-8 -*-
"""Sweep Pillow BILINEAR fixed-point variants to find bit-exact reproduction."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import itertools
import os

import numpy as np
from PIL import Image

DATA = _P(r'E11_EDGE_P1\assets\data')


def triangle(x):
    x = np.abs(np.asarray(x, np.float64))
    return np.where(x < 1.0, 1.0 - x, 0.0)


def build(in_size, out_size, prec, norm_first, round_q):
    scale = in_size / out_size
    filterscale = max(1.0, scale)
    support = filterscale
    ss = 1.0 / filterscale
    out = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(0, int(center - support + 0.5))
        xmax = min(in_size, int(center + support + 0.5))
        if xmax <= xmin:
            xmin, xmax = 0, in_size
        w = triangle((np.arange(xmax - xmin) + xmin - center + 0.5) * ss)
        s = w.sum()
        if norm_first:
            wn = w / s if s != 0 else w
            q = wn * (1 << prec)
            q = np.trunc(q + 0.5) if round_q else np.trunc(q)
            k = q.astype(np.int64)
        else:
            q = w * (1 << prec)
            q = np.trunc(q + 0.5) if round_q else np.trunc(q)
            k = (q / s).astype(np.int64) if s != 0 else q.astype(np.int64)
        out.append((np.arange(xmin, xmax, dtype=np.int32), k))
    return out


def run(img, out_h, out_w, prec, norm_first, round_q, add_half):
    co = build(img.shape[1], out_w, prec, norm_first, round_q)
    h = img.shape[0]
    t = np.zeros((h, out_w, 3), np.int64)
    for xx, (idx, k) in enumerate(co):
        acc = (img[:, idx, :].astype(np.int64) * k[None, :, None]).sum(axis=1)
        if add_half:
            acc = acc + (1 << (prec - 1))
        t[:, xx, :] = acc >> prec
    t = np.clip(t, 0, 255).astype(np.uint8)
    co = build(h, out_h, prec, norm_first, round_q)
    r = np.zeros((out_h, out_w, 3), np.int64)
    for yy, (idx, k) in enumerate(co):
        acc = (t[idx].astype(np.int64) * k[:, None, None]).sum(axis=0)
        if add_half:
            acc = acc + (1 << (prec - 1))
        r[yy] = acc >> prec
    return np.clip(r, 0, 255).astype(np.uint8)


def main():
    imgs = []
    for i in range(20):
        p = os.path.join(DATA, 'q%02d.jpg' % i)
        with Image.open(p) as im:
            imgs.append((np.asarray(im.convert('RGB'), np.uint8),
                         np.asarray(im.resize((112, 112), Image.Resampling.BILINEAR), np.uint8)))
    best = []
    for prec, nf, rq, ah in itertools.product([20, 21, 22, 23], [True, False], [True, False], [True, False]):
        worst = 0
        for src, ref in imgs:
            got = run(src, 112, 112, prec, nf, rq, ah)
            worst = max(worst, int(np.abs(got.astype(np.int16) - ref.astype(np.int16)).max()))
            if worst > 1:
                break
        if worst <= 1:
            best.append((worst, prec, nf, rq, ah))
            print('cand worst=%d prec=%d norm_first=%s round_q=%s add_half=%s' % best[-1])
    print('TOTAL_CANDIDATES', len(best))
    best.sort(key=lambda x: x[0])
    print('BEST', best[:6])


if __name__ == '__main__':
    main()