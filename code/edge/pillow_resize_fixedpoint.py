# -*- coding: utf-8 -*-
"""Exact Pillow BILINEAR replication via integer fixed-point (Resample.c semantics).

Pillow 8bpc path: PRECISION_BITS = 32-8-2 = 22.
  kk[i] = (int16)(w * (1<<22) + 0.5)      # quantise
  kk[i] = (int16)(kk[i] / sum(w))         # integer normalisation, truncating
  acc   = sum(in_uint8 * kk) + (1<<21)
  out   = clip8(acc >> 22)
Two passes: horizontal then vertical, intermediate stored as uint8.
"""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import os

import numpy as np
from PIL import Image

DATA = _P(r'E11_EDGE_P1\assets\data')
PREC = 22


def triangle(x):
    x = np.abs(np.asarray(x, np.float64))
    return np.where(x < 1.0, 1.0 - x, 0.0)


def coeffs_fixed(in_size, out_size):
    scale = in_size / out_size
    filterscale = max(1.0, scale)
    support = 1.0 * filterscale
    ss = 1.0 / filterscale
    out = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(0, int(center - support + 0.5))
        xmax = min(in_size, int(center + support + 0.5))
        if xmax <= xmin:
            xmin, xmax = 0, in_size
        w = triangle((np.arange(xmax - xmin) + xmin - center + 0.5) * ss)
        ssum = w.sum()
        k = np.trunc(w * (1 << PREC) + 0.5).astype(np.int64)
        if ssum != 0:
            k = np.trunc(k / ssum).astype(np.int64)
        out.append((np.arange(xmin, xmax, dtype=np.int32), k))
    return out


def pass_h(img, out_w):
    h = img.shape[0]
    res = np.zeros((h, out_w, img.shape[2]), np.int64)
    for xx, (idx, k) in enumerate(coeffs_fixed(img.shape[1], out_w)):
        acc = (img[:, idx, :].astype(np.int64) * k[None, :, None]).sum(axis=1)
        acc += 1 << (PREC - 1)
        res[:, xx, :] = acc >> PREC
    return np.clip(res, 0, 255).astype(np.uint8)


def pass_v(img, out_h):
    w = img.shape[1]
    res = np.zeros((out_h, w, img.shape[2]), np.int64)
    for yy, (idx, k) in enumerate(coeffs_fixed(img.shape[0], out_h)):
        acc = (img[idx].astype(np.int64) * k[:, None, None]).sum(axis=0)
        acc += 1 << (PREC - 1)
        res[yy] = acc >> PREC
    return np.clip(res, 0, 255).astype(np.uint8)


def resize_pillow_equiv(rgb_uint8, out_h, out_w):
    return pass_v(pass_h(rgb_uint8, out_w), out_h)


if __name__ == '__main__':
    worst, ndiff, tot = 0, 0, 0
    for i in range(20):
        p = os.path.join(DATA, 'q%02d.jpg' % i)
        with Image.open(p) as im:
            src = np.asarray(im.convert('RGB'), np.uint8)
            ref = np.asarray(im.resize((112, 112), Image.Resampling.BILINEAR), np.uint8)
        got = resize_pillow_equiv(src, 112, 112)
        d = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        if int(d.max()) > worst:
            worst = int(d.max())
        ndiff += int((d > 0).sum())
        tot += d.size
        print('idx=%2d max=%d ndiff=%d' % (i, int(d.max()), int((d > 0).sum())))
    print('SUMMARY worst_max=%d total_diff_px=%d/%d' % (worst, ndiff, tot))