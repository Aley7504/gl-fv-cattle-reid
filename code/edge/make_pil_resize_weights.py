# -*- coding: utf-8 -*-
"""Derive PIL BILINEAR 112x112 resize as separable 1D matrices for each source size."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import os

import numpy as np
from PIL import Image

P1 = _P(r'E11_EDGE_P1')
DATA = os.path.join(P1, 'assets', 'data')
H, W = 112, 112


def weights(src_w, src_h):
    Ww = np.zeros((src_w, W), np.float64)
    for j in range(src_w):
        a = np.zeros((1, src_w, 3), np.uint8)
        a[0, j, :] = 255
        out = np.asarray(Image.fromarray(a, 'RGB').resize((W, 1),
                         Image.Resampling.BILINEAR), dtype=np.float64)[0, :, 0] / 255.0
        Ww[j, :] = out
    Wh = np.zeros((H, src_h), np.float64)
    for j in range(src_h):
        a = np.zeros((src_h, 1, 3), np.uint8)
        a[j, 0, :] = 255
        out = np.asarray(Image.fromarray(a, 'RGB').resize((1, H),
                         Image.Resampling.BILINEAR), dtype=np.float64)[:, 0, 0] / 255.0
        Wh[:, j] = out
    return Wh.astype(np.float32), Ww.astype(np.float32)


sizes = set()
for i in range(20):
    im = Image.open(os.path.join(DATA, 'q%02d.jpg' % i))
    sizes.add(im.size)
print('UNIQUE_SIZES', sorted(sizes))
np.save(os.path.join(DATA, 'pil_resize_sizes.npy'),
        np.array(sorted(sizes), dtype=np.int32))
for sw, sh in sorted(sizes):
    Wh, Ww = weights(sw, sh)
    np.save(os.path.join(DATA, 'pil_resize_%dx%d_Wh.npy' % (sw, sh)), Wh)
    np.save(os.path.join(DATA, 'pil_resize_%dx%d_Ww.npy' % (sw, sh)), Ww)

mx = 0.0
for i in range(20):
    p = os.path.join(DATA, 'q%02d.jpg' % i)
    im = Image.open(p).convert('RGB')
    sw, sh = im.size
    Wh = np.load(os.path.join(DATA, 'pil_resize_%dx%d_Wh.npy' % (sw, sh)))
    Ww = np.load(os.path.join(DATA, 'pil_resize_%dx%d_Ww.npy' % (sw, sh)))
    ref = np.asarray(im.resize((W, H), Image.Resampling.BILINEAR), np.float32)
    x = np.asarray(im, np.float32)
    y = np.einsum('ih,hwc->iwc', Wh, x)
    got = np.einsum('iwc,wj->ijc', y, Ww)
    mx = max(mx, float(np.max(np.abs(got - ref))))
print('MAX_PIL_VS_MATRIX', mx)
