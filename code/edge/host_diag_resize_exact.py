# -*- coding: utf-8 -*-
"""Host diagnostic: JPEG decode parity (PIL vs OpenCV) and PIL resize replication."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import os

import cv2
import numpy as np
from PIL import Image

DATA = _P(r'E11_EDGE_P1\assets\data')

rows = []
for i in range(20):
    p = os.path.join(DATA, 'q%02d.jpg' % i)
    with Image.open(p) as im:
        pil = np.asarray(im.convert('RGB'), np.uint8)
    bgr = cv2.imread(p)
    cvrgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    d = np.abs(pil.astype(np.int16) - cvrgb.astype(np.int16))
    rows.append((i, pil.shape, int(d.max()), round(float(d.mean()), 4),
                 int((d > 0).sum()), d.size))
print('DECODE_PARITY (PIL vs OpenCV imread+RGB)')
for r in rows:
    print('  idx=%d shape=%s max=%d mean=%.4f n_diff=%d/%d' % r)
print('WORST max', max(r[2] for r in rows))


def triangle(x):
    x = np.abs(np.asarray(x, np.float64))
    return np.where(x < 1.0, 1.0 - x, 0.0)


def coeffs(in_size, out_size):
    scale = in_size / out_size
    filterscale = max(1.0, scale)
    support = 1.0 * filterscale
    ksize = int(np.ceil(support)) * 2 + 1
    ss = 1.0 / filterscale
    out = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = int(center - support + 0.5)
        xmin = max(0, xmin)
        xmax = int(center + support + 0.5)
        xmax = min(in_size, xmax)
        k = np.zeros(ksize, np.float64)
        idx = []
        wsum = 0.0
        for x in range(xmax - xmin):
            w = float(triangle((x + xmin - center + 0.5) * ss))
            k[x] = w
            wsum += w
            idx.append(x + xmin)
        if wsum != 0.0:
            k[:len(idx)] /= wsum
        out.append((np.array(idx, np.int32), k[:len(idx)]))
    return out


def resize_h(img, out_w):
    h, w, c = img.shape
    res = np.zeros((h, out_w, c), np.float64)
    for xx, (idx, k) in enumerate(coeffs(w, out_w)):
        res[:, xx, :] = np.einsum('i,hic->hc', k, img[:, idx, :].astype(np.float64))
    return res


def resize_v(img, out_h):
    h, w, c = img.shape
    res = np.zeros((out_h, w, c), np.float64)
    for yy, (idx, k) in enumerate(coeffs(h, out_h)):
        res[yy] = np.einsum('i,iwc->wc', k, img[idx].astype(np.float64))
    return res


def variant(img, out_h, out_w, mode):
    if mode == 'two_pass_round_each':
        h1 = resize_h(img, out_w)
        h1 = np.clip(np.floor(h1 + 0.5), 0, 255)
        v = resize_v(h1, out_h)
        return np.clip(np.floor(v + 0.5), 0, 255).astype(np.uint8)
    if mode == 'two_pass_floor_each':
        h1 = resize_h(img, out_w)
        h1 = np.clip(np.floor(h1), 0, 255)
        v = resize_v(h1, out_h)
        return np.clip(np.floor(v), 0, 255).astype(np.uint8)
    if mode == 'single_2d_round':
        h1 = resize_h(img, out_w)
        v = resize_v(h1, out_h)
        return np.clip(np.floor(v + 0.5), 0, 255).astype(np.uint8)
    raise ValueError(mode)


print('\nRESIZE_REPLICATION (vs PIL BILINEAR on 112x112)')
for mode in ['two_pass_round_each', 'two_pass_floor_each', 'single_2d_round']:
    worst, total = 0, 0
    for i in range(20):
        p = os.path.join(DATA, 'q%02d.jpg' % i)
        with Image.open(p) as im:
            src = np.asarray(im.convert('RGB'), np.uint8)
            ref = np.asarray(im.resize((112, 112), Image.Resampling.BILINEAR), np.uint8)
        got = variant(src, 112, 112, mode)
        d = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        worst = max(worst, int(d.max()))
        total += int((d > 0).sum())
    print('  %-22s worst_max=%3d total_diff_px=%d' % (mode, worst, total))