# -*- coding: utf-8 -*-
"""Frozen-equivalent Pillow BILINEAR preprocessing (bit-exact, prec=22).

Two implementations that MUST agree bit-for-bit:
  resize_bilinear_pillow        per-column accumulation (reference, slow on ARM)
  resize_bilinear_pillow_matrix single integer matrix product (fast, used for timing)
Both replay Pillow Resample.c 8bpc semantics: normalise weights -> quantise with round
at 2^22 -> accumulate -> +2^21 -> >>22 -> clip8, applied horizontally then vertically
with a uint8 intermediate.
"""
import numpy as np

PREC = 22


def _coeffs(in_size, out_size):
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
        d = np.abs((np.arange(xmax - xmin) + xmin - center + 0.5) * ss)
        w = np.where(d < 1.0, 1.0 - d, 0.0)
        s = w.sum()
        if s > 0:
            w = w / s
        k = np.trunc(w * (1 << PREC) + 0.5).astype(np.int64)
        out.append((np.arange(xmin, xmax, dtype=np.int32), k))
    return out


def _coeff_matrix(in_size, out_size):
    scale = in_size / out_size
    filterscale = max(1.0, scale)
    support = filterscale
    ss = 1.0 / filterscale
    K = np.zeros((in_size, out_size), np.int64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(0, int(center - support + 0.5))
        xmax = min(in_size, int(center + support + 0.5))
        if xmax <= xmin:
            xmin, xmax = 0, in_size
        d = np.abs((np.arange(xmax - xmin) + xmin - center + 0.5) * ss)
        w = np.where(d < 1.0, 1.0 - d, 0.0)
        s = w.sum()
        if s > 0:
            w = w / s
        K[xmin:xmax, xx] = np.trunc(w * (1 << PREC) + 0.5).astype(np.int64)
    return K


def resize_bilinear_pillow(rgb, out_h, out_w):
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = img.shape
    t = np.zeros((h, out_w, c), np.int64)
    for xx, (idx, k) in enumerate(_coeffs(w, out_w)):
        acc = (img[:, idx, :].astype(np.int64) * k[None, :, None]).sum(axis=1)
        t[:, xx, :] = (acc + (1 << (PREC - 1))) >> PREC
    t = np.clip(t, 0, 255).astype(np.uint8)
    r = np.zeros((out_h, out_w, c), np.int64)
    for yy, (idx, k) in enumerate(_coeffs(h, out_h)):
        acc = (t[idx].astype(np.int64) * k[:, None, None]).sum(axis=0)
        r[yy] = (acc + (1 << (PREC - 1))) >> PREC
    return np.clip(r, 0, 255).astype(np.uint8)


def resize_bilinear_pillow_matrix(rgb, out_h, out_w):
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = img.shape
    Kw = _coeff_matrix(w, out_w)
    Kh = _coeff_matrix(h, out_h)
    acc = np.einsum('hwc,wj->hjc', img.astype(np.int64), Kw, optimize=True)
    t = np.clip((acc + (1 << (PREC - 1))) >> PREC, 0, 255).astype(np.uint8)
    acc2 = np.einsum('hi,hjc->ijc', Kh, t.astype(np.int64), optimize=True)
    r = np.clip((acc2 + (1 << (PREC - 1))) >> PREC, 0, 255).astype(np.uint8)
    return r


def to_input_tensor(rgb_resized, mean, std):
    x = rgb_resized.astype(np.float32) / np.float32(255.0)
    x = (x - np.asarray(mean, np.float32).reshape(1, 1, 3)) / \
        np.asarray(std, np.float32).reshape(1, 1, 3)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)