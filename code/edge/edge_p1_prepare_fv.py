# -*- coding: utf-8 -*-
"""Task G — freeze first-20 cached descriptors and host FV reference outputs."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

def _X(*parts):
    """Resolve a path next to GLFV_ROOT (external study tree); override with GLFV_EXTERNAL_ROOT."""
    base = _os.environ.get('GLFV_EXTERNAL_ROOT') or _os.path.dirname(GLFV_ROOT)
    return _os.path.join(base, *parts)

import os
import shutil
import sys

import numpy as np

P1 = _P(r'E11_EDGE_P1')
DATA = os.path.join(P1, 'assets', 'data')
CB = _X('H2025_clean_restart', r'codebooks', r'local_fv_pca32_gmm16_nowhiten_pool256_shared.npz')
sys.path.insert(0, _P(r'E03\scripts'))
from e03_encoders import FisherEncoder  # noqa: E402


def main():
    z = np.load(_P(r'E09\cache\descriptors\D0_query_descriptors.npz'),
                allow_pickle=True)
    ds = z['descriptors']
    counts = z['counts']
    shutil.copyfile(CB, os.path.join(DATA, 'fv_codebook.npz'))
    enc = FisherEncoder(CB)
    refs = []
    for i in range(20):
        d = np.asarray(ds[i], np.float32)
        fv = enc.encode(d).astype(np.float32)
        refs.append(fv)
        np.save(os.path.join(DATA, 'cached_desc_%02d.npy' % i), d)
    np.save(os.path.join(DATA, 'fv_reference_20.npy'), np.stack(refs))
    np.save(os.path.join(DATA, 'cached_desc_counts_20.npy'), counts[:20])
    print('DESC_SHAPES', [np.load(os.path.join(DATA, 'cached_desc_%02d.npy' % i)).shape
                          for i in range(3)])
    print('FV_REF', np.stack(refs).shape, 'norms',
          [round(float(np.linalg.norm(x)), 6) for x in refs[:3]])


if __name__ == '__main__':
    main()
