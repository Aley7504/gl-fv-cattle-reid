# -*- coding: utf-8 -*-
"""E11-EDGE-P1 Task G — export frozen AffNet/OriNet/HardNet++ CNNs to ONNX."""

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

import hashlib
import json
import os
import sys

import numpy as np
import onnx
import torch
from PIL import Image

ROOT = _X('H2025_clean_restart')
P1 = _P(r'E11_EDGE_P1')
OUT = os.path.join(P1, "assets", "model")
DATA = os.path.join(P1, "assets", "data")
MANIFEST = os.path.join(P1, "E11_EDGE_MODEL_EXPORT_MANIFEST.json")
sys.path.insert(0, os.path.join(ROOT, "code", "local_fv"))
sys.path.insert(0, os.path.join(ROOT, "code", "local_fv", "hesaff_pytorch"))
from HessianAffinePatches import init_affnet, init_orinet, init_hardnet  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    mp = os.path.join(P1, "assets", "data", "q00.jpg")
    with Image.open(mp) as im:
        g = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
    h, w = g.shape
    y0, x0 = (h - 32) // 2, (w - 32) // 2
    patch = g[y0:y0 + 32, x0:x0 + 32]
    np.save(os.path.join(DATA, 'local_fixed_patch_32x32.npy'), patch)
    patch = np.ascontiguousarray(patch)
    dummy = torch.as_tensor(patch[None, None], dtype=torch.float32).contiguous()

    mdir = _P(r'TRANSFER\build\models')
    models = {
        'AffNet': (init_affnet(os.path.join(mdir, 'AffNet.pth'), 32, False), 'AffNet.pth'),
        'OriNet': (init_orinet(os.path.join(mdir, 'OriNet.pth'), 32, False), 'OriNet.pth'),
        'HardNet++': (init_hardnet(os.path.join(mdir, 'HardNet++.pth'), False), 'HardNet++.pth'),
    }
    man = json.load(open(MANIFEST, encoding='utf-8'))
    man['local_exports'] = {}
    refs = {}
    for name, (net, cname) in models.items():
        net.eval()
        with torch.inference_mode():
            y = net(dummy).cpu().numpy()
        refs[name] = y.astype(np.float32)
        print(name, 'output', y.shape, 'finite', bool(np.isfinite(y).all()), 'norm', float(np.linalg.norm(y)))
        entry = {'checkpoint': os.path.join(mdir, cname).replace('\\', '/'),
                 'checkpoint_sha256': sha256(os.path.join(mdir, cname)),
                 'params': sum(p.numel() for p in net.parameters()),
                 'input_shape': [1, 1, 32, 32], 'output_shape': list(y.shape),
                 'exports': {}}
        for opset in [10, 11]:
            fn = os.path.join(OUT, 'local_%s_opset%d.onnx' %
                              (name.lower().replace('+', 'plus'), opset))
            torch.onnx.export(net, dummy, fn, input_names=['input'],
                              output_names=['output'], opset_version=opset,
                              do_constant_folding=True, dynamic_axes=None)
            m = onnx.load(fn); onnx.checker.check_model(m)
            entry['exports'][str(opset)] = {'file': os.path.basename(fn),
                                            'sha256': sha256(fn), 'bytes': os.path.getsize(fn),
                                            'nodes': len(m.graph.node),
                                            'op_types': sorted(set(n.op_type for n in m.graph.node))}
            print(' ', opset, entry['exports'][str(opset)]['op_types'])
        man['local_exports'][name] = entry
    np.savez(os.path.join(DATA, 'local_reference_outputs.npz'),
             patch=patch, **refs)
    with open(MANIFEST, 'w', encoding='utf-8') as fh:
        json.dump(man, fh, ensure_ascii=False, indent=2)
    print('updated', MANIFEST)


if __name__ == '__main__':
    main()
