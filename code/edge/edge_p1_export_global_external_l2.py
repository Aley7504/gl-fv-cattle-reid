# -*- coding: utf-8 -*-
"""E11-EDGE-P1 Task B — limited equivalent static graph for OpenCV 3.4.9.

OpenCV 3.4.9 ONNX importer fails on torch's F.normalize expansion. This script exports the
SAME frozen inference path up to the 128D embedding BEFORE L2; the board applies
y / max(||y||2, eps) in NumPy, which is the exact F.normalize(p=2, dim=1, eps=1e-12)
operation used by the frozen network. Weights, activations and embedding semantics unchanged.
"""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import hashlib
import json
import os
import sys

import onnx
import torch
import torch.nn as nn

E11S = _P(r'E11\scripts')
P1 = _P(r'E11_EDGE_P1')
sys.path.insert(0, E11S)
import e11f_common as C  # noqa: E402

OUTDIR = os.path.join(P1, "assets", "model")
MANIFEST = os.path.join(P1, "E11_EDGE_MODEL_EXPORT_MANIFEST.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class RawEmb(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.trunk = net.trunk
        self.pool = net.pool
        self.emb = net.emb

    def forward(self, x):
        f = self.trunk(x)
        if f.dim() > 2:
            f = self.pool(f)
        return self.emb(torch.flatten(f, 1))


def main():
    net, cfg, _, _ = C.build_global(torch, "mobilenetv2", 42, device="cpu")
    net.eval()
    raw = RawEmb(net).eval()
    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)
    with torch.inference_mode():
        raw_y = raw(dummy).numpy()
        norm_y = net(dummy).numpy()
    ref_l2 = raw_y / np.maximum(np.linalg.norm(raw_y, axis=1, keepdims=True), 1e-12)
    assert abs(float(np.max(np.abs(ref_l2 - norm_y)))) < 1e-6

    man = json.load(open(MANIFEST, encoding="utf-8"))
    man["external_l2_conversion"] = {
        "reason": "OpenCV 3.4.9 ONNX importer fails on torch F.normalize expansion "
                  "(assert Div node after ReduceL2) for opset 10 and 11",
        "solution": "ONNX outputs raw 128D embedding; board applies y/max(||y||2,1e-12)",
        "semantic_equivalence_checked": True,
        "max_abs_diff_pytorch_vs_external_l2": float(np.max(np.abs(ref_l2 - norm_y))),
        "weights_modified": False,
        "activation_math_modified": False,
    }
    man["exports_external_l2"] = {}
    for opset in [10, 11]:
        fn = os.path.join(OUTDIR, "global_seed42_opset%d_raw.onnx" % opset)
        torch.onnx.export(raw, dummy, fn, input_names=["input"],
                          output_names=["raw_embedding"], opset_version=opset,
                          do_constant_folding=True, dynamic_axes=None)
        m = onnx.load(fn); onnx.checker.check_model(m)
        ops = sorted(set(n.op_type for n in m.graph.node))
        man["exports_external_l2"][str(opset)] = {
            "file": os.path.basename(fn), "sha256": sha256(fn),
            "bytes": os.path.getsize(fn), "nodes": len(m.graph.node), "op_types": ops,
            "issue": "F.normalize removed from graph; NumPy L2 required on board",
        }
        print("opset", opset, "ops", ops)
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=2)
    print("updated", MANIFEST)


if __name__ == "__main__":
    import numpy as np
    main()
