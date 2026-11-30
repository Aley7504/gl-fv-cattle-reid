# -*- coding: utf-8 -*-
"""E11-EDGE-P1 Task B — export frozen H2025 seed42 Global inference path to ONNX.

No training, no weight edits. strict=True checkpoint load. Only inference path exported:
input 1x3x112x112 -> MobileNetV2 trunk -> GAP -> embedding head -> L2 normalized 128D.
The ArcFace prototype parameter is present in the PyTorch module for strict loading but is
NOT used by forward and therefore NOT an ONNX graph input/output/parameter.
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

import numpy as np
import onnx
import torch

E11S = _P(r'E11\scripts')
P1 = _P(r'E11_EDGE_P1')
sys.path.insert(0, E11S)
import e11f_common as C  # noqa: E402

OUTDIR = os.path.join(P1, "assets", "model")
MANIFEST = os.path.join(P1, "E11_EDGE_MODEL_EXPORT_MANIFEST.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    torch.manual_seed(42)
    net, cfg, sd, _ = C.build_global(torch, "mobilenetv2", 42, device="cpu")
    net.eval()
    run = os.path.join(C.ROOT, "models", "global", "mobilenetv2_s42_img112_emb112".replace("112_emb112", "112_emb128"))
    ckpt = os.path.join(run, "best.pt")
    assert os.path.isfile(ckpt), ckpt

    n_infer = sum(p.numel() for n, p in net.named_parameters()
                  if not n.startswith("weight"))
    n_proto = sum(p.numel() for n, p in net.named_parameters() if n.startswith("weight"))
    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)
    with torch.inference_mode():
        ref = net(dummy).cpu().numpy()
    assert ref.shape == (1, 128)

    opsets = {}
    for opset in [10, 11]:
        fn = os.path.join(OUTDIR, "global_seed42_opset%d.onnx" % opset)
        torch.onnx.export(
            net, dummy, fn,
            input_names=["input"], output_names=["embedding"],
            opset_version=opset, do_constant_folding=True,
            dynamic_axes=None,
        )
        m = onnx.load(fn)
        onnx.checker.check_model(m)
        nodes = [{"op": n.op_type, "inputs": list(n.input), "outputs": list(n.output)}
                 for n in m.graph.node]
        ops = sorted(set(n["op"] for n in nodes))
        opsets[opset] = {"file": os.path.basename(fn), "sha256": sha256(fn),
                         "bytes": os.path.getsize(fn), "nodes": len(nodes),
                         "op_types": ops,
                         "inputs": [i.name for i in m.graph.input],
                         "outputs": [o.name for o in m.graph.output],
                         "ir_version": m.ir_version,
                         "opset_import": [{"domain": x.domain, "version": x.version}
                                          for x in m.opset_import]}
        print(opset, "nodes", len(nodes), "ops", ops)

    # Check ONNX graph does not contain the ArcFace prototype as an initialized tensor.
    init_names = set()
    for opset in [10, 11]:
        m = onnx.load(os.path.join(OUTDIR, "global_seed42_opset%d.onnx" % opset))
        init_names = {x.name for x in m.graph.initializer}
        assert "weight" not in init_names, "ArcFace prototype leaked into ONNX graph"
        assert len(m.graph.input) == 1 and len(m.graph.output) == 1

    manifest = {
        "task": "E11-EDGE-P1 Task B",
        "source": "H2025 frozen Global seed42",
        "checkpoint": ckpt.replace("\\", "/"),
        "checkpoint_sha256": sha256(ckpt),
        "export_env": {"python": sys.version.split()[0], "torch": torch.__version__,
                       "onnx": onnx.__version__, "numpy": np.__version__},
        "strict_load": True,
        "export_path_only": True,
        "input": {"shape": [1, 3, 112, 112], "dtype": "float32", "name": "input"},
        "output": {"shape": [1, 128], "dtype": "float32", "name": "embedding",
                   "semantics": "L2-normalized 128D embedding"},
        "params": {"inference_path": n_infer, "arcface_prototype_training_only": n_proto,
                   "named_parameters_total": n_infer + n_proto},
        "preprocessing": cfg,
        "exports": opsets,
        "notes": [
            "F.normalize is expanded by torch.onnx into static arithmetic ops; no custom operator.",
            "ArcFace prototype is excluded from forward and from ONNX initializers.",
            "ONNX outputs are NOT yet validated on board; see parity CSV.",
        ],
    }
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print("wrote", MANIFEST)


if __name__ == "__main__":
    main()
