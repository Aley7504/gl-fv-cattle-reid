# -*- coding: utf-8 -*-
"""E11-EDGE-P1 Task C — freeze 20 queries, Gallery and host reference outputs."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image

E11S = _P(r'E11\scripts')
P1 = _P(r'E11_EDGE_P1')
sys.path.insert(0, E11S)
import e11f_common as C  # noqa: E402

DATA = os.path.join(P1, "assets", "data")
RES = os.path.join(P1, "results")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    b, paths = C.holdout_inputs()
    qp = paths[:20]
    ids = list(b["identities"])
    qid = np.array([ids.index(x) for x in b["q_labels"][:20]], dtype=int)
    print("queries", len(qp), "gallery bundle", len(b["g_labels"]))

    net, cfg, sd, _ = C.build_global(torch, "mobilenetv2", 42, device="cpu")
    net.eval()
    tm = C.make_transform(cfg)
    gemb64, gmp, gfv = C.h2025_gallery_fresh()
    ggid, n_ids = C.h2025_gallery_labels()
    gemb = gemb64.astype(np.float32)
    gemb = (gemb / np.maximum(np.linalg.norm(gemb, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    rows = []
    host_emb = np.zeros((20, 128), np.float32)
    host_x = np.zeros((20, 3, 112, 112), np.float32)
    for i, p in enumerate(qp):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            x = tm(rgb).unsqueeze(0)
        host_x[i] = x.cpu().numpy()[0]
        with torch.inference_mode():
            e = net(x).cpu().numpy()[0].astype(np.float32)
        host_emb[i] = e
        dest = os.path.join(DATA, "q%02d.jpg" % i)
        shutil.copyfile(p, dest)
        rows.append({"idx": i, "source_path": p.replace("\\", "/"),
                     "copied_path": dest.replace("\\", "/"),
                     "image_key": os.path.basename(p),
                     "identity": str(b["q_labels"][i]), "identity_index": int(qid[i]),
                     "sha256": sha256(dest)})
        np.save(os.path.join(DATA, "x_host_%02d.npy" % i), host_x[i])

    np.save(os.path.join(DATA, "gallery_embeddings_f32.npy"), gemb)
    np.save(os.path.join(DATA, "gallery_identity_indices.npy"), ggid)
    np.save(os.path.join(DATA, "host_embeddings_f32.npy"), host_emb)
    with open(os.path.join(DATA, "query_manifest.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    S = host_emb @ gemb.T
    M = C.identity_max(S, ggid, list(range(n_ids)))
    order = np.argsort(-M, axis=1)
    pred = order[:, 0]
    parity = []
    for i in range(20):
        parity.append({"idx": i, "rank1": int(pred[i] == qid[i]),
                       "top1_pred": int(pred[i]), "top1_true": int(qid[i]),
                       "true_rank": int(np.where(order[i] == qid[i])[0][0]) + 1,
                       "score_true": float(M[i, qid[i]]),
                       "score_top1": float(M[i, pred[i]])})
    with open(os.path.join(RES, "E11_EDGE_HOST_REFERENCE.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(parity[0].keys())); w.writeheader(); w.writerows(parity)

    meta = {"query_manifest": "assets/data/query_manifest.csv",
            "query_images": "assets/data/q00.jpg..q19.jpg",
            "host_input_tensors": "assets/data/x_host_00.npy..x_host_19.npy",
            "host_embeddings": "assets/data/host_embeddings_f32.npy",
            "gallery_embeddings": "assets/data/gallery_embeddings_f32.npy",
            "gallery_identity_indices": "assets/data/gallery_identity_indices.npy",
            "n_queries": 20, "n_gallery_templates": int(len(ggid)), "n_identities": int(n_ids),
            "preprocessing": cfg,
            "identity_max": "E11 FV/Global identity-max protocol; fixed 72-template Gallery",
            "note": "All files are host reference only; board must recompute Query embeddings."}
    with open(os.path.join(P1, "E11_EDGE_ASSET_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("host reference rank1", sum(x["rank1"] for x in parity), "/20")


if __name__ == "__main__":
    main()
