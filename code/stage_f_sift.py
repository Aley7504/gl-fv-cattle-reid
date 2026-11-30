# -*- coding: utf-8 -*-
"""Stage F - SIFT + Fisher Vector: a traditional local-descriptor baseline.

Fairness rules implemented here:
  * the SAME global branch (frozen MobileNetV2 + ArcFace), the SAME holdout
    identities, query set and gallery realizations, the SAME fusion weight and
    the SAME statistics code as every other arm;
  * the SAME descriptor budget: 128-D descriptors, response-ranked Top-64 per
    image (SIFT's own keypoint response is the analogue of the Hessian
    determinant used by the deep branch), so neither branch is starved;
  * the SAME codebook configuration (PCA-32 / GMM-16, fitted on train_pool only)
    and the SAME Fisher-Vector encoder;
  * timing uses the same measurement program as stage C.

Two arms are reported and kept clearly separate:
  (1) SIFT-FV alone (local branch only, no global branch);
  (2) GL-FVF with the local branch replaced by SIFT-FV (the fusion comparison).
"""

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

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(_X('H2025_clean_restart'))
DATA_ROOT = Path(_os.environ.get('H2025_DATA_ROOT') or (ROOT / 'data' / 'Holstein2025_original'))
WORK = Path(_P(r'strengthening_20261023'))
OUT = WORK / "results_raw" / "stage_f_sift"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

import importlib.util


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


si = load_module("stage_i_fv_encode")
sj = load_module("stage_j_scores")
h2si = load_module("h2_statistical_inference")

TOPK = 64
REGIMES = ("g1", "g3", "full")
TRAIN_SEEDS = (42, 43, 44)
N_BOOT = 10000
BOOT_SEED = 20260917

sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.01, edgeThreshold=10.0,
                       sigma=1.6, nOctaveLayers=3)


def sift_descriptors(path):
    """Return (descriptors[n,128] float32, n_keypoints_detected, n_selected)."""
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return np.zeros((0, 128), "float32"), 0, 0
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # same scale-down for speed
    kps, des = sift.detectAndCompute(g, None)
    if des is None or len(kps) == 0:
        return np.zeros((0, 128), "float32"), 0, 0
    resp = np.array([abs(k.response) for k in kps], dtype=np.float64)
    order = np.argsort(-resp)[:TOPK]          # response-ranked Top-64 (same rule as the deep branch)
    des = des[order].astype("float32")
    norms = np.linalg.norm(des, axis=1, keepdims=True)
    des = des / np.maximum(norms, 1e-12)      # SIFT descriptors are already L2-normalised
    return des, len(kps), len(des)


def build_descriptors(subset, split_name, rels):
    descs, n_kp, n_sel = [], [], []
    t0 = time.time()
    for rel in rels:
        d, k, s = sift_descriptors(DATA_ROOT / rel)
        descs.append(d)
        n_kp.append(k)
        n_sel.append(s)
    el = time.time() - t0
    np.savez_compressed(OUT / f"sift_desc_{subset}.npz",
                        paths=np.array(rels),
                        descriptors=np.array(descs, dtype=object),
                        n_keypoints=np.array(n_kp, "int32"),
                        n_selected=np.array(n_sel, "int32"))
    json.dump({"subset": subset, "n_images": len(rels), "elapsed_sec": round(el, 2),
               "keypoints_detected_mean": float(np.mean(n_kp)),
               "keypoints_selected_mean": float(np.mean(n_sel)),
               "images_with_zero": int((np.array(n_sel) == 0).sum()),
               "topk": TOPK, "opencv": cv2.__version__,
               "sift_params": "nfeatures=0 (unlimited), contrastThreshold=0.01, edgeThreshold=10, "
                              "sigma=1.6, nOctaveLayers=3; gray + 0.5x downscale"},
              open(OUT / f"sift_desc_{subset}_meta.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[sift %s] %d imgs, mean kp %.1f -> selected %.1f, zero %d, %.1fs" %
          (subset, len(rels), np.mean(n_kp), np.mean(n_sel),
           int((np.array(n_sel) == 0).sum()), el), flush=True)
    return descs


def main():
    splits = json.load(open(ROOT / "splits" / "h2025_clean_splits.json", encoding="utf-8"))
    # descriptors for the fit set and the two evaluation roles
    for subset, rels in (("train_pool", splits["train_pool"]),
                         ("holdout_gallery", splits["holdout_gallery"]),
                         ("holdout_query", splits["holdout_query"])):
        out_npz = OUT / f"sift_desc_{subset}.npz"
        if out_npz.is_file():
            print("[sift %s] cached" % subset, flush=True)
            continue
        build_descriptors(subset, subset, rels)

    def load_desc(subset):
        z = np.load(OUT / f"sift_desc_{subset}.npz", allow_pickle=True)
        return [str(p) for p in z["paths"]], z["descriptors"]

    # ---- codebook on train_pool only ----
    cb_path = OUT / "sift_codebook_pca32_gmm16.npz"
    if cb_path.is_file():
        cb = si.Codebook.load(cb_path)
        n_fit = 0
    else:
        _, descs = load_desc("train_pool")
        X = np.concatenate([d for d in descs if len(d)], axis=0).astype(np.float64)
        cb = si.Codebook()
        cb.fit(X, dimensions=32, clusters=16, seed=0, whiten=False)
        cb.save(cb_path)
        n_fit = int(X.shape[0])
    print("[sift] codebook ready (fit descriptors %d, fv_dim %d)" %
          (n_fit, 2 * cb.means.shape[0] * cb.means.shape[1]), flush=True)

    # ---- encode the two roles and align to the frozen paths ----
    b = sj._load_holdout_bundle()
    identities = b["identities"]
    q_ids = b["q_labels"]

    def encode_role(subset, target_paths):
        paths, descs = load_desc(subset)
        index = {p.replace("\\", "/"): i for i, p in enumerate(paths)}
        dim = 2 * cb.means.shape[0] * cb.means.shape[1]
        fv = np.zeros((len(target_paths), dim), dtype=np.float32)
        valid = np.zeros(len(target_paths), dtype=bool)
        for i, p in enumerate(target_paths):
            j = index.get(p.replace("\\", "/"))
            if j is None:
                continue
            d = descs[j]
            if len(d) == 0:
                continue
            fv[i] = cb.encode(d)
            valid[i] = True
        return fv, valid

    lgf, lgv = encode_role("holdout_gallery", list(b["g_paths"]))
    lqf, lqv = encode_role("holdout_query", list(b["q_paths"]))
    print("[sift] valid gallery %d/%d, query %d/%d" %
          (int(lgv.sum()), len(lgv), int(lqv.sum()), len(lqv)), flush=True)

    # ---- score with the frozen global branch ----
    raw = {g: {"R1": [], "LOCAL": []} for g in REGIMES}
    local_only_r1 = []
    for regime in REGIMES:
        for r_seed in sj.FROZEN["gallery_realization_seeds"]:
            sel = sj._realization_index(b, regime, r_seed)
            arms = sj.build_arm_scores(
                sg_by_seed={s: m[:, sel] for s, m in b["sg_by_seed"].items()},
                sg_convnext_by_seed={s: m[:, sel] for s, m in b["sg_cx_by_seed"].items()},
                local_fv_query=lqf,
                local_fv_gallery=lgf[sel],
                valid_q=lqv,
                valid_g=lgv[sel],
            )
            ranks = {}
            for arm, S_qg in arms.items():
                S_qc = sj.identity_max(S_qg, b["g_labels"][sel], b["identities"])
                ranks[arm] = sj.rank_of_true(S_qc, q_ids, b["identities"])
            base = {"regime": regime, "realization": r_seed, "query_identities": q_ids}
            for s in TRAIN_SEEDS:
                raw[regime]["R1"].append({**base, "seed": s,
                                          "ranks": {"num": ranks["C_seed%d" % s],
                                                    "den": ranks["A_seed%d" % s]}})
                local_only_r1.append(float((ranks["B"] == 1).mean()))

    per_contrast = {g: h2si.repeats_from_records(raw[g]["R1"], identities, "C_seed", "A_seed")
                    for g in REGIMES}
    out = {"protocol": {
        "descriptor": "SIFT (OpenCV %s), 128-D, response-ranked Top-%d per image" % (cv2.__version__, TOPK),
        "budget_parity": "same 64-descriptor cap and same response-ranking rule as the deep branch",
        "codebook": "PCA-32 / GMM-16 fitted on train_pool SIFT descriptors only (no test leakage)",
        "global_branch": "frozen MobileNetV2 + ArcFace (unchanged)",
        "fusion_alpha": 0.5, "identity_score": "max over the identity's gallery images",
        "bootstrap": "identity-cluster, 16 clusters, B=10000, seed 20260917",
        "arms": ["SIFT-FV local only", "GL-FVF with SIFT-FV replacing the deep local branch"],
    }, "metrics": {}}

    for metric in ("rank1_query_weighted", "macro_rank1_identity_balanced",
                   "identity_level_map_mrr"):
        ep = h2si.h2_endpoints(per_contrast, metric, "C_seed", "A_seed",
                                n_boot=N_BOOT, seed=BOOT_SEED,
                                primary_regime="g1", reference_regime="full")
        pts = h2si.per_regime_point_estimates(per_contrast, metric, "C_seed", "A_seed")
        out["metrics"][metric] = {
            "H2a_g1": {"point_estimate": ep["H2a"]["point_estimate"],
                       "ci95": ep["H2a"]["ci95"], "decision": ep["H2a"]["decision"]},
            "per_regime": {g: {"delta": pts[g]["delta_point_estimate_full_sample"],
                                "n_repeats": pts[g]["n_repeats"],
                                "n_positive": pts[g]["directional_consistency"]["n_positive"],
                                "n_negative": pts[g]["directional_consistency"]["n_negative"]}
                            for g in REGIMES},
        }
    out["sift_fv_local_only_rank1"] = {"mean": float(np.mean(local_only_r1)),
                                       "n_conditions": len(local_only_r1),
                                       "min": float(np.min(local_only_r1)),
                                       "max": float(np.max(local_only_r1))}
    json.dump(out, open(OUT / "stage_f_sift_h2025.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    m = out["metrics"]["rank1_query_weighted"]
    print("SIFT-FV | g1 delta = %.4f pp CI %s | local-only R1 mean %.4f" %
          (100 * m["H2a_g1"]["point_estimate"], [round(100 * v, 4) for v in m["H2a_g1"]["ci95"]],
           out["sift_fv_local_only_rank1"]["mean"]), flush=True)
    for g in REGIMES:
        print("   %-5s delta = %.4f pp (n_pos=%d n_neg=%d)" %
              (g, 100 * m["per_regime"][g]["delta"], m["per_regime"][g]["n_positive"],
               m["per_regime"][g]["n_negative"]))
    print("wrote", OUT / "stage_f_sift_h2025.json")


if __name__ == "__main__":
    main()
