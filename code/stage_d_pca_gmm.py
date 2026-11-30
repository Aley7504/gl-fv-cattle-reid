# -*- coding: utf-8 -*-
"""Stage D - PCA / GMM sensitivity of the local Fisher-Vector branch.

Pre-registered design (experiment_plan.md):
  * codebooks are fitted ONLY on the frozen train_pool descriptors (56 identities);
    inner_val / holdout are never used for fitting -> no test-set leakage;
  * global branch, test identities, query set, gallery realizations, seeds and
    the scoring/statistics code are the FROZEN ones (stage_j_scores and
    h2_statistical_inference are imported, never modified);
  * the first configuration is the frozen primary codebook and MUST reproduce
    the published g1 contrast and CI exactly - that is the pipeline validation;
  * configurations: (16, 8) / (32, 16) / (64, 32) plus a capacity-matched
    (64, 8) arm, because FV dim = 2 * K * D = 256 / 1024 / 4096, so the three
    requested configurations are NOT capacity-matched.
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

import numpy as np

ROOT = Path(_X('H2025_clean_restart'))
WORK = Path(_P(r'strengthening_20261023'))
OUT = WORK / "results_raw" / "stage_d_pca_gmm"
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

CONFIGS = [
    ("frozen_primary_pca32_gmm16", 32, 16, "frozen"),
    ("pca16_gmm8", 16, 8, "new"),
    ("pca64_gmm32", 64, 32, "new"),
    ("pca64_gmm8_capacity_matched", 64, 8, "new"),
]
REGIMES = ("g1", "g3", "full")
TRAIN_SEEDS = (42, 43, 44)
N_BOOT = 10000
BOOT_SEED = 20260917


def desc_subset(name):
    z = np.load(ROOT / "features" / "local" / f"{name}_descriptors.npz", allow_pickle=True)
    return [str(p) for p in z["paths"]], z["descriptors"]


def fit_codebook(pca_dim, clusters, seed=0):
    _, descs = desc_subset("train_pool")
    X = np.concatenate([d for d in descs if len(d)], axis=0).astype(np.float64)
    cb = si.Codebook()
    cb.fit(X, dimensions=pca_dim, clusters=clusters, seed=seed, whiten=False)
    return cb, int(X.shape[0])


def encode_subset(cb, name, target_paths):
    paths, descs = desc_subset(name)
    index = {p.replace("\\", "/"): i for i, p in enumerate(paths)}
    dim = 2 * int(cb.means.shape[0]) * int(cb.means.shape[1])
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


def repeat_records(cb, b):
    """Mirror of the frozen holdout_repeat_records, with this codebook's FV."""
    lg_fv, lg_valid = encode_subset(cb, "holdout_gallery", list(b["g_paths"]))
    lq_fv, lq_valid = encode_subset(cb, "holdout_query", list(b["q_paths"]))
    q_ids = b["q_labels"]
    raw = {g: {"R1": []} for g in REGIMES}
    for regime in REGIMES:
        for r_seed in sj.FROZEN["gallery_realization_seeds"]:
            sel = sj._realization_index(b, regime, r_seed)
            arms = sj.build_arm_scores(
                sg_by_seed={s: m[:, sel] for s, m in b["sg_by_seed"].items()},
                sg_convnext_by_seed={s: m[:, sel] for s, m in b["sg_cx_by_seed"].items()},
                local_fv_query=lq_fv,
                local_fv_gallery=lg_fv[sel],
                valid_q=lq_valid,
                valid_g=lg_valid[sel],
            )
            ranks = {}
            for arm, S_qg in arms.items():
                S_qc = sj.identity_max(S_qg, b["g_labels"][sel], b["identities"])
                ranks[arm] = sj.rank_of_true(S_qc, b["q_labels"], b["identities"])
            base = {"regime": regime, "realization": r_seed, "query_identities": q_ids}
            for s in TRAIN_SEEDS:
                raw[regime]["R1"].append({**base, "seed": s,
                                          "ranks": {"num": ranks["C_seed%d" % s],
                                                    "den": ranks["A_seed%d" % s]}})
    return raw


def main():
    b = sj._load_holdout_bundle()
    identities = b["identities"]
    print("bundle: %d identities / %d gallery / %d query" %
          (len(identities), len(b["g_paths"]), len(b["q_paths"])), flush=True)

    summary = {"protocol": {
        "fit_subset": "train_pool (56 identities), Top-64 descriptors only",
        "leakage_guard": "inner_val / holdout never used for codebook fitting",
        "test_identities": "frozen holdout (16 identities)",
        "gallery_realizations": "frozen seeds 101-110",
        "train_seeds": list(TRAIN_SEEDS),
        "fusion_alpha": 0.5, "identity_score": "max over the identity's gallery images",
        "bootstrap": "identity-cluster, 16 clusters, B=10000, seed 20260917, percentile 2.5/97.5",
        "statistics_code": "h2_statistical_inference.h2_endpoints (frozen, imported)",
    }, "configs": {}}

    for tag, pca_dim, clusters, kind in CONFIGS:
        t0 = time.time()
        if kind == "frozen":
            cb = si.Codebook.load(ROOT / "codebooks" / "local_fv_pca32_gmm16_nowhiten_train_only.npz")
            n_fit = 62464
        else:
            cb, n_fit = fit_codebook(pca_dim, clusters)
        fit_s = time.time() - t0

        raw = repeat_records(cb, b)
        per_contrast = {g: h2si.repeats_from_records(raw[g]["R1"], identities, "C_seed", "A_seed")
                        for g in REGIMES}
        row = {"pca": int(cb.components.shape[0]), "clusters": int(cb.means.shape[0]),
               "fv_dim": int(2 * cb.means.shape[0] * cb.means.shape[1]),
               "fit_descriptors": n_fit, "codebook_fit_s": round(fit_s, 3),
               "explained_variance_ratio_sum": (float(np.sum(cb.explained_variance_ratio))
                                          if hasattr(cb, "explained_variance_ratio") else None),
               "regimes": {}}
        for metric in ("rank1_query_weighted", "macro_rank1_identity_balanced",
                       "identity_level_map_mrr"):
            ep = h2si.h2_endpoints(per_contrast, metric, "C_seed", "A_seed",
                                    n_boot=N_BOOT, seed=BOOT_SEED,
                                    primary_regime="g1", reference_regime="full")
            pts = h2si.per_regime_point_estimates(per_contrast, metric, "C_seed", "A_seed")
            for g in REGIMES:
                row["regimes"].setdefault(g, {})[metric] = {
                    "delta_pp": round(100 * pts[g]["delta_point_estimate_full_sample"], 4),
                    "n_repeats": pts[g]["n_repeats"],
                    "n_positive": pts[g]["directional_consistency"]["n_positive"],
                    "n_negative": pts[g]["directional_consistency"]["n_negative"],
                }
            row["regimes"]["g1"][metric]["ci95_pp"] = [
                round(100 * ep["H2a"]["ci95"][0], 4), round(100 * ep["H2a"]["ci95"][1], 4)]
            row["regimes"]["g1"][metric]["h2a_supported"] = ep["H2a"]["decision"]["supported"]
            row["regimes"]["g1"][metric]["h2b_T_pp"] = round(100 * ep["H2b"]["T_point_estimate"], 4)
        summary["configs"][tag] = row
        g1 = row["regimes"]["g1"]["rank1_query_weighted"]
        def _f(v):
            try:
                return "%.4f" % v
            except Exception:
                return "n/a"
        print("[%s] pca=%d gmm=%d fv_dim=%d fit=%d evr=%s  g1 delta=%s CI=%s  g3=%s  full=%s" %
              (tag, row["pca"], row["clusters"], row["fv_dim"], n_fit,
               _f(row["explained_variance_ratio_sum"]),
               _f(g1.get("delta_pp")), g1.get("ci95_pp"),
               _f(row["regimes"]["g3"]["rank1_query_weighted"].get("delta_pp")),
               _f(row["regimes"]["full"]["rank1_query_weighted"].get("delta_pp"))), flush=True)
        json.dump(summary, open(OUT / "stage_d_summary.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)

    json.dump(summary, open(OUT / "stage_d_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUT / "stage_d_summary.json")


if __name__ == "__main__":
    main()
