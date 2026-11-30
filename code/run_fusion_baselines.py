import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)


def _X(*parts):
    """Resolve a path next to GLFV_ROOT; override with GLFV_EXTERNAL_ROOT."""
    base = _os.environ.get('GLFV_EXTERNAL_ROOT') or _os.path.dirname(GLFV_ROOT)
    return _os.path.join(base, *parts)



# -*- coding: utf-8 -*-
"""Fusion-strategy baselines for the CFF protocol — audit, equivalence diagnostic, Max-score.

READ-ONLY with respect to the frozen project. Nothing under D:\\H2025_clean_restart is
written; every artefact lands in this directory's out/ folder.

Protocol is copied from the frozen evaluator stage_p3c_external_primary_eval.py:
  * per outer fold, retrieval strictly inside that fold, never pooled across folds;
  * features loaded as l2(npz) with the same 1e-12 guard (so both branches are unit
    vectors, except where a vector is exactly zero);
  * s_global = g_q . g_x, s_local = l_q . l_x (dot of unit vectors = cosine);
  * s_fusion = 0.5*s_global + 0.5*s_local, alpha fixed at 0.5, never tuned here;
  * identity score = max over that identity's gallery images; optimistic tie rule;
  * R1 is query-weighted over all 1104 queries; macro is over (fold, identity);
  * paired identity-cluster bootstrap, B=10000, seed=20260922, clusters carry fold,
    queries and all seeds' outcomes.

New methods added here (no retraining, no refitting, no new features):
  * concat: z = [g; l]/sqrt(2), cosine(z_q, z_x)                    (diagnostic only)
  * max:    s_max = max(s_global, s_local)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = _X('H2025_clean_restart')
P3A = os.path.join(ROOT, "analysis", "stage_p3a")
P3B = os.path.join(ROOT, "analysis", "stage_p3b")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

F_NEST = os.path.join(P3A, "CFF_P3A2_NESTED_SPLIT.json")
F_ROI = os.path.join(ROOT, "analysis", "stage_p2r_det1", "CFF_PRIMARY_ROI_COMPATIBILITY_AUDIT.json")
F_EMB = os.path.join(P3B, "embeddings")
F_FV = os.path.join(P3B, "fv")
F_FROZEN = os.path.join(ROOT, "analysis", "stage_p3c", "CFF_EXTERNAL_PRIMARY_EVALUATION_RESULT.json")

ALPHA = 0.5
SEEDS = [42, 43, 44]
BOOT_DRAWS = 10000
BOOT_SEED = 20260922
EXPECTED = {0: (52, 156, 243), 1: (51, 153, 220), 2: (51, 153, 217),
            3: (51, 153, 214), 4: (51, 153, 210)}
# published values this harness must reproduce before any new number is trusted
FROZEN_GLOBAL = {42: 0.9067028985507246, 43: 0.9130434782608695, 44: 0.8958333333333334}
FROZEN_FUSION = {42: 0.9393115942028986, 43: 0.9465579710144928, 44: 0.9420289855072463}
FROZEN_LOCAL = 0.7481884057971014

TOL = 1e-9


def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def l2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def identity_scores(sim, q_ids, g_ids, id_list):
    out = np.empty((sim.shape[0], len(id_list)), dtype=np.float64)
    for j, c in enumerate(id_list):
        cols = [i for i, gi in enumerate(g_ids) if gi == c]
        if not cols:
            raise SystemExit("identity %s has no gallery image" % c)
        out[:, j] = sim[:, cols].max(axis=1)
    return out


def ranks_optimistic(S, q_ids, id_list):
    """rank of the true identity, ties broken optimistically (lower rank)."""
    idx = {c: j for j, c in enumerate(id_list)}
    out = np.empty(S.shape[0], dtype=np.int64)
    for i, q in enumerate(q_ids):
        t = S[i, idx[q]]
        out[i] = 1 + int(np.sum(S[i] > t))
    return out


def r1_of(ranks):
    return float(np.mean((ranks == 1).astype(np.float64)))


def mrr_of(ranks):
    return float(np.mean(1.0 / ranks))


def macro_of(ranks, fold_ids, id_ids):
    by = {}
    for r, f, i in zip(ranks, fold_ids, id_ids):
        by.setdefault((f, i), []).append(1.0 if r == 1 else 0.0)
    return float(np.mean([np.mean(v) for v in by.values()]))


def bootstrap_delta(clusters, key_a, key_b, n_boot=BOOT_DRAWS, seed=BOOT_SEED):
    """Paired identity-cluster bootstrap: same resampled clusters for both methods."""
    a = np.array([c[key_a] for c in clusters], dtype=np.float64)   # (n, n_seeds)
    b = np.array([c[key_b] for c in clusters], dtype=np.float64)
    w = np.array([c["n_queries"] for c in clusters], dtype=np.float64)
    n = len(clusters)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    for t in range(n_boot):
        idx = rng.integers(0, n, n)
        wsum = w[idx].sum()
        per_seed = ((a[idx] - b[idx]) * w[idx][:, None]).sum(axis=0) / wsum
        out[t] = float(per_seed.mean())
    return out, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    report = {"schema": "gl_fvf_fusion_baselines/v1",
              "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "protocol": {"alpha": ALPHA, "seeds": SEEDS, "bootstrap": {"draws": BOOT_DRAWS,
                          "seed": BOOT_SEED, "unit": "identity cluster, paired"},
                          "tie_rule": "optimistic",
                          "aggregation": "identity score = max over gallery images"}}

    nest = json.load(open(F_NEST, encoding="utf-8"))
    roi = json.load(open(F_ROI, encoding="utf-8"))
    role_of = {(r["canonical"], r["rel"]): r["role"] for r in roi["per_image"]}

    # ---------------- load exactly as the frozen evaluator does ----------------
    per_fold, cache_info = {}, []
    for k in range(5):
        ids = sorted(nest["per_outer_fold"]["fold%d" % k]["outer_eval"])
        id_set = set(ids)
        fvp = os.path.join(F_FV, "fold%d_outer_eval.npz" % k)
        fv = np.load(fvp)
        fv_rel = list(map(str, fv["rel"]))
        fv_can = list(map(str, fv["canonical"]))
        fv_raw = fv["fv"]
        fv_x = l2(fv_raw)
        embs = {}
        for s in SEEDS:
            z = np.load(os.path.join(F_EMB, "fold%d_s%d_outer_eval.npz" % (k, s)))
            assert list(map(str, z["rel"])) == fv_rel
            assert list(map(str, z["canonical"])) == fv_can
            embs[s] = l2(z["emb"])
        assert all(c in id_set for c in fv_can), "fold%d ids outside outer_eval" % k
        gal = np.array([role_of[(c, r)] == "gallery" for c, r in zip(fv_can, fv_rel)], dtype=bool)
        nrm_l = np.linalg.norm(fv_raw, axis=1)
        cache_info.append({"fold": k, "n_images": int(len(fv_rel)),
                           "n_gallery": int(gal.sum()), "n_query": int((~gal).sum()),
                           "fv_dim": int(fv_raw.shape[1]),
                           "emb_dim": int(next(iter(embs.values())).shape[1]),
                           "fv_raw_norm_min": float(nrm_l.min()),
                           "fv_raw_norm_max": float(nrm_l.max()),
                           "n_zero_fv": int(np.sum(nrm_l < 1e-8)),
                           "fv_row_norm_after_l2_min": float(np.linalg.norm(fv_x, axis=1).min()),
                           "emb_row_norm_after_l2_min":
                               float(min(np.linalg.norm(e, axis=1).min() for e in embs.values())),
                           "fv_sha256": fsha(fvp)})
        per_fold[k] = {"ids": ids, "can": np.array(fv_can), "rel": fv_rel,
                       "fv": fv_x, "fv_raw": fv_raw, "emb": embs, "gal": gal}

    report["audit"] = {
        "feature_cache": cache_info,
        "normalisation": "l2() with 1e-12 guard applied at load time to BOTH branches "
                         "(same call as the frozen evaluator, lines 283/291)",
        "similarity": "dot product of unit vectors, i.e. cosine",
        "fusion": "s = 0.5*s_global + 0.5*s_local (alpha fixed, not tuned)",
        "fallback": "none in the CFF evaluator: an image with no local descriptor would "
                    "carry a zero FV and s_local = 0, which is NOT equivalent to the "
                    "pair-level global-only fallback described for H2025/farm",
    }

    # ---------------- score every method per fold ----------------
    rows = []
    diag = []
    for k in range(5):
        d = per_fold[k]
        gal, qry = d["gal"], ~d["gal"]
        g_ids = d["can"][gal].tolist()
        q_ids = d["can"][qry].tolist()
        id_list = sorted(set(g_ids))
        a, b, c = len(id_list), int(gal.sum()), int(qry.sum())
        assert (a, b, c) == EXPECTED[k], "fold%d counts %s != %s" % (k, (a, b, c), EXPECTED[k])

        G = d["emb"]; L = d["fv"]
        sl = L[qry] @ L[gal].T
        fold_diag = {"fold": k, "n_local_norm_lt_half":
                     int(np.sum(np.linalg.norm(L, axis=1) < 0.5))}
        qbase = 0 if k == 0 else qbase + EXPECTED[k - 1][2]
        for s in SEEDS:
            g_q, g_g = G[s][qry], G[s][gal]
            sg = g_q @ g_g.T
            sf = ALPHA * sg + (1 - ALPHA) * sl
            sm = np.maximum(sg, sl)

            r_g = ranks_optimistic(identity_scores(sg, q_ids, g_ids, id_list), q_ids, id_list)
            r_f = ranks_optimistic(identity_scores(sf, q_ids, g_ids, id_list), q_ids, id_list)
            r_m = ranks_optimistic(identity_scores(sm, q_ids, g_ids, id_list), q_ids, id_list)
            # concat diagnostic, built per seed because the global branch is seed-dependent
            Z = np.concatenate([G[s], L], axis=1) / np.sqrt(2.0)
            Zq, Zg = Z[qry], Z[gal]
            s_raw_z = Zq @ Zg.T                    # literal z_q . z_x (z already unit here)
            Zc = l2(Z)                              # cosine requires unit z
            s_cos_z = Zc[qry] @ Zc[gal].T
            r_cz = ranks_optimistic(identity_scores(s_cos_z, q_ids, g_ids, id_list), q_ids, id_list)
            r_rz = ranks_optimistic(identity_scores(s_raw_z, q_ids, g_ids, id_list), q_ids, id_list)
            r_l = ranks_optimistic(identity_scores(sl, q_ids, g_ids, id_list), q_ids, id_list)

            if s != SEEDS[0]:
                assert np.array_equal(r_cz, r_f), ("concat/fusion ranks differ at fold%d s%d"
                                                   % (k, s))
            if s == SEEDS[0]:
                fold_diag.update({
                    "max_abs_diff_concat_cos_vs_fusion": float(np.abs(s_cos_z - sf).max()),
                    "mean_abs_diff_concat_cos_vs_fusion": float(np.abs(s_cos_z - sf).mean()),
                    "max_abs_diff_concat_raw_vs_fusion": float(np.abs(s_raw_z - sf).max()),
                    "queries_rank_identical_concat_vs_fusion": int(np.sum(r_cz == r_f)),
                    "n_queries": int(len(q_ids)),
                    "r1_concat_cos": r1_of(r_cz),
                    "r1_fusion_same_seed": r1_of(r_f),
                })
            for i in range(len(q_ids)):
                rows.append({"qidx": qbase + i, "fold": k, "identity": q_ids[i],
                             "rank_global": int(r_g[i]), "rank_fusion": int(r_f[i]),
                             "rank_local": int(r_l[i]), "rank_max": int(r_m[i]),
                             "rank_concat_cos": int(r_cz[i]), "rank_concat_raw": int(r_rz[i]),
                             "seed": s})
        diag.append(fold_diag)
        print("fold%d scored: %d ids / %d gal / %d q" % (k, a, b, c), flush=True)

    report["equivalence_diagnostic"] = {
        "claim": "with both branches unit-normalised and equal weights, cosine of the "
                 "concatenation z=[g;l]/sqrt(2) equals 0.5*cos(g)+0.5*cos(l)",
        "per_fold": diag,
    }

    # ---------------- metrics per method ----------------
    NQ = sum(EXPECTED[k][2] for k in range(5))
    for row in rows:
        assert 0 <= row["qidx"] < NQ
    def collect(key):
        """(n_queries_total, 3 seeds) matrix of rank per query, keyed by qidx."""
        rk = np.zeros((NQ, len(SEEDS)), dtype=np.int64)
        ids = [None] * NQ
        folds = np.zeros(NQ, dtype=np.int64)
        for row in rows:
            si = SEEDS.index(row["seed"])
            rk[row["qidx"], si] = row[key]
            ids[row["qidx"]] = row["identity"]
            folds[row["qidx"]] = row["fold"]
        assert all(x is not None for x in ids), "missing query rows"
        return rk, np.array(ids), folds

    methods = {"global": "rank_global", "local": "rank_local", "fusion": "rank_fusion",
               "max": "rank_max", "concat_cos": "rank_concat_cos",
               "concat_raw": "rank_concat_raw"}
    metrics = {}
    rk_store = {}
    for name, key in methods.items():
        rk, ids, folds = collect(key)
        rk_store[name] = (rk, ids, folds)
        if name == "local":
            r1 = [r1_of(rk[:, 0])] * len(SEEDS)          # seed-invariant
        else:
            r1 = [r1_of(rk[:, si]) for si in range(len(SEEDS))]
        metrics[name] = {
            "rank1_per_seed": {str(s): r1[i] for i, s in enumerate(SEEDS)},
            "rank1_mean_over_seeds": float(np.mean(r1)),
            "mrr": float(np.mean([mrr_of(rk[:, si]) for si in range(len(SEEDS))])),
            "macro_rank1": float(np.mean([macro_of(rk[:, si], folds, ids)
                                          for si in range(len(SEEDS))])),
            "seed_invariant": name in ("local",),
        }
    report["metrics"] = metrics

    # ---------------- reproduction gate ----------------
    gate = {}
    for s in SEEDS:
        gate["global_s%d" % s] = abs(metrics["global"]["rank1_per_seed"][str(s)] - FROZEN_GLOBAL[s]) < TOL
        gate["fusion_s%d" % s] = abs(metrics["fusion"]["rank1_per_seed"][str(s)] - FROZEN_FUSION[s]) < TOL
    gate["local"] = abs(metrics["local"]["rank1_per_seed"]["42"] - FROZEN_LOCAL) < TOL
    report["reproduction_gate"] = {"checks": gate, "all_pass": bool(all(gate.values())),
                                   "reference": "CFF_EXTERNAL_PRIMARY_EVALUATION_RESULT.json"}
    if not all(gate.values()):
        report["STOP"] = "harness does not reproduce the frozen numbers; no new result is reported"
        json.dump(report, open(os.path.join(OUT, "fusion_baselines.json"), "w",
                               encoding="utf-8"), ensure_ascii=False, indent=1)
        raise SystemExit("REPRODUCTION GATE FAILED: %s" % gate)

    # ---------------- paired cluster bootstrap ----------------
    clusters = []
    rk_any, key_ids, key_folds = rk_store["global"]
    groups = {}
    for j, (i, f) in enumerate(zip(key_ids, key_folds)):
        groups.setdefault((f, i), []).append(j)
    for (f, i), idx in groups.items():
        entry = {"identity": i, "fold": f, "n_queries": len(idx)}
        for name in methods:
            rk = rk_store[name][0]
            entry["r1_" + name] = [float(np.mean(rk[idx, si] == 1)) for si in range(len(SEEDS))]
        clusters.append(entry)
    assert sum(c["n_queries"] for c in clusters) == 1104

    comparisons = [("max", "fusion"), ("max", "global"), ("max", "local"),
                   ("fusion", "global"), ("concat_cos", "fusion")]
    deltas = {}
    for a_name, b_name in comparisons:
        boot, lo, hi = bootstrap_delta(clusters, "r1_" + a_name, "r1_" + b_name)
        point = float(np.mean([np.mean(np.array(c["r1_" + a_name]) - np.array(c["r1_" + b_name]))
                               for c in clusters]))
        # query-weighted point estimate, matching the bootstrap statistic
        w = np.array([c["n_queries"] for c in clusters], dtype=np.float64)
        A = np.array([c["r1_" + a_name] for c in clusters]); B = np.array([c["r1_" + b_name] for c in clusters])
        point_qw = float(np.mean(((A - B) * w[:, None]).sum(axis=0) / w.sum()))
        deltas["%s_minus_%s" % (a_name, b_name)] = {
            "delta_pp": point_qw * 100.0,
            "ci95_pp": [lo * 100.0, hi * 100.0],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "positive": bool(point_qw > 0),
        }
    report["paired_bootstrap"] = deltas

    # per-fold direction, descriptive
    fold_dir = {}
    for k in range(5):
        m = key_folds == k
        rk_m = rk_store["max"][0][m]
        rk_f = rk_store["fusion"][0][m]
        fold_dir["fold%d" % k] = {
            "n_identities": EXPECTED[k][0],
            "max_minus_fusion_pp": float(np.mean(rk_m == 1) - np.mean(rk_f == 1)) * 100.0,
        }
    report["fold_direction_max_vs_fusion"] = fold_dir

    # rescue / damage, seed 42, descriptive
    rk_m = rk_store["max"][0][:, 0]; rk_f = rk_store["fusion"][0][:, 0]
    report["rescue_damage_max_vs_fusion_s42"] = {
        "rescued": int(np.sum((rk_m == 1) & (rk_f != 1))),
        "damaged": int(np.sum((rk_m != 1) & (rk_f == 1))),
        "neutral": int(np.sum((rk_m == 1) == (rk_f == 1))),
        "n_queries": int(len(rk_m)),
    }

    # per-query ranks, for reproducibility of every number above
    csv_path = os.path.join(OUT, "per_query_ranks.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("qidx,fold,identity,seed,rank_global,rank_local,rank_fusion,rank_max,"
                "rank_concat_cos,rank_concat_raw\n")
        for r in sorted(rows, key=lambda x: (x["qidx"], x["seed"])):
            f.write("%d,%d,%s,%d,%d,%d,%d,%d,%d,%d\n"
                    % (r["qidx"], r["fold"], r["identity"], r["seed"], r["rank_global"],
                       r["rank_local"], r["rank_fusion"], r["rank_max"],
                       r["rank_concat_cos"], r["rank_concat_raw"]))
    print("wrote", csv_path)

    json.dump(report, open(os.path.join(OUT, "fusion_baselines.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n== summary ==")
    for name in ("global", "local", "fusion", "max", "concat_cos"):
        print("  %-11s R1 %.4f" % (name, metrics[name]["rank1_mean_over_seeds"]))
    for k, v in deltas.items():
        print("  %-22s %+6.2f pp  CI [%+6.2f, %+6.2f]" % (k, v["delta_pp"], *v["ci95_pp"]))
    print("\nwrote", os.path.join(OUT, "fusion_baselines.json"))


if __name__ == "__main__":
    main()
