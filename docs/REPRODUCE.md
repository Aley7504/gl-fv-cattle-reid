# Reproducing the numbers, the tables and the figures

Five stages: train → encode → fuse/score → statistics → figures. Every stage reads a frozen artefact and
writes a file; nothing is recomputed in place, and no stage overwrites an archived result.

`ROOT` and `DATA_ROOT` in `code/h2025_common.py` are the only constants that need editing for a local copy
(see `PORTING.md`). The split file is hash-checked at load time.

---

## 1. Train the global branch (configuration B only)

| Goal | Command | Output |
|---|---|---|
| MobileNetV2-ArcFace, seeds 42/43/44 (the archived checkpoints) | `python code/stage_g_train_global.py --seed 42` | checkpoint + `*_config.json` in `models/` |
| EfficientNetV2-S arm, H2025 | `python code/stage_e_train_global_effnetv2.py --seed 42` | weights (82 MB, regenerable) + training record |
| EfficientNetV2-S arm, CFF | `python code/stage_p4b_train_effnetv2.py` | `results/P4B_EFFNETV2_*` |
| DCFuseViT comparator, same protocol | `python code/p5_comparator/p5b_train_baseline.py` | comparator checkpoint + config |

The three MobileNetV2 checkpoints are already in `models/`; retraining is only needed if you want to verify
the training path itself. Training used the settings in `ENVIRONMENT.md`.

---

## 2. Encode (configuration C1 or A, depending on whether the descriptors already exist)

| Goal | Command | Output |
|---|---|---|
| Hessian-affine + HardNet descriptors | `python code/stage_h_local_descriptors.py --subset holdout_gallery` | descriptor files per image |
| Fisher-Vector encoding, primary role | `python code/stage_i_fv_encode.py --encode holdout_query --role primary` | FV per image (1024-D) |
| Scoring against the gallery | `python code/stage_j_scores.py` | per-query scores |
| MP encoding arm (D1/D2 contrasts) | `python code/stage_i_fv_encode.py --encoder mp` | MP descriptors, same budget |

Descriptor budget, codebook path and the missing-descriptor rule are read from `configs/`, not from
defaults. The codebook is fitted on the training pool only; `configs/N2_0_pool256_shared_codebook_meta.json`
records the fit population.

---

## 3. Evaluate and test

| Goal | Command | Output | Registry family |
|---|---|---|---|
| Main holdout evaluation | `python code/h2_evaluation_run.py` | per-query ranks | `E03_E03` |
| Paired bootstrap / sign-flip tests | `python code/h2_statistical_inference.py` | contrast tables | `E03_E03`, `E03_E03aux` |
| Export per-query ranks for external recomputation | `python code/stage_h2025_per_query_export.py` | `results/h2025_per_query/` | — |
| Absolute Rank-1 / Macro-Rank-1 / MRR | `python code/reproduce_absolute_r1.py` | `results/absolute_r1_from_frozen.json` | — |
| Identity-cluster CIs for those metrics | `python code/absolute_r1_ci.py` | `results/absolute_r1_bootstrap_ci.json` | — |
| Ablations (FV necessity, alpha, backbone, coverage) | `python code/ablation_from_frozen.py` | `results/ablation_from_frozen.json` | `E10_SAME_SOURCE`, `E06_BACKBONE` |
| Fusion rules and weight regimes | `python code/run_fusion_baselines.py` | `results/fusion_rule/` | `evidence/fusion/` |
| PCA/GMM sensitivity (four codebooks) | `python code/stage_d_pca_gmm.py` | `results/stage_d_summary.json` | C1 codebook |
| SIFT + Fisher Vector baseline | `python code/stage_f_sift.py` | `results/stage_f_sift_h2025.json` | C1 encoder |
| CFF coverage-ladder interval | `python code/stage_cff_ladder_ci.py` | `results/cff_ladder_ci/` | `E03_E03` |
| Same-protocol comparator evaluation | `python code/p5_comparator/p5c_same_protocol_eval.py`, `p5c_bootstrap.py` | `results/P5C_*` | `E05_RECENT_METHODS` |
| Farm detector diagnosis / ROI rules / strata | `python code/farm_detector_diagnosis.py`, `farm_roi_rule_comparison.py`, `farm_strata_reconciliation.py` | `results/farm_*` | `Farm_dedup_*` |

---

## 4. Rebuild the statistical registry and the number tables

| Goal | Command | Output |
|---|---|---|
| Rebuild the 116-row registry from the frozen per-query files | `python code/stats/e12p2b_registry_final.py` | `registry/E12_STATISTICAL_REGISTRY_FINAL.csv` |
| Recompute the manuscript number table | `python code/stats/e12p2b_numbers.py` | number table + audit CSV |
| Recompute the full-frame farm contrasts | `python code/stats/e12p2b_fullframe_contrasts.py` | farm contrast JSON |

The registry script recomputes Holm–Bonferroni **within each planned family** using the planned family size,
and fails loudly if a family loses a member without a recorded reason. If your rebuild disagrees with the
archived CSV on any row, treat the archive as authoritative and report the discrepancy — do not edit the CSV.

---

## 5. Figures

| Figure (revised numbering) | Command | Data |
|---|---|---|
| Figure 1, architecture | plate supplied as PDF/PNG in `figures/`; no script | — |
| Figure 2, evaluation design | drawio source in `figures/`, exported to PNG/SVG; plate drawn from the protocol description | `figures/data/FIGURE2_layout_collision.json` (layout audit) |
| Figure 3, Δ Rank-1 by coverage | `python code/fig3_build_v3.py` | `figures/data/FIGURE3_DATA.json` |
| Figure 4, coverage / correction–damage | `python code/figures/e12p2_make_figures.py` (writes Fig3, Fig4 and Fig5 from registered CSVs in one pass) | `figures/data/FIGURE4_DATA.json` |
| Figure 5 / 6, qualitative plates | `python code/fig5_build.py` (`fig5_build.py` keeps its original name; it produces the qualitative rank-behaviour plate that is Figure 6 in the revised manuscript) | `figures/Figure6_Case_Verification.csv` |
| Figure 7, efficiency | `python code/fig7_build.py` | `figures/data/FIGURE7_DATA.json` |

Figure files are archival: the `.pdf`/`.svg`/`.tif` next to each plate is what was submitted. Rebuilding a
figure from the same data must reproduce it bit-for-bit at the same backend version; if it does not, the
data file changed, not the figure.

---

## 6. Edge / ARM checks

```bash
python code/edge/board_global_parity.py      # board output vs frozen host tensors
python code/edge/board_final_parity.py       # full gate, per query
python code/edge/board_final_timing.py       # preprocessing and inference timing
```

Expected gate: `max_abs_diff_vs_frozen_host` ≤ 2.4e-06 and cosine 1.0 for every query; the archived run is
`evidence/edge/E11_EDGE_FINAL_NUMERICAL_PARITY.csv`.

---

## What is deliberately not reproducible here

* **Source images.** H2025 and CFF images must be obtained from their own records; this repository ships
  manifests, not pixels.
* **Farm frames beyond the released set.** The 480 released frames are the ones the paper uses.
* **The comparator's training data pipeline.** The comparator code is public; its data preparation is not
  redistributed with this work, and the paper says so.
* **Rejected intermediates.** Superseded files are not part of the release. Where a number changed during the
  revision, the registry and the response documentation say so.
