# evidence/

Contrast-level tables, grouped by the question they answer. Each folder holds the file the paper's claim is
read from; the configuration class is in `docs/CONFIG_MATRIX.md` and the registry family is in
`registry/E12_STATISTICAL_REGISTRY_FINAL.csv`.

| Folder | Question | Key files |
|---|---|---|
| `encoding/` | Is Fisher-vector encoding worth more than max-pooling on identical descriptors, and what happens when the descriptor budget shrinks? | `E10_same_source_encoding_results.csv` (D1, D2), `E10_descriptor_count_results.csv` |
| `fusion/` | Which fusion rule and weight produce the reported gain? | `E06_fusion_strategy_results.csv`, `E06_query_predictions.csv`, `E04_Recow_alpha_sweep.csv` |
| `correction_damage/` | Of the fused gain, how much is rescue of a wrong global answer and how much is harm? | `E07_rescue_harm_results.csv`, `E07_headroom_results.csv`, `E07_joint_correctness_results.csv` |
| `cross_session/` | Does the gain survive a session change (ReCowGnition, I_ALL and I_CS)? | `E07_cross_session_analysis.csv`, `E06_recow_backbone_raw.csv` |
| `degradation/` | Do the nine controlled corruptions change the fusion gain? | `E09_main_results_v2.csv`, `E09_bootstrap_results_v2.csv`, `E09_corruption_manifest.csv` |
| `annotations/` | What did the manual pose/occlusion annotation record, and how consistent is it? | `E09_EXT_pose_occlusion_annotation_completed.csv` (554), `…_qc_repeat.csv` (56), `…_provenance.json` |
| `edge/` | Does the ARM board reproduce the host numbers, and at what cost? | `E11_EDGE_FINAL_NUMERICAL_PARITY.csv`, `E11_EDGE_FINAL_GLOBAL_SUMMARY.csv` |

Conventions:

* Percentages are percentage points (`_pp`), computed from per-query ranks, never from rounded displays.
* A `_v2` file supersedes its `_v1` counterpart; superseded intermediates are not shipped.
* The annotation CSV carries dataset-relative image names only; the images themselves are not redistributed.
