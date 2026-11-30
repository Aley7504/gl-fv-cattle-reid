# Configuration matrix — what may be compared with what

Every number in the manuscript belongs to exactly one configuration. The three configurations differ in
**what was allowed to move**, and a number from one may not be placed next to a number from another, not even
descriptively ("for reference, the retrained arm gives …"). When two configurations must appear in the same
paragraph, the sentence says which is which and why the comparison is not a like-for-like one.

| | **A — historical frozen** | **B — retrained** | **C — same-source re-encoding** |
|---|---|---|---|
| Weights | frozen, sealed during the study | trained for this arm | frozen |
| Images read by a network | no (descriptors reused) | yes | no, except C2 where the frozen model re-reads a corrupted image |
| What varies | nothing | backbone / training protocol | encoder, fusion rule, codebook, descriptor budget, input perturbation |
| Can carry a headline claim | yes | yes, as a separate arm | yes, for the question it isolates |
| Typical sentence | "the fused arm gains 5.89 pp over global at g1" | "the EfficientNetV2-S arm gains 2.42 pp" | "FV encoding is worth 10.44 pp over MP on identical descriptors" |

---

## A — historical frozen

These files were produced and sealed before the revision and were **not** recomputed. They carry the main
claims of the paper.

| Experiment | Registry family | Frozen at | Notes |
|---|---|---|---|
| Main H2025 contrasts (g1 / g3 / full, three seeds, ten realizations) | `E03_E03` | per-query ranks in `results/h2025_per_query/` | the headline table |
| Auxiliary H2025 and farm arms restored from run blocks | `E03_E03aux` | run blocks in `results/` | includes single-seed diagnostics; marked as such |
| Farm, deployed configuration, deduplicated material, fixed crop | `Farm_dedup_fixed_crop` | 240 gallery / 240 query | the deployed setting |
| Farm, same material, full frame | `Farm_dedup_full_frame` | 240 gallery / 240 query | diagnostic counterpart, same material |
| Farm, temporal split (120 / 120) | `Farm_temporal` | frozen split | single-session caveat applies |

## B — retrained

Trained during the study under a stated protocol, each with its own seeds and its own inner-validation
selection. They are reported as separate arms; they never replace an A number.

| Arm | Registry family | Training record | Comparable with |
|---|---|---|---|
| ConvNeXt-Tiny global branch | `E05_RECENT_METHODS` | run records in `results/` | its own MobileNetV2 reference only |
| EfficientNetV2-S global branch (H2025) | `E06_BACKBONE` | `models/efficientnet_v2_s/*_config.json`, `*_history.json` | its own MobileNetV2 reference only |
| EfficientNetV2-S on CFF | `E06_BACKBONE` | `results/P4C_EFFNETV2_*`, `P4B_EFFNETV2_*` | the CFF five-fold A numbers, as a separate arm |
| DCFuseViT comparator, same protocol | `E05_RECENT_METHODS` | `code/p5_comparator/`, `results/P5C_*` | the same-protocol A numbers only |

The retrained arms share the frozen codebook, splits and bootstrap seed with A. That is what makes the
comparison legal — but the arm itself is still reported separately, with its own seed count and its own
selection record.

## C — same-source re-encoding

Descriptors are frozen; only the encoder, the fusion rule, the codebook or the descriptor budget changes. No
network is retrained, and (except C2) no image is re-read.

| Sub-type | Experiment | Registry family | What is held fixed |
|---|---|---|---|
| C1 encoder substitution | Local-FV vs Local-MP on identical descriptors (D1, D2) | `E10_SAME_SOURCE` | descriptors, backbone, split, gallery realization |
| C1 fusion rule | Global / Local / fused / max; weight regimes | `evidence/fusion/`, `E06_fusion_strategy_*` | per-branch scores |
| C1 codebook | PCA/GMM sensitivity, four configurations | `results/stage_d_summary.json` | global branch, splits, statistics |
| C1 descriptor budget | descriptor-count sweep, K = 4…64 | `E10_H2025_DESCRIPTOR_COUNT`, `E10_CFF_KlossLocal`, `E10_CFF_KlossFusion` | features, model, split |
| C1 buffering account | (F_K − F_64) − (L_K − L_64) | `E10_H2025_BUFFERING`, `E10_CFF_BUFFERING` | same features both sides |
| C1 cached order | evaluation order of cached features | `E10_H2025_CACHED_ORDER` | identical inputs, different visiting order |
| C2 input perturbation | nine controlled degradations, robustness interaction | `RI18` | frozen weights; only the input image is corrupted |
| C3 re-ranking of frozen outputs | natural-sharpness strata | `SHARPNESS4` | frozen scores; only the stratum assignment changes |

`SHARPNESS4` is observational by construction: it sorts frozen results by a measured image property and
reports the association. No causal claim is made anywhere in the paper or here.

---

## Rules that are enforced in the files

1. **One family, one configuration.** A registry row always names the family it belongs to; a family never
   mixes configurations. `E03_E03aux` is the only family holding both a three-seed and a single-seed member,
   and each row says which it is.
2. **No cross-family borrowing.** A p-value is quoted only from the row it was computed in. If a contrast is
   needed in a second place, the row is cited, not recomputed.
3. **No baseline transplant.** A retrained arm is compared against the A reference **of its own source**
   (H2025 arm vs H2025 reference; CFF arm vs CFF reference). A farm number never serves as a baseline for an
   H2025 arm.
4. **No silent re-run.** If a file had to be recomputed for the revision, the registry notes it
   (`restored_3seed`, `single_seed_diagnostic`) and the deviation is recorded in the manuscript's response
   documentation. Nothing was recomputed to obtain a different number.
5. **C never substitutes for B.** A same-source re-encoding result answers "what does the encoder contribute",
   not "what would a stronger backbone give". The two are never presented as alternatives.

## Where the mapping is recorded

* `registry/E12_STATISTICAL_REGISTRY_FINAL.csv` — one row per test, with `family_id`, `dataset`, `protocol`,
  `backbone`, `condition`, `test_method`, `role`, `source_file` and `locator`.
* `results/results_summary.csv` — the consolidated table view.
* `evidence/*/` — the per-contrast tables themselves, grouped by the question they answer.
