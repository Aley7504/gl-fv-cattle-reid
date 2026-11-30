# Evaluation protocols for the four data sources

Each source answers a different question and uses its own protocol. Numbers are **never** pooled across
sources and never carried from one source into another; a claim in the paper is always tied to one source
and one configuration (see `CONFIG_MATRIX.md`).

---

## 1. H2025 — filtered subset of Holstein2025

**What it is.** A filtered re-analysis of the public Holstein2025 release (Shu et al., 2026). The source
images are **not** redistributed here; only the derived manifests, codebook, features and results are.

**Partition.** Identity-disjoint, fixed: 56 training identities, 8 inner-validation identities, 16 holdout
identities. The split is frozen in `splits/h2025_clean_splits.json` together with its SHA-256, and
`code/h2025_common.py` verifies that hash before any evaluation runs. Checkpoint selection uses
inner-validation mAP only — the holdout identities are never used to choose a checkpoint.

**Protocol.** Three holdout regimes:
* `g1` — one gallery image per identity,
* `g3` — three gallery images per identity,
* `full` — all available gallery images.

Ten frozen gallery realizations (`splits/h2025_gallery_realizations.json`) are evaluated per regime, so a
single split cannot drive a contrast. Each (regime, realization, seed) triple produces per-query ranks that
are archived in `results/h2025_per_query/`; every reported number can be recomputed from that file without
re-reading an image.

**Metrics.** Rank-1, Macro-Rank-1 (mean of per-identity Rank-1), MRR. Intervals come from an
identity-cluster bootstrap (seed 20260917) that resamples **identities**, not queries.

**What is redistributed.** Split manifests, the per-image manifest of the filtered subset
(`manifests/h2025_clean_manifest.csv`, including SHA-256 per image), the cross-split duplicate audit, the
frozen Fisher-Vector codebook, the trained checkpoints and all derived result files.

---

## 2. CFF — Cows Frontal Face Dataset

**What it is.** An independent public dataset (Zenodo, DOI 10.5281/zenodo.10535934), used for replication
under a different acquisition protocol. Not mirrored here; download it from the record.

**Protocol.** Five-fold, identity-disjoint partition over 256 identities. Across the five folds the protocol
holds 768 gallery and 1,104 query images in total, so one training seed yields 1,104 query evaluations and
three seeds yield 3,312 query evaluations. The coverage ladder (one, three and five gallery images per
identity) is evaluated on the same folds with the same codebooks.

**Selection rule.** The inner-validation rule is identical to H2025: checkpoint selection never sees the
evaluation fold.

**Reporting.** The D2 contrast (Global+FV minus Global+MP) is the primary CFF contrast and is registered as
`E03F-D2-CFF-five-fold` in `registry/E12_STATISTICAL_REGISTRY_FINAL.csv`. The CFF coverage-ladder interval
is reported next to the sealed point estimate; the second-decimal difference between them comes from two
implementations of the identity-cluster bootstrap, not from a different estimand.

---

## 3. ReCowGnition — cross-session evaluation

**What it is.** A public cattle re-identification resource with repeated captures, used here to test whether
the fusion gain survives a session change.

**Protocol.** Two regimes:
* `I_ALL` — all sessions pooled at evaluation time,
* `I_CS` — cross-session: gallery and query come from different sessions.

**Metrics.** The same Rank-1 family as above, plus the rescue/harm decomposition against the better single
branch. Per-source contrast tables are in `evidence/cross_session/`; the session-level summary is
`results/E07_cross_session_analysis.csv`.

**Claim boundary.** The time-window effect is reported with its interval. The interval crosses zero, so no
effect is claimed. This is stated in the paper and repeated in `README.md`.

---

## 4. Farm — single-session field material

**What it is.** Video recorded in one session at a cattle farm in Jilin Province, China, with a smartphone on
a tripod at the feed bunk, with the farm owner's permission. One manually verified identity per clip.

**Frame extraction.** 12 frames per clip, 560 × 1312 px, 25 fps source. Six frames per identity serve as
gallery and six as query.

**Analysed set.** 40 unique clips / 480 frames (240 gallery, 240 query). The original public record
(v1.0.0, DOI 10.5281/zenodo.23529142) contains 44 clips / 528 frames; clips `033`–`036` are byte-identical
duplicates of `029`–`032` and are removed in the correction (v1.1.0). Duplicate clip numbers are recording
artefacts, **not** distinct animals. Evidence and hashes: `docs/FARM_CORRECTION_NOTE.md`.

**Deployed configuration.** Fixed bottom-centre region of interest, no face detector. Two detector-based
alternatives were measured on the same material and are reported for diagnosis only
(`results/farm_roi_rule_comparison.json`); they are not the deployed configuration.

**Claim boundary.** Gallery and query frames of an identity come from the same recording, so the contrast
measures within-clip discrimination, not cross-day identification. No cross-day claim is made.

**Licence.** CC BY-NC 4.0 (`DATA_LICENSE.md`). Redistribution of the derived frames is subject to the farm
owner's permission; the record states this explicitly.

---

## Metrics, tests and multiplicity

* Rank-1, Macro-Rank-1 and MRR are computed from per-query ranks; no metric is recomputed from a rounded
  percentage.
* Paired contrasts use either exact sign-flip enumeration over the 16 holdout identity clusters (2^16) or an
  identity-cluster bootstrap, as stated per test in the registry.
* Multiplicity is controlled with Holm–Bonferroni **within each planned family**, with the family size fixed
  before the test. The registry records `family_size_planned`, `members_planned`, `members_valid` and
  `members_missing` for every row, so a family that lost a member can be audited.
* A non-significant result is reported as "no statistically supported change", never as equivalence.
