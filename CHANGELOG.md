# Release notes — gl-fv-cattle-reid

All versions are archived under the Zenodo concept DOI **10.5281/zenodo.23531193**. Each version below
has its own version DOI; the GitHub tag of the same name points at the commit that produced it.

| Version | Date | Zenodo DOI | GitHub tag | Content |
|---|---|---|---|---|
| 1.0.0 | 2026-10-21 | 10.5281/zenodo.23531194 | v1.0.0 | code, splits, codebook, three MobileNetV2 checkpoints, result files behind Tables 3–6 |
| 1.0.1 | 2026-10-22 | 10.5281/zenodo.23551861 | v1.0.1 | manifest and provenance fixes |
| 1.0.2 | 2026-10-22 | 10.5281/zenodo.23556297 | v1.0.2 | result-file regeneration after the duplicate-clip correction |
| 1.0.3 | 2026-10-22 | 10.5281/zenodo.23557354 | v1.0.3 | farm evaluation of the deployed configuration |
| 1.0.4 | 2026-10-22 | 10.5281/zenodo.23557560 (untitled) | v1.0.4 | ROI-rule comparison; same record also carries the v1.0.3 archive |
| 1.0.5 | 2026-10-22 | 10.5281/zenodo.23557711 | v1.0.5 | figure-7 alignment data; README corrections |
| 1.0.6 | 2026-10-22 | 10.5281/zenodo.23585335 | v1.0.6 | measured pipeline cost, PCA/GMM sensitivity, EfficientNetV2-S arm, SIFT baseline, comparator scripts |
| 1.0.7 | 2026-10-23 | — (GitHub only) | v1.0.7 | CFF EfficientNetV2-S arm, CFF coverage-ladder intervals, H2025 per-query ranks |
| 1.0.8 | 2026-10-27 | 10.5281/zenodo.23680138 | v1.0.8 | scripts and outputs for Supplementary Tables S8–S10; fusion-rule outputs |
| **1.1.1** | **2026-11-30** | **10.5281/zenodo.24673515** | **v1.1.1** | **figure sources: architecture plate replaced by the draw.io vector export and the 600 dpi raster used in the manuscript** |
| **1.1.0** | **2026-11-30** | **10.5281/zenodo.24669151** | **v1.1.0** | **revision assets: statistical registry, evidence tables, annotation records, edge/ARM parity, figure sources, Farm-480 correction** |

## 1.1.1 — figure-source correction (published 2026-11-30)

One defect in the v1.1.0 archive is corrected. Nothing else changes: no data file, no script, no result
file and no metadata other than the version, the DOI references and this note. No experiment was re-run and
no number in the manuscript is affected.

### Fixed — `figures/Figure1_architecture.*`

* `figures/Figure1_architecture.pdf` was a 46,747-byte raster-backed rendering produced by a plotting
  backend, not the drawing the plate was made in. It is replaced by the 2,227,555-byte vector export of the
  draw.io source (`diagrams.net` creator, `pdf-lib` producer, single 1423 x 708 pt page, 186 vector paths,
  selectable text). The plate can now be enlarged without loss.
* `figures/Figure1_architecture.png` was a 407,523-byte raster that did not match the image embedded in the
  manuscript. It is replaced by the 600 dpi export that is byte-identical to the manuscript image
  (5452 x 2474 px, 2,757,618 bytes, SHA-256 `8f95d573…`).
* `figures/Figure1_architecture.drawio` is new: the editable drawing both exports come from (with its three
  photographs embedded, no external references), so the plate can be re-exported at any scale.
* `docs/FIGURE1_PROVENANCE.md` records how both exports were produced and how to regenerate them from the
  draw.io source.

The v1.1.0 record stays public and unmodified. `ARCHIVE_MANIFEST_v110.csv` and `checksums.sha256` are
regenerated for this release; the manifest keeps its original filename so that references to it in the
v1.1.0 notes and in the manuscript's internal records remain resolvable.

## 1.1.0 — revision release (published 2026-11-30)

Prepared for the major revision of the manuscript. No new experiments, no retraining and no feature
re-extraction were performed for this release: every file listed here was produced during the study and
is deposited as it was verified.

### Added — statistical evidence

* `registry/E12_STATISTICAL_REGISTRY_FINAL.csv` — all 116 tests in 16 planned families, with raw and
  Holm-adjusted p-values, cluster counts, test method, verification status and a pointer to the source
  file and row for each test. This is the file behind every p-value quoted in the manuscript and the
  supplement.
* `code/stats/` — the scripts that build the registry and recompute the number tables from the frozen
  per-query ranks.

### Added — evidence tables

* `evidence/encoding/` — same-source FV vs MP encoding contrasts (D1, D2) and the descriptor-count sweep.
* `evidence/fusion/` — fusion-rule comparison (Global / Local / fused / max), weight regimes and the
  per-query predictions behind them.
* `evidence/correction_damage/` — rescue/harm decomposition and headroom accounting by contrast.
* `evidence/cross_session/` — ReCowGnition cross-session analysis under I_ALL and I_CS.
* `evidence/degradation/` — controlled corruption manifest, main and bootstrap results, descriptor
  statistics under degradation.
* `evidence/annotations/` — the manual pose/occlusion annotation record (554 images), its 56-image
  repeat-annotation quality check, category counts, consistency table and provenance note. Annotated by
  the author; no automated annotation was used.
* `evidence/edge/` — ARM-board deployment scripts, numerical-parity tables against the host reference,
  cached-fusion retrieval and the edge evidence registry.

### Added — figures

* `figures/` — the evaluation-design plate (PNG/SVG/drawio), the architecture plate (PDF/PNG), the
  restored qualitative rank-behaviour plate, the per-figure data files (Figures 3, 4, 7) and the
  case-verification table for the qualitative plate.

### Added — Farm data correction (separate record)

* 480-frame correction of the farm dataset: clips `033`–`036` removed as byte-identical duplicates of
  `029`–`032`; 40 unique clips, 480 frames, 240 gallery and 240 query. See
  `docs/FARM_CORRECTION_NOTE.md`.

### Changed — documentation

* `README.md` rewritten around the four data sources and the three evidence configurations.
* `docs/PROTOCOLS.md`, `docs/CONFIG_MATRIX.md`, `docs/REPRODUCE.md`, `ENVIRONMENT.md` added.
* `CITATION.cff` corrected: the previous file cited a v1.0.4-era DOI and omitted the concept DOI.
* Publication tooling (`zenodo_*.py`) moved out of the repository; it is not part of the released package.

### Changed — portability of the scripts

* Every absolute path constant that referred to the authors' working machine is now resolved from an
  environment root: `GLFV_ROOT` (repository root, the default), `GLFV_EXTERNAL_ROOT` (the parent directory
  holding the study tree), and the per-tree overrides `H2025_ROOT`, `H2025_DATA_ROOT`, `H2025_REF_ROOT`,
  `H2025_FORBID`, `GLFV_H2025_ROOT`, `GLFV_ARCHIVE_ROOT`, `GLFV_MODELS_ROOT`.
* The manifest columns that carried absolute source paths are dropped; the relative path column remains.
* **No numerical change**: only string constants, one dead `sys.path` insert and comment text were touched.
  Every script still compiles, and the result files are untouched.

### Not included, by design

Reviewer reports and response letters, the cover letter, the reviewer closure matrix, the language
restoration list, the submission checklist, internal agent transcripts and audit reports, credentials and
absolute local paths are **not** part of any public release.

### DOI status

Published 2026-11-30. This release: **10.5281/zenodo.24669151** (concept 10.5281/zenodo.23531193). The
Farm-480 correction is a separate record: **10.5281/zenodo.24669177** (concept 10.5281/zenodo.23529141).
The previous version (v1.0.8, 10.5281/zenodo.23680138) and the 528-frame farm record
(10.5281/zenodo.23529142) remain public and unchanged.
