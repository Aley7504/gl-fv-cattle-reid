# Global–Local Fisher Vector Fusion for Cattle Face Re-Identification

Code, frozen artefacts and result files accompanying the manuscript

> **Global–Local Fisher Vector Fusion for Cattle Face Re-Identification: Complementarity and Performance Boundaries**
> Baipuhan Lü, Wei Liang\*
> School of Mechanical Engineering, Changchun University of Science and Technology, Changchun, China

This repository contains everything needed to re-derive the reported numbers, except the source images of
the public datasets (see **Data** below).

**Archived releases**

| What | Version | DOI |
|---|---|---|
| Code and frozen artefacts | **v1.1.1** (current) | [10.5281/zenodo.24673515](https://doi.org/10.5281/zenodo.24673515) |
| Code and frozen artefacts | v1.1.0 (previous) | [10.5281/zenodo.24669151](https://doi.org/10.5281/zenodo.24669151) |
| Code and frozen artefacts | v1.0.8 (superseded) | [10.5281/zenodo.23680138](https://doi.org/10.5281/zenodo.23680138) |
| Concept DOI for all code versions | — | [10.5281/zenodo.23531193](https://doi.org/10.5281/zenodo.23531193) |
| Farm frames, 528-frame record | v1.0.0 | [10.5281/zenodo.23529142](https://doi.org/10.5281/zenodo.23529142) |
| Farm frames, 480-frame correction | **v1.1.0** | [10.5281/zenodo.24669177](https://doi.org/10.5281/zenodo.24669177) |

Version history, per-version DOIs and what changed in each release: `CHANGELOG.md`.

---

## What is here

| Path | Contents |
|---|---|
| `code/` | The evaluation pipeline as frozen for the paper: global training, Hessian-affine/HardNet description, Fisher-Vector encoding, scoring, H2 evaluation, bootstrap inference, and the post-hoc audit scripts (absolute metrics, ablations, absolute CIs, farm detector diagnosis, farm strata reconciliation, farm ROI-rule comparison, fusion baselines). |
| `code/stats/` | Scripts that build the statistical registry and recompute the number tables from frozen per-query ranks. |
| `code/edge/` | ARM-board deployment and numerical-parity scripts: global-path parity against the host reference, timing, cached-fusion retrieval. |
| `configs/` | Frozen Fisher-Vector codebook (PCA-32 / GMM-16, `whiten=False`, 1024-D) and its provenance metadata. |
| `splits/` | The custom 56/8/16 identity partition of the filtered Holstein2025 subset, and the ten frozen gallery realizations. |
| `models/` | Three frozen MobileNetV2-ArcFace global checkpoints (seeds 42/43/44, 128-D, 112x112) with their configs, and the EfficientNetV2-S arm (training records, per-epoch history, holdout embeddings; the 82 MB weights are regenerable with `code/stage_e_train_global_effnetv2.py`). |
| `registry/` | `E12_STATISTICAL_REGISTRY_FINAL.csv` — all 116 tests in 16 planned families, with raw and Holm-adjusted p-values, cluster counts and a source pointer per row. |
| `evidence/` | The contrast-level tables behind the paper's claims, grouped by question: `encoding/`, `fusion/`, `correction_damage/`, `cross_session/`, `degradation/`, `annotations/`, `edge/`. |
| `figures/` | Figure sources: the evaluation-design plate (PNG/SVG/drawio), the architecture plate (draw.io vector PDF plus the 600 dpi raster used in the manuscript — see `docs/FIGURE1_PROVENANCE.md`), the restored qualitative rank-behaviour plate, per-figure data (Figures 3, 4, 7) and the case-verification table. |
| `results/` | Machine-readable outputs behind the tables: absolute metrics, ablations, bootstrap CIs, the H2025 cross-split duplicate audit with its visual review sheet, the farm evaluation of the **deployed** configuration, the same evaluation under the detector configuration kept for diagnosis, the detector failure-mode diagnosis, farm strata reconciliation, ROI-rule comparison, measured pipeline cost, PCA/GMM sensitivity, EfficientNetV2-S backbone arm, SIFT + Fisher Vector baseline, comparator results and `results_summary.csv`. |
| `manifests/` | `h2025_clean_manifest.csv` (per-image manifest of the filtered H2025 subset: identity, capture date from the source filename, gallery/query role, SHA-256, source clip) and `farm_manifest_528.csv` (the original 528-frame manifest, kept for continuity). |
| `third_party/` | Vendored HesAffNet/HardNet++ PyTorch code (see provenance note inside). Not written by the authors. |
| `artifacts/` | `farm_frames_528.zip` — the 528 original farm frames plus manifest. **Not tracked by git**; archived on Zenodo as three part archives. |
| `docs/` | `PROTOCOLS.md` (the four data sources), `CONFIG_MATRIX.md` (the three evidence configurations), `REPRODUCE.md` (entry points), `FARM_CORRECTION_NOTE.md`, `PORTING.md`. |

---

## The three evidence configurations

Every number in the paper comes from exactly one of three configurations. They are **not interchangeable**,
and no value is ever carried from one into another.

| Configuration | What it means | Where it is used |
|---|---|---|
| **A — historical frozen** | Files produced and sealed during the study; nothing recomputed. | Main H2025 contrasts, CFF five-fold, ReCowGnition cross-session, farm single-session. |
| **B — retrained** | A new backbone trained under a stated protocol with its own seed set and selection rule. | EfficientNetV2-S arm (H2025, CFF), DCFuseViT comparator, ConvNeXt/DINOv3 arm. |
| **C — same-source re-encoding** | Descriptors are frozen; only the encoder, the fusion rule or the codebook changes. No image is re-read by a network. | FV vs MP encoding ablation, fusion-rule and weight experiments, PCA/GMM sensitivity, descriptor-count sweep. |

`docs/CONFIG_MATRIX.md` lists, for each experiment, which configuration it belongs to, what is frozen, what
varies and which family in the statistical registry it feeds.

---

## Data

| Source | Acquisition | Access |
|---|---|---|
| **H2025** | Filtered subset of the public Holstein2025 release; 56/8/16 identity partition (train / inner validation / holdout). | Images from the original release; this repository redistributes the split manifests, the per-image manifest, the codebook and derived features — **not** the images. |
| **CFF** | Cows Frontal Face Dataset, five-fold identity-disjoint protocol over 256 identities, 768 gallery and 1,104 query images. | Zenodo, DOI [10.5281/zenodo.10535934](https://doi.org/10.5281/zenodo.10535934). Not mirrored here. |
| **ReCowGnition** | Cross-session protocol with two evaluation regimes (I_ALL, I_CS). | Per-query and contrast tables in `results/` and `evidence/cross_session/`. |
| **Farm** | One acquisition session in Jilin Province, China; one manually verified identity per clip. Original release: 44 clips / 528 frames. Analysed set: **40 unique clips / 480 frames** (240 gallery, 240 query) after removing four byte-identical duplicate clips. | Zenodo, DOI [10.5281/zenodo.23529142](https://doi.org/10.5281/zenodo.23529142) (528-frame record, v1.0.0) and the 480-frame correction (v1.1.0). Licence CC BY-NC 4.0 — see `DATA_LICENSE.md`. |

`docs/PROTOCOLS.md` states, for each source, the acquisition conditions, the split logic, the evaluation
protocol, the metrics and the citation.

---

## Environment

```bash
conda create -n glfv python=3.10
conda activate glfv
pip install -r requirements.txt      # torch 2.7.1+cu118, ultralytics 8.4.157, ...
```

The paper's runs used PyTorch 2.7.1+cu118 on a single NVIDIA GPU with TF32 disabled and deterministic
settings; the edge measurements used an ARM board. Seeds are given in the scripts (42/43/44 for the global
branch, 20260917 for the bootstrap). Exact hardware, driver and library versions: `ENVIRONMENT.md`.

---

## Reproducing the numbers

Entry points, in the order a reader would use them, are listed in `docs/REPRODUCE.md`. The short version:

```bash
# main H2025 pipeline: descriptors -> Fisher Vectors -> scores -> paired bootstrap
python code/stage_h_local_descriptors.py --subset holdout_gallery
python code/stage_i_fv_encode.py --encode holdout_query --role primary
python code/h2_evaluation_run.py

# absolute Rank-1 / Macro-Rank-1 / MRR and their identity-cluster CIs
python code/reproduce_absolute_r1.py
python code/absolute_r1_ci.py

# ablations, fusion rules, PCA/GMM sensitivity, SIFT baseline, comparator
python code/ablation_from_frozen.py
python code/run_fusion_baselines.py
python code/stage_d_pca_gmm.py
python code/stage_f_sift.py
python code/p5_comparator/p5c_same_protocol_eval.py
```

The pipeline expects the directory layout used during the study (`ROOT`, `DATA_ROOT` in
`code/h2025_common.py`); `docs/PORTING.md` lists the three constants to point at your local copy. Each
script prints its numbers and writes a JSON file; the published values can be read directly from `results/`.

---

## Licences

* **Code** (`code/`, `configs/`, `splits/`, `models/`, `results/`, `registry/`, `figures/`): MIT — see `LICENSE`.
* **Farm frames and manifests**: CC BY-NC 4.0 — see `DATA_LICENSE.md`.
* **`third_party/`**: governed by the upstream licence of the Norppa reference implementation; see
  `third_party/local_fv/README_PROVENANCE.md`. Do not relicense it under MIT.

---

## Scope and honest limitations

* The H2025 numbers come from a **custom filtered re-analysis** of a public release, not from a
  pre-registered confirmatory analysis. Absolute metrics in `results/` were recomputed from the frozen
  per-query ranks and reproduce the published contrasts exactly.
* The farm evaluation comes from a **single acquisition session**: gallery and query frames of an identity
  come from the same recording, so the contrast measures within-clip discrimination. The deployed
  configuration uses a fixed bottom-centre region of interest and therefore carries **no face detector**;
  `results/farm_roi_rule_comparison.json` reports the two detector-based alternatives measured on the same
  material.
* Four of the 44 original clips were **byte-identical duplicates** of four others. They were labelled as
  separate identities in the original 528-frame record and are removed from the 480-frame correction; the
  duplicate evidence is deposited with that correction. Duplicate clip numbers are recording artefacts, not
  distinct animals.
* The cross-session effect on ReCowGnition is reported with its interval; the interval crosses zero and no
  effect is claimed.
* No on-device latency, energy or thermal measurements were made beyond the timing and parity runs recorded
  in `evidence/edge/`.

---

## Citation

See `CITATION.cff`. If you use the farm frames, please also cite the dataset record.
