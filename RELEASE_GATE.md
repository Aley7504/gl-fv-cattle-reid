# Release gate — what must be true before anything is published

Status: **local preparation complete, publication blocked.** Nothing has been uploaded or published from this
workspace. Every item below is either verified locally (with the command that verified it) or marked as
requiring the authors.

---

## 1. Third-party data and weight licences

| Asset | Licence | Verified how | Status |
|---|---|---|---|
| HesAffNet / HardNet++ code (`third_party/local_fv/`) | upstream licence of the Norppa reference implementation | provenance note kept in place; code vendored, not relicensed | **needs author confirmation** that redistribution is permitted |
| Hessian-affine weights (AffNet, OriNet, HardNet++) | upstream | **not redistributed**; `code/LOCAL_WEIGHTS.md` gives provenance and expected hashes | OK — excluded by design |
| Holstein2025 source images | upstream dataset terms | not redistributed; only manifests, codebook, derived features | OK |
| DCFuseViT comparator code/weights | authors' public repository | referenced, not redistributed; stated in the Data Availability text | OK |
| Farm frames | CC BY-NC 4.0 | `DATA_LICENSE.md` | see item 2 |

## 2. Farm image publication authorisation

The frames were recorded with the farm owner's permission. **Only the authors can confirm that this permission
covers public redistribution of derived frames.** Until it is confirmed:

* `farm480/farm_frames_480.zip` stays local and is **not** uploaded;
* the Zenodo Farm draft may be prepared but not published;
* if the permission covers research use only, the record must switch to a contact-based access statement and
  ship the manifest + hashes only.

Status: **blocked on author confirmation.**

## 3. Sensitive information in the public package

Scanned the whole package (excluding `third_party/`, `artifacts/`, `dist/`):

| Pattern | Result |
|---|---|
| `C:\Users\…`, drive-letter working paths, personal folder names | 0 remaining after sanitisation (see `CHANGELOG.md`, "portability") |
| API keys, tokens, passwords, SSH material | 0 in the package; the Zenodo uploader scripts were moved to `_ops_publish/` and read `ZENODO_TOKEN` from the environment only |
| Reviewer reports, response letters, cover letter, closure matrix, language restoration list, submission checklist | 0 files present |
| Internal agent transcripts, audit reports, superseded intermediates | 0 files present |
| Absolute paths in manifests | dropped (`image_path`, `roi_path`); relative columns kept |
| Absolute paths in the annotation record | rewritten to `ReCowGnition/<file>` (554 + 56 rows) |

## 4. File hashes

`checksums.sha256` covers every tracked file in the package; `ARTIFACTS.sha256` covers the large archives that
are not tracked by git (`artifacts/farm_frames_528.zip`, `release/farm480/*`). Both are regenerated as the last
step before commit, and verification is `sha256sum -c`.

## 5. Reproduction entry points

Every command in `docs/REPRODUCE.md` was checked against the files that exist in this package: the script is
present, its input artefact is present, and the output path it writes is the one the manifest names. Scripts
that need the external study tree (H2025 descriptors, edge exports) state the environment variable that must be
set; they cannot run from the package alone, and the docs say so.

## 6. Scientific claims vs archived evidence

Each headline claim maps to a registry family and to a file in `evidence/`:

| Claim in the paper | Registry family | File |
|---|---|---|
| Fusion gain at g1 over global | `E03_E03` | `results/h2025_per_query/` |
| FV encoding worth more than MP on identical descriptors | `E10_SAME_SOURCE` | `evidence/encoding/E10_same_source_encoding_results.csv` |
| Fusion gain shrinks as coverage grows | `E03_E03` | `results/absolute_r1_from_frozen.json` |
| No degradation-induced interaction | `RI18` | `evidence/degradation/E09_main_results_v2.csv` |
| Buffering, not rescue | `E10_H2025_BUFFERING`, `E10_CFF_BUFFERING` | `evidence/encoding/E10_descriptor_count_results.csv` |
| Region controls contradict a face-pixel account | `Farm_dedup_*` | `results/farm_roi_rule_comparison.json` |
| Cross-session interval crosses zero | (ReCowGnition rows) | `evidence/cross_session/E07_cross_session_analysis.csv` |

Status: mapping complete; no claim in the manuscript lacks a file, and no file in `evidence/` is cited as
supporting a claim it does not contain.

---

## Sign-off

| Item | Who | State |
|---|---|---|
| Farm redistribution permission | author | ☐ pending |
| Third-party licence for `third_party/local_fv/` | author | ☐ pending |
| Public scope (what may be public at all) | author | ☐ pending |
| Zenodo token for draft creation | author | ☐ pending |
| AI-use statement wording | author | ☐ pending |

Nothing is published until all five are ticked. The gate is re-checked once, immediately before upload.
