# Paper synchronisation after the v1.1.0 release

**Do not apply any of this until both DOIs resolve.** Every change below is textual; none touches a title,
abstract, method, result or figure. The placeholders `{{CODE_DOI}}`, `{{FARM_DOI}}` and `{{SHA}}` are filled
only from `RELEASE_RECORD.md` after publication.

---

## 1. Data Availability Statement (manuscript, paragraph 182)

**Current text**

> Data Availability Statement: The code, frozen splits, codebooks, trained checkpoints and result files are
> archived at Zenodo (doi:10.5281/zenodo.23680138) and on GitHub (latest release tag v1.0.7,
> https://github.com/Aley7504/gl-fv-cattle-reid). … The 528 farm frames are archived at Zenodo
> (doi:10.5281/zenodo.23529142) under CC BY-NC 4.0. …

**New text**

> Data Availability Statement: The code, frozen splits, codebooks, trained checkpoints, the statistical test
> registry and the result files are archived at Zenodo (doi:{{CODE_DOI}}) and on GitHub (release tag v1.1.0,
> commit {{SHA}}, https://github.com/Aley7504/gl-fv-cattle-reid). The H2025 subset analysed here derives from
> the publicly released Holstein2025 dataset [17]; we redistribute the split manifests, the per-image manifest
> of the filtered subset, the cross-split duplicate audit, the frozen Fisher Vector codebook and the derived
> result files, but not the source images. CFF is available from Zenodo (doi:10.5281/zenodo.10535934). The
> analysed farm material — 40 identities, 480 frames — is archived at Zenodo (doi:{{FARM_DOI}}) under
> CC BY-NC 4.0; the earlier 528-frame record (doi:10.5281/zenodo.23529142) is retained, and four of its clips
> are byte-identical duplicates that the correction removes. Farm imagery is also available from the
> corresponding author on reasonable request, subject to the farm owner's permission. The comparator code was
> obtained from its authors' public repository and is not redistributed with this work.

Two substantive changes beyond the DOIs: the sentence now names the statistical registry as archived, and it
states the duplicate-clip correction instead of quoting 528 frames silently.

## 2. References

* The software reference (the archived code release) changes version `v1.0.7` → `v1.1.0` and DOI → `{{CODE_DOI}}`.
* The dataset reference for the farm frames changes to `{{FARM_DOI}}`, version 1.1.0, 40 identities / 480 frames.
* No other reference is touched; numbering is unaffected because both entries keep their position.

## 3. Cover Letter

Add one sentence to the "data and code availability" paragraph:

> The revision assets — the statistical test registry, the contrast-level evidence tables, the manual annotation
> record and the ARM-board parity runs — are archived with the code at doi:{{CODE_DOI}}, and the analysed farm
> material is deposited as a corrected 480-frame version at doi:{{FARM_DOI}}.

The AI-use sentence in the letter is **not** changed here; it follows `AI_USAGE_RECORD.md` §4 once the authors
confirm the wording.

## 4. Response to Reviewers

Where a response says the code is available at the previous tag, replace with:

> Code and all revision assets are archived at doi:{{CODE_DOI}} (GitHub tag v1.1.0, commit {{SHA}}).

Where a response discusses the duplicate farm clips, add:

> The corrected 480-frame record is deposited at doi:{{FARM_DOI}}; the original 528-frame record is retained and
> the duplicate evidence (per-frame SHA-256) is deposited with the correction.

## 5. Final Submission Checklist

* File list: add the new release artefacts only if they are submitted; otherwise record the DOIs in the
  "research assets" table.
* "Research assets" table: replace `v1.0.8 / 27 Oct 2026` and `v1.0.7` with v1.1.0 + `{{CODE_DOI}}` + `{{SHA}}`.
* Correct the stale counts while editing: marked manuscript is **656 insertions / 625 deletions**, and the
  accept-all paragraph count is **223** (the checklist still says 660 / 607 and 220).
* Supplement stays at 9 pages (frozen).

---

## Execution order (one pass, no iterations)

1. Publish both Zenodo records and push the tag; write `RELEASE_RECORD.md`.
2. Apply §1–§5 with the real values; rebuild the CLEAN and MARKED DOCX + PDFs.
3. Re-verify: accept-all equals CLEAN, 33 equations, 8 figures, 12 tables, no revision author other than
   "Authors".
4. Regenerate the submission package once and freeze it.
