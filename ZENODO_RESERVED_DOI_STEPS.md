# Zenodo: creating the two new-version drafts and reserving their DOIs

**Executed on 2026-11-30.** Both versions are public:

| Record | Version | DOI | Deposited files |
|---|---|---|---|
| Code and artefacts | 1.1.0 | **10.5281/zenodo.24669151** | `gl-fv-cattle-reid-v1.1.0.zip` (30.56 MB) |
| Farm frames, corrected | 1.1.0 | **10.5281/zenodo.24669177** | `farm_frames_480.zip`, `farm_manifest_480.csv`, `farm_duplicate_evidence.csv`, `SHA256SUMS_farm480.txt`, `FARM_CORRECTION_NOTE.md` |

Downloaded files were re-hashed after publication: 30,563,267 B → `2fd70cbb…0beac` and 100,578,537 B →
`d23aaf65…0cf1e7`, both identical to the local artefacts. The archival zip was built before the DOI back-fill, so
its internal README still shows the "reserved" wording; the repository at tag v1.1.0 carries the final DOIs. This
file is kept as the procedure record for the next version.

**Verified against the Zenodo API on 2026-11-30** (public metadata, no token):

| Record | Deposition id | Version DOI | Concept DOI | Concept recid | Versions |
|---|---|---|---|---|---|
| Code and artefacts | `23680138` | `10.5281/zenodo.23680138` | `10.5281/zenodo.23531193` | `23531193` | 8 (1.0.0 → 1.0.8) |
| Farm frames | `23529142` | `10.5281/zenodo.23529142` | `10.5281/zenodo.23529141` | `23529141` | 1 (1.0.0) |

Both records are public, both keep their history. A "new version" in Zenodo always adds a version to the same
concept record; the old version stays resolvable at its own DOI.

---

## 1. Set the token (never in a file)

```bash
export ZENODO_TOKEN=...        # Zenodo → Settings → Applications → personal access token (deposit:write)
```

## 2. Create the draft from the correct record

```bash
# code / artefacts v1.1.0
curl -s -X POST -H "Authorization: Bearer $ZENODO_TOKEN" \
  https://zenodo.org/api/deposit/depositions/23680138/actions/newversion

# farm 480-frame correction
curl -s -X POST -H "Authorization: Bearer $ZENODO_TOKEN" \
  https://zenodo.org/api/deposit/depositions/23529142/actions/newversion
```

Each call returns `links.latest_draft`. The draft's **reserved DOI is already assigned** and is visible as
`metadata.prereserve_doi.doi` (or `doi` on the draft). Record it verbatim; do not construct it by hand.

Helper in this workspace: `_ops_publish/zenodo_new_version.py` performs exactly these two calls plus a metadata
dump and stops there. It never publishes.

## 3. Fill the draft metadata

| Field | Code record (v1.1.0) | Farm record (v1.1.0) |
|---|---|---|
| version | `1.1.0` | `1.1.0` |
| title | `gl-fv-cattle-reid: fixed-weight global-local Fisher Vector fusion for cattle face re-identification (v1.1.0)` | `Labelled farm cattle-face frames for single-session re-identification evaluation (40 identities, 480 frames)` |
| licence | MIT | CC BY-NC 4.0 **only if** the farm permission covers redistribution |
| related | `isNewVersionOf 10.5281/zenodo.23680138` | `isNewVersionOf 10.5281/zenodo.23529142` |
| description | the v1.1.0 section of `CHANGELOG.md`, verbatim | `docs/FARM_CORRECTION_NOTE.md` §1–§3, verbatim |

## 4. Upload

* Code record: `dist/gl-fv-cattle-reid-v1.1.0.zip` (built from the tag; contains no `artifacts/`, no `dist/`).
* Farm record: `farm_frames_480.zip` only, plus `farm_manifest_480.csv`,
  `farm_duplicate_evidence.csv`, `SHA256SUMS_farm480.txt` if the UI allows several files.

## 5. Write the reserved DOI back — before publishing

| File | Field | Value |
|---|---|---|
| `README.md` | "Archived releases" table, v1.1.0 row | the reserved code DOI |
| `README.md` | Farm 480 row | the reserved farm DOI |
| `CITATION.cff` | `identifiers[0]` (new entry) | the reserved code DOI, `description: "Code and frozen artefacts (v1.1.0)"` |
| `CHANGELOG.md` | v1.1.0 table row | the reserved code DOI |
| manuscript | Data Availability | after publication, see `PAPER_SYNC_v110.md` |

A reserved DOI is **not** a published DOI: it does not resolve until the record is published. The wording
therefore stays "reserved — not yet public" until step 7 completes.

## 6. Do not publish yet

Publication requires the author's explicit authorisation (see `RELEASE_GATE.md`). Creating drafts and reserving
DOIs is allowed; clicking Publish is not.

## 7. After the author authorises — publish, then record

For each record, record in `RELEASE_RECORD.md` (to be filled at that moment, never before):

```
GitHub release URL : https://github.com/Aley7504/gl-fv-cattle-reid/releases/tag/v1.1.0
Git commit SHA     : <from `git rev-parse v1.1.0^{commit}` after push>
Zenodo code DOI    : <reserved DOI, now resolving>
Zenodo farm DOI    : <reserved DOI, now resolving>
Concept DOIs       : 10.5281/zenodo.23531193 / 10.5281/zenodo.23529141
```

Then verify by downloading: the zip opens, `checksums.sha256` verifies inside it, and the DOIs resolve to the
right version. Only after that does `PAPER_SYNC_v110.md` get applied.
