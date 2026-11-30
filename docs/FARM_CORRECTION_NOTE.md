# Farm frame set — correction note (528 → 480 frames)

**Status:** prepared, **not published**. The correction is a new version of the Zenodo record
`10.5281/zenodo.23529142` (v1.0.0, concept DOI `10.5281/zenodo.23529141`). The v1.0.0 record stays public and
unchanged; nothing is withdrawn.

---

## 1. What was wrong

The v1.0.0 record contains **528 frames from 44 clips** and labels every clip as a separate identity. Four of
those clips are **byte-identical copies** of four other clips: the same 12 JPEG files, same pixel data, same
file size, identical SHA-256. They were produced by a repeated transfer of four source videos, not by
recording four more animals.

Treating them as separate identities inflates the number of "identities" in any retrieval evaluation and lets
a query retrieve its own byte copy from the gallery.

## 2. Evidence

| Pair | Retained clip | Excluded clip | Frames compared | Byte-identical |
|---|---|---|---|---|
| P01 | 029 | 033 | 12 / 12 | yes |
| P02 | 030 | 034 | 12 / 12 | yes |
| P03 | 031 | 035 | 12 / 12 | yes |
| P04 | 032 | 036 | 12 / 12 | yes |

Every frame of a pair matches on SHA-256, not merely by filename. The per-frame hashes, file names and byte
sizes are in `farm_duplicate_evidence.csv` (48 rows: 4 pairs × 12 frames, columns `sha256_retained`,
`sha256_excluded`, `bytes`, `byte_identical`).

Example first row of P01:

```
gallery_00_f0018.jpg  b7c63f2fa3c34eda52244a75ae425fa0fd338cc451cda5c0f31472fe3402a7a7  223,723 bytes
```

## 3. The correction

| | v1.0.0 (528) | v1.1.0 correction (480) |
|---|---|---|
| Clips | 44 | **40** |
| Frames | 528 | **480** |
| Gallery | 264 | **240** |
| Query | 264 | **240** |
| Frames per clip | 12 (6 gallery + 6 query) | 12 (6 gallery + 6 query) |
| Excluded | — | 033, 034, 035, 036 |
| Retained | — | 029, 030, 031, 032 |

Nothing else changes: same extraction, same frame indices, same 560 × 1312 px, same gallery/query roles, same
session label (`S1`), same crop and ROI flags. The 480-frame set is therefore a strict subset of the 528-frame
set — **not a re-extraction**.

## 4. Duplicate clip numbers are not duplicate animals

This distinction matters for how the correction is described:

* Clips `033`–`036` are **recording artefacts**: the same four videos transferred twice under new file names.
  Their content is one animal per clip, already present as `029`–`032`.
* After removal, the material still contains **40 distinct animals**, one identity per clip.
* The correction therefore changes the **recorded identity count** (44 → 40) and the **frame count**
  (528 → 480), and leaves the **physical animals** (40) untouched.

No claim is made here about the four animals whose clips were duplicated; they were always counted once in
the analysis, which is why the paper reports 40 identities.

## 5. Files in the correction

| File | Rows / size | SHA-256 |
|---|---|---|
| `farm_frames_480.zip` | 480 JPEG + manifest, 100.6 MB | `d23aaf65bd84738b3c0c783f836fcf8a0608aff2c26b432785d735c1790cf1e7` |
| `farm_manifest_480.csv` | 480 + header, 17 columns | `3cad944b64c4667f6a946cfdf678b5fd1b3b147c23de29e87471c923ddd1ebb9` |
| `farm_duplicate_evidence.csv` | 48 + header, 10 columns | `cc770ab89aa49b9959c75bd54237b954e5a41e060a2e41b69d38e13647d7ed3a` |
| `SHA256SUMS_farm480.txt` | 3 lines | — |

Manifest columns: `image_relpath`, `video_id`, `identity_id`, `session`, `gallery_query`, `frame_index`,
`timestamp_sec`, `clip_frames`, `clip_fps`, `width`, `height`, `detector_fired`, `laplacian_var`,
`mean_gray`, `multi_cattle_video_level`, `occlusion_video_level`, `sha256`. Paths are relative to the archive
root (`frames/<clip>/<file>.jpg`); the absolute paths of the working machine are removed.

## 6. Licence and authorisation

The v1.0.0 record is licensed **CC BY-NC 4.0**. On 2026-11-30 the authors decided that the correction continues
under the same licence, on the basis that the farm owner's permission covers redistribution of frames derived
from the recorded clips. The correction therefore carries identical terms: non-commercial research use,
attribution, and no attempt to re-identify the farm or the animals beyond the supplied labels.

The archive may therefore be published as CC BY-NC 4.0 once the release itself is authorised; until then it stays
local.

## 7. How the manuscript refers to this

The paper evaluates 40 identities / 480 frames. The Data Availability Statement should cite the correction for
the analysed set and may cite v1.0.0 as the original record. Duplicate clips are recording artefacts, and the
paper states the correction explicitly rather than silently reporting 40.
