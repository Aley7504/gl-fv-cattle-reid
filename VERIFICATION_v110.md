# What was verified locally for v1.1.0

Run on 2026-11-30, on the author's workstation, against the files in this repository. No experiment was
re-run; every check reads an archived artefact.

| # | Check | Result |
|---|---|---|
| 1 | Registry row and family count | 116 rows, 16 families, no blank Holm cell |
| 2 | Registry datasets | CFF, Farm, H2025, ReCowGnition — all four present |
| 3 | Farm 528 manifest row count | 528 rows; absolute path columns removed |
| 4 | Farm-480 manifest | 480 rows = 40 clips × 12; gallery 240 / query 240; clips 033–036 absent |
| 5 | Byte-identical duplicate evidence | 4 pairs × 12 frames, `sha256_retained == sha256_excluded` for every row (48/48) |
| 6 | Farm-480 archive | 480 JPEG + manifest; SHA-256 recorded in `SHA256SUMS_farm480.txt` |
| 7 | Manual annotation record | 554 rows, 56 repeat-annotation rows; image column now dataset-relative (554/554 rewritten) |
| 8 | Per-query file size | `h2025_per_query_ranks.csv`, 8,910 rows = 3 regimes × 2,970 |
| 9 | **Recomputation from per-query ranks** | g1: global 31.2121 %, fusion 37.1044 %, gain 5.8923 pp; g3: 37.3401 / 50.6397 / 13.2997; full: 39.7306 / 55.2189 / 15.4882 — matches the registry and the manuscript |
| 10 | Registry vs recomputation | `E03_E03` g1 contrast 5.892256 pp = the recomputed 5.8923 pp |
| 11 | Code compiles | every `.py` in `code/` compiles; `h2025_common` imports and resolves `ROOT` to the repository root |
| 12 | Path hygiene | 0 absolute working paths, 0 credential literals, 0 reviewer/response files in the package |
| 13 | Zenodo identifiers | both records fetched from the public API; version chains and concept DOIs match `CHANGELOG.md` |
| 14 | Package integrity | 198 files in `checksums.sha256`; release zip 30.6 MB built from the working tree |

What is **not** verified here, by design: the DOIs do not exist yet (drafts are not created), the Farm
redistribution permission is not confirmed, and the AI-disclosure wording is not final. Those are author items
in `RELEASE_GATE.md`.
