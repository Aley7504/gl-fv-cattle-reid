# registry/

`E12_STATISTICAL_REGISTRY_FINAL.csv` — the single source of truth for every statistical test quoted in the
manuscript and the supplement.

| Column | Meaning |
|---|---|
| `family_id`, `test_id` | planned family and the individual test inside it |
| `dataset`, `protocol`, `backbone`, `condition` | what was evaluated |
| `contrast` | the estimand, in the direction it is reported |
| `effect_pp`, `ci_lo_pp`, `ci_hi_pp` | effect and interval in percentage points |
| `raw_p`, `holm_p` | raw p-value and the Holm–Bonferroni value within the family |
| `family_size_planned`, `members_planned`, `members_valid`, `members_missing` | the multiplicity bookkeeping |
| `n_clusters`, `seed_scope` | resampling unit and seeds |
| `test_method` | exact sign-flip enumeration or identity-cluster bootstrap |
| `role`, `verification` | primary / auxiliary, and how the row was verified |
| `source_file`, `locator`, `note` | where the number comes from, and any caveat |

**116 rows, 16 planned families.** Family sizes are fixed before the test; a family that loses a member is
recorded in `members_missing` rather than silently resized. Rebuilding it with
`code/stats/e12p2b_registry_final.py` must reproduce this file; if it does not, the archive is authoritative.

Do not edit this CSV by hand. A correction is a new row-level change with its own note, and the manuscript text
that quotes the number is updated from it.
