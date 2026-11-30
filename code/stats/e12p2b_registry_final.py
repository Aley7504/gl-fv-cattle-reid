# -*- coding: utf-8 -*-
"""E12-PHASE2B Task F/G: final statistical registry.

The Phase2A registry (107 rows, 14 planned families) is frozen and is copied verbatim. One
auxiliary family that the supplement quotes (Table S7, cached-order versus random prefix
selection, 4 caps x 2 metrics) was never registered, because Phase2A did not report it. Its
eight rows are appended from the authoritative source with their own planned size m = 8, so
that every Holm value printed in the manuscript and the supplement can be traced to a
registry row. No existing family is redefined, no p value is recomputed and no family size is
changed.

Outputs
  results/E12_PHASE2B_STATISTICAL_REGISTRY_FINAL.csv
  results/E12_PHASE2B_REGISTRY_AUDIT.json
"""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import csv
import json
import os

ROOT = rGLFV_ROOT
SRC = os.path.join(ROOT, 'E12_PHASE2A', 'results', 'E12_STATISTICAL_FAMILY_REGISTRY_FINAL.csv')
TASKA = os.path.join(ROOT, 'E10', 'results', 'E10F_taskA_tests.csv')
OUT = os.path.join(ROOT, 'E12_PHASE2B', 'results', 'E12_PHASE2B_STATISTICAL_REGISTRY_FINAL.csv')
AUD = os.path.join(ROOT, 'E12_PHASE2B', 'results', 'E12_PHASE2B_REGISTRY_AUDIT.json')


def rd(p):
    with open(p, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh)), fh.seek(0)


with open(SRC, encoding='utf-8-sig', newline='') as fh:
    reader = csv.DictReader(fh)
    fields = reader.fieldnames
    rows = list(reader)

base_n = len(rows)
base_fams = sorted({r['family_id'] for r in rows})

with open(TASKA, encoding='utf-8-sig', newline='') as fh:
    taska = [r for r in csv.DictReader(fh) if r['family'] == 'E10F_S1vsS2']
assert len(taska) == 8, len(taska)

appended = []
for r in taska:
    appended.append({
        'family_id': 'E10_H2025_CACHED_ORDER',
        'test_id': 'E10_S1vsS2_%s_K%s' % (r['metric'], r['K']),
        'dataset': 'H2025',
        'protocol': 'holdout 16 identities',
        'backbone': 'MobileNetV2',
        'condition': 'K=%s' % r['K'],
        'contrast': '%s %s: cached order minus random prefix' % (r['metric'], r['K']),
        'effect_pp': r['effect_pp'],
        'ci_lo_pp': r['ci_lo_pp'],
        'ci_hi_pp': r['ci_hi_pp'],
        'raw_p': r['raw_p'],
        'holm_p': r['holm_p'],
        'family_size_planned': 8,
        'members_planned': 8,
        'members_valid': 8,
        'members_missing': 0,
        'n_clusters': r['n_clusters'],
        'seed_scope': '3 (42;43;44)',
        'test_method': r['test'],
        'role': 'auxiliary',
        'verification': 'copied_from_source_unmodified',
        'source_file': 'E10/results/E10F_taskA_tests.csv',
        'locator': 'family=E10F_S1vsS2, metric=%s, K=%s' % (r['metric'], r['K']),
        'note': ('auxiliary eight-member family registered in Phase2B so that Table S7 is '
                 'traceable; not a redefinition of E10_H2025_DESCRIPTOR_COUNT and not part '
                 'of any multiplicity correction'),
    })

# ---------------------------------------------------------------- integrity checks
checks = []
checks.append(('source_rows_unchanged', base_n == 107))
checks.append(('source_families_unchanged', len(base_fams) == 15))
for r in taska:
    holm = min(1.0, float(r['raw_p']) * 8)
    raw = float(r['raw_p'])
    exp = 1.0 if raw * 8 >= 1.0 else holm
    checks.append(('holm_reproduces_%s_K%s' % (r['metric'], r['K']),
                   abs(float(r['holm_p']) - exp) < 1e-9))
checks.append(('all_cached_order_holm_one', all(float(r['holm_p']) == 1.0 for r in taska)))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
all_rows = rows + appended
with open(OUT, 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for r in all_rows:
        w.writerow(r)

fam_count = {}
for r in all_rows:
    fam_count[r['family_id']] = fam_count.get(r['family_id'], 0) + 1

audit = {
    'source_file': SRC,
    'source_rows': base_n,
    'source_families': len(base_fams),
    'appended_rows': len(appended),
    'appended_family': 'E10_H2025_CACHED_ORDER',
    'appended_source': TASKA,
    'total_rows': len(all_rows),
    'total_families': len(fam_count),
    'family_row_counts': fam_count,
    'blank_holm_rows': sum(1 for r in all_rows if not str(r['holm_p']).strip()),
    'restored_conditions': [
        {'family_id': 'E12_Farm_dedup_full_frame', 'rows': 2, 'family_size_planned': 2,
         'reason': ('Phase2A recorded this condition as not estimable because the cache that was '
                    'checked (features_44_v3.npz) is bit-identical to the fixed-crop cache. The '
                    'un-cropped export is a different file (FarmExternalEval_full/'
                    'features_44_full.npz, 528 frames, 63.45 descriptors per image). Recomputing '
                    'on it reproduces the frozen point estimates exactly (15.6944 and 10.9722 pp) '
                    'and the per-arm ranks (61.5278 / 66.2500 / 77.2222), so both rows are live '
                    'and are quoted in Table S10 as a secondary control.'),
         'cross_check': 'reports/E12_PHASE2B_FARM_CACHE_AUDIT.json'},
    ],
    'minor_stream_difference': [
        {'contrast': 'E12_farm_dedup_fixed_crop fusion - local',
         'registry_raw_p': 0.12840872, 'paired_stats_raw_p': 0.130729,
         'note': ('same contrast, same point estimate and interval; the two values come from '
                  'separate 100,000-draw Monte-Carlo sign-flip runs and neither is significant')},
        {'contrast': 'E12_farm_dedup_full_frame fusion vs global / fusion vs local',
         'registry_raw_p': 0.00002, 'paired_stats_raw_p': 0.00001,
         'note': ('the interval recomputation for the un-cropped cache reproduces both point '
                  'estimates to the fourth decimal and both intervals, but its 100,000-draw '
                  'sign-flip stream gives 1.0e-5 and 9.76e-3 against the frozen 2.0e-5 and '
                  '9.72e-3; the registry and the supplement quote the frozen values, and no '
                  'conclusion changes')},
    ],
    'checks': [{'name': n, 'ok': bool(ok)} for n, ok in checks],
}
with open(AUD, 'w', encoding='utf-8') as fh:
    json.dump(audit, fh, ensure_ascii=False, indent=1)

print(json.dumps(audit, ensure_ascii=False, indent=1))
assert all(ok for _, ok in checks), [c for c in checks if not c[1]]
print('registry written:', OUT)
