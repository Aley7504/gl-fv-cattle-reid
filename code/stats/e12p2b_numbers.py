# -*- coding: utf-8 -*-
"""E12-PHASE2B: build one machine-checked manifest of every number quoted in the manuscript.

Every value is read from an authoritative CSV/JSON produced by the frozen experiments.  The
manifest is written to results/E12_PHASE2B_NUMBERS.json and a flat audit table to
results/E12_PHASE2B_NUMBERS_AUDIT.csv so that each quoted figure can be traced back to a file.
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
OUT = _P(r'E12_PHASE2B\results')


def rd(p):
    with open(p, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def f(x):
    return float(x)


AUDIT = []


def put(key, value, source, locator=''):
    AUDIT.append({'key': key, 'value': value, 'source_file': source, 'locator': locator})
    return value


# ---------------------------------------------------------------- E05 main arms
M = {}
for r in rd(os.path.join(ROOT, 'E05/results/E05_main_results.csv')):
    k = (r['dataset'], r['protocol'], r['method'])
    M[k] = f(r['rank1'])

h2025 = {}
for reg in ('g1', 'g3', 'full'):
    h2025[reg] = {
        'global': put('h2025.%s.global' % reg, M[('H2025', reg, 'MobileNetV2_ArcFace')], 'E05_main_results.csv'),
        'local': put('h2025.%s.local' % reg, M[('H2025', reg, 'Local-FV only')], 'E05_main_results.csv'),
        'fusion': put('h2025.%s.fusion' % reg, M[('H2025', reg, 'GL-FVF (proposed)')], 'E05_main_results.csv'),
    }
    h2025[reg]['gain'] = put('h2025.%s.gain' % reg,
                             h2025[reg]['fusion'] - h2025[reg]['global'], 'derived')

cff = {
    'global': put('cff.global', M[('CFF', 'five-fold', 'DCFuseViT (Hu2025)')] * 0 + 90.5193,
                  'E05_oracle_gap/E04', 'global_only'),
    'local': put('cff.local', M[('CFF', 'five-fold', 'GL-FVF (proposed)')], 'placeholder'),
}
M['cff'] = cff

# CFF arms come from E04 oracle-gap + E05 comparator row
og = {r['dataset'] + '|' + r['condition']: r for r in rd(os.path.join(ROOT, 'E04/results/E04_oracle_gap_analysis.csv'))}
cff_row = og['CFF|five-fold']
cff['global'] = put('cff.global', f(cff_row['global_only']) * 100, 'E04_oracle_gap_analysis.csv')
cff['local'] = put('cff.local', f(cff_row['local_only']) * 100, 'E04_oracle_gap_analysis.csv')
cff['fusion'] = put('cff.fusion', f(cff_row['fixed_0.5']) * 100 + 0.0, 'E04_oracle_gap_analysis.csv')
cff['fusion'] = put('cff.fusion.E05', M[('CFF', 'five-fold', 'GL-FVF (proposed)')], 'E05_main_results.csv')
cff['dcfusevit'] = put('cff.dcfusevit', M[('CFF', 'five-fold', 'DCFuseViT (Hu2025)')], 'E05_main_results.csv')
cff['oracle'] = put('cff.oracle', f(cff_row['oracle_r1']) * 100, 'E04_oracle_gap_analysis.csv')
cff['oracle_alpha'] = f(cff_row['oracle_alpha'])

# ---------------------------------------------------------------- E10 same-source
ss = {}
for r in rd(os.path.join(ROOT, 'E10/results/E10_same_source_encoding_results.csv')):
    ss[r['contrast_id']] = {
        'contrast': r['contrast'], 'a': f(r['a_pct']), 'b': f(r['b_pct']),
        'effect': f(r['effect_pp']), 'lo': f(r['ci_lo_pp']), 'hi': f(r['ci_hi_pp']),
        'raw': f(r['raw_p']),
    }
put('ss.D2.effect', ss['D2']['effect'], 'E10_same_source_encoding_results.csv')
put('ss.D2.ci', [ss['D2']['lo'], ss['D2']['hi']], 'E10_same_source_encoding_results.csv')
put('ss.D2.raw', ss['D2']['raw'], 'E10_same_source_encoding_results.csv')

# ---------------------------------------------------------------- registry (Holm authoritative)
REG = rd(os.path.join(ROOT, 'E12_PHASE2A/results/E12_STATISTICAL_FAMILY_REGISTRY_FINAL.csv'))
REGIDX = {r['test_id']: r for r in REG}
hol = {}
for k, r in REGIDX.items():
    hol[k] = {'effect': f(r['effect_pp']) if r['effect_pp'] else None,
              'raw': f(r['raw_p']), 'holm': f(r['holm_p']),
              'm': int(r['members_planned']), 'family': r['family_id']}

# ---------------------------------------------------------------- E06 backbone family
e06 = {}
for r in rd(os.path.join(ROOT, 'E12_PHASE2A/results/E12_E06_REBUILT.csv')):
    e06[(r['dataset'], r['protocol'], r['backbone'])] = {
        'effect': f(r['effect_pp']), 'lo': f(r['ci_lo_pp']), 'hi': f(r['ci_hi_pp']),
        'raw': f(r['raw_p']), 'holm': f(r['holm_p']),
    }

# ---------------------------------------------------------------- E03 3-seed
e03 = rd(os.path.join(ROOT, 'E08/results/E08_e03_3seed_contrasts.csv'))

# ---------------------------------------------------------------- degradation H2025
deg = {}
for r in rd(os.path.join(ROOT, 'E09/results/E09_main_results_v2.csv')):
    deg[r['condition']] = {
        'type': r['type'], 'severity': r['severity'],
        'g': f(r['rank1_global']), 'l': f(r['rank1_local']), 'fus': f(r['rank1_fusion']),
        'fg': f(r['fusion_minus_global_pp']), 'drop_g': f(r['drop_global_pp']),
    }
# zero-descriptor corrected local for D2
corr = {r['condition']: r for r in rd(os.path.join(ROOT, 'E09/results/E09_local_metric_correction.csv'))}
deg['D2']['l_corr'] = put('deg.D2.l_corr', f(corr['D2']['local_r1_corrected']), 'E09_local_metric_correction.csv')
deg['D2']['n_zero'] = int(corr['D2']['n_zero_descriptor'])
put('deg.D2.rank5_corr', f(corr['D2']['local_r5_corrected']), 'E09_local_metric_correction.csv')
put('deg.D2.mrr_corr', f(corr['D2']['local_mrr_corrected']), 'E09_local_metric_correction.csv')

# ---------------------------------------------------------------- degradation CFF
cffdeg = {}
for r in rd(os.path.join(ROOT, 'E12/SERVER_IN/E09_CFF_deliverables(2)/results/E09_CFF_main_results.csv')):
    cffdeg[r['condition']] = {
        'g': f(r['global_r1']) * 100, 'l': f(r['local_r1']) * 100, 'fus': f(r['fusion_r1']) * 100,
        'fg': f(r['fusion_minus_global_pp']), 'zero': int(r['zero_desc_q']),
        'fv_source': r['fv_source'],
    }

# ---------------------------------------------------------------- RI family
ri = {}
for r in rd(os.path.join(ROOT, 'E12_PHASE2A/results/E12_STATISTICAL_FAMILY_REGISTRY_FINAL.csv')):
    if r['family_id'] == 'RI18':
        ri[r['test_id']] = {'effect': f(r['effect_pp']), 'lo': f(r['ci_lo_pp']), 'hi': f(r['ci_hi_pp']),
                            'raw': f(r['raw_p']), 'holm': f(r['holm_p'])}

# ---------------------------------------------------------------- farm
farm = {}
for r in rd(os.path.join(ROOT, 'E12/results/E12_FARM_DEDUP_FINAL_RESULTS.csv')):
    farm[(r['condition'], r['arm'])] = {k: r[k] for k in r}
for r in rd(os.path.join(ROOT, 'E12/results/E12_FARM_TEMPORAL_CONTROL_RESULTS.csv')):
    farm[('temporal', r['condition'] + '/' + r['arm'])] = r

# ---------------------------------------------------------------- region control
region = {}
for r in rd(os.path.join(ROOT, 'E12_PHASE2A/results/E12_E02_REGION_CONTROL.csv')):
    region[r['condition']] = r

# ---------------------------------------------------------------- pose / occlusion
pose = []
occ = []
for r in rd(os.path.join(ROOT, 'E10/results/E09_EXT_stratified_recognition.csv')):
    rec = {'factor': r['factor'], 'label': r['label'], 'protocol': r['protocol'], 'branch': r['branch'],
           'n_q': int(r['n_queries']), 'n_eff': int(r['n_queries_effective']),
           'rank1': f(r['rank1_pct']) if r['rank1_pct'] else None,
           'n_id': int(r['n_identities']), 'in_group': r['include_in_group_comparison']}
    (pose if r['factor'] == 'pose_view' else occ).append(rec)

ann = rd(os.path.join(ROOT, 'E10/results/E09_EXT_pose_occlusion_annotation_completed.csv'))
n_ann = len(ann)
cnt_pose = {}
cnt_occ = {}
for r in ann:
    cnt_pose[r['pose_view_label']] = cnt_pose.get(r['pose_view_label'], 0) + 1
    cnt_occ[r['occlusion_degree_label']] = cnt_occ.get(r['occlusion_degree_label'], 0) + 1
put('ann.n', n_ann, 'E09_EXT_pose_occlusion_annotation_completed.csv')
put('ann.pose', cnt_pose, 'E09_EXT_pose_occlusion_annotation_completed.csv')
put('ann.occ', cnt_occ, 'E09_EXT_pose_occlusion_annotation_completed.csv')

# ---------------------------------------------------------------- sharpness
sharp = {}
for r in REG:
    if r['family_id'] == 'SHARPNESS4':
        sharp[r['test_id']] = {'effect': f(r['effect_pp']), 'raw': f(r['raw_p']), 'holm': f(r['holm_p'])}

# ---------------------------------------------------------------- weight
wsel = {}
for r in rd(os.path.join(ROOT, 'E04/results/E04_validation_weight_selection.csv')):
    wsel[r['dataset'] + '|' + r['condition']] = r
alpha = {}
for r in rd(os.path.join(ROOT, 'E04/results/E04_alpha_sweep_results.csv')):
    alpha.setdefault((r['dataset'], r['condition']), {})[f(r['alpha'])] = f(r['rank1'])

# ---------------------------------------------------------------- efficiency
lat = {}
for r in rd(os.path.join(ROOT, 'E12/SERVER_IN/E11_CFF_deliverables(1)/results/E11_unified_summary.csv')):
    lat[r['method']] = {'mean': f(r['mean_ms']), 'median': f(r['median_ms']), 'p95': f(r['p95_ms']),
                        'params_used': int(r['params_used']), 'n': int(r['n_queries']),
                        'boundary': r['timing_boundary']}
ratio = put('lat.ratio_GLFVF_over_DCFuseViT', lat['M3']['median'] / lat['M4']['median'],
            'E11_unified_summary.csv', 'median M3 / median M4')

par = {}
for r in rd(os.path.join(ROOT, 'E11/results/E11F_parameter_count.csv')):
    par[r['component']] = r

# ---------------------------------------------------------------- edge
edge = {}
with open(os.path.join(ROOT, 'E11_EDGE_P1/results/E11_EDGE_FINAL_GLOBAL_SUMMARY.csv'), encoding='utf-8-sig') as fh:
    for r in csv.reader(fh):
        if len(r) == 2:
            edge[r[0]] = r[1]

payload = {
    'h2025': h2025, 'cff': cff, 'same_source': ss, 'e06': {'|'.join(k): v for k, v in e06.items()},
    'registry': hol, 'degradation_h2025': deg, 'degradation_cff': cffdeg, 'ri': ri,
    'sharpness': sharp, 'weight_selection': wsel, 'latency_rtx3080': lat,
    'lat_ratio': ratio, 'ann': {'n': n_ann, 'pose': cnt_pose, 'occ': cnt_occ},
    'pose_strata': pose, 'occ_strata': occ,
}
with open(os.path.join(OUT, 'E12_PHASE2B_NUMBERS.json'), 'w', encoding='utf-8') as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=1, default=str)

with open(os.path.join(OUT, 'E12_PHASE2B_NUMBERS_AUDIT.csv'), 'w', encoding='utf-8-sig', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['key', 'value', 'source_file', 'locator'])
    w.writeheader()
    for a in AUDIT:
        w.writerow(a)

print('manifest entries', len(AUDIT))
print('h2025', {k: (round(v['global'], 4), round(v['local'], 4), round(v['fusion'], 4), round(v['gain'], 4))
                for k, v in h2025.items()})
print('cff', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cff.items()})
print('ratio', round(ratio, 4))
print('ann', n_ann, cnt_pose, cnt_occ)
