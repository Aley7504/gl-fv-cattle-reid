# -*- coding: utf-8 -*-
"""E11-EDGE final evidence registry + archive manifest (no experiment re-run)."""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import csv
import hashlib
import json
import os

P1 = _P(r'E11_EDGE_P1')
OUT = os.path.join(P1, 'E11_EDGE_EVIDENCE_REGISTRY.csv')
ARCHIVE = os.path.join(P1, 'E11_EDGE_ARCHIVE_MANIFEST.csv')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def rows_of(rel):
    p = os.path.join(P1, rel)
    with open(p, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def main():
    globalmtx = rows_of('results/E11_EDGE_FINAL_NUMERICAL_PARITY.csv')
    perfmtx = rows_of('results/E11_EDGE_FINAL_GLOBAL_PER_QUERY.csv')
    fvmtx = rows_of('results/E11_EDGE_CACHED_FUSION_RETRIEVAL.csv')

    ev = [
      {'evidence_id': 'EDGE-01', 'claim': 'Global-only end-to-end latency on real edge device',
       'value': 'mean 1086.4964 ms / median 1087.2542 ms / p95 1092.3833 ms',
       'scope': '100ASK_IMX6ULL_PRO, FP32, batch=1, single thread, 20 queries x 3 rounds',
       'source_file': 'results/E11_EDGE_FINAL_GLOBAL_SUMMARY.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-02', 'claim': 'Global-only throughput on real edge device',
       'value': '0.9204 images/s', 'scope': 'same as EDGE-01',
       'source_file': 'results/E11_EDGE_FINAL_GLOBAL_SUMMARY.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-03', 'claim': 'Stage decomposition',
       'value': 'preprocess 429.3442 ms; forward 652.6879 ms; L2+cosine+identity-max 4.4643 ms; decode 3.6298 ms (separate)',
       'scope': 'same as EDGE-01; single wall-clock interval excludes decode',
       'source_file': 'results/E11_EDGE_FINAL_GLOBAL_SUMMARY.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-04', 'claim': 'Peak resident memory',
       'value': '70,000 kB', 'scope': 'same as EDGE-01',
       'source_file': 'results/E11_EDGE_FINAL_GLOBAL_SUMMARY.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-05', 'claim': 'Numerical parity of deployed Global branch',
       'value': 'input max diff 0; embedding max abs diff 2.3477e-6; cosine min 1.0',
       'scope': '20 fixed queries, frozen Pillow-equivalent preprocessing',
       'source_file': 'results/E11_EDGE_FINAL_NUMERICAL_PARITY.csv',
       'status': 'PASS %d/20' % sum(1 for r in globalmtx if r['gate_pass'] == 'True')},
      {'evidence_id': 'EDGE-06', 'claim': 'Top-1 identity and true-rank agreement',
       'value': 'top1 20/20; true_rank 20/20',
       'scope': '20 queries, 2 identities only (NOT dataset accuracy)',
       'source_file': 'results/E11_EDGE_FINAL_NUMERICAL_PARITY.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-07', 'claim': 'FV1024 encoding on board (cached descriptors)',
       'value': 'mean 11.7051 ms; median 11.40965 ms; max abs diff 0 vs host',
       'scope': 'frozen PCA32/GMM16 codebook; same encoding path as E10',
       'source_file': 'results/E11_EDGE_LOCAL_COMPONENT_PROBE.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-08', 'claim': 'Cached-feature fusion + retrieval cost',
       'value': 'mean 12.75779 ms; top-1 20/20 identical; score max diff <= 5e-9',
       'scope': 'alpha=0.5, identity-max, 72 templates / 16 identities; cached features only',
       'source_file': 'results/E11_EDGE_CACHED_FUSION_RETRIEVAL.csv', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-09', 'claim': 'Zero-descriptor fallback semantics',
       'value': 'not triggered in this batch (0/20)', 'scope': 'semantics implemented, unverified in practice',
       'source_file': 'results/E11_EDGE_CACHED_FUSION_RETRIEVAL.csv', 'status': 'N/A (not triggered)'},
      {'evidence_id': 'EDGE-10', 'claim': 'Local CNN (AffNet/OriNet/HardNet++) on-device inference',
       'value': 'ONNX import rejected by OpenCV 3.4.9 DNN (unsupported operators)',
       'scope': 'no workaround attempted beyond scope', 'source_file':
       'results/E11_EDGE_LOCAL_COMPONENT_PROBE.csv', 'status': 'BLOCKED'},
      {'evidence_id': 'EDGE-11', 'claim': 'Full GL-FVF on-device deployment',
       'value': 'not achieved', 'scope': 'Hessian-affine front-end not ported',
       'source_file': 'E11_EDGE_FINAL_REPORT.md', 'status': 'BLOCKED'},
      {'evidence_id': 'EDGE-12', 'claim': 'Superseded OpenCV-preprocessing timing',
       'value': '669.6404 ms / 1.4933 img/s', 'scope': 'NON-equivalent preprocessing; historical auxiliary only',
       'source_file': 'results/E11_EDGE_GLOBAL_SUMMARY.csv',
       'status': 'SUPERSEDED (excluded from main efficiency table)'},
      {'evidence_id': 'EDGE-13', 'claim': 'Model export provenance',
       'value': 'checkpoint sha256 2746d62e...51f060; external-L2 ONNX sha256 b5a8e344...61bea8',
       'scope': 'strict=True load, inference path only, ArcFace prototype excluded',
       'source_file': 'E11_EDGE_MODEL_EXPORT_MANIFEST.json', 'status': 'VERIFIED'},
      {'evidence_id': 'EDGE-14', 'claim': 'Preprocessing equivalence root cause and fix',
       'value': 'Pillow 22-bit fixed-point resize; bit-exact reproduction, 0 diff on 20/20',
       'scope': 'Python fixed-point implementation; not a hardware lower bound',
       'source_file': 'scripts/pillow_equiv.py',
       'status': 'VERIFIED'},
    ]
    with open(OUT, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ev[0].keys()), restval='')
        w.writeheader(); w.writerows(ev)

    arch = []
    for root, dirs, files in os.walk(P1):
        dirs[:] = [d for d in dirs if d not in ('venv_onnx', '__pycache__')]
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, P1).replace('\\', '/')
            if rel.startswith('assets/data/q') and rel.endswith('.jpg'):
                kind = 'query image (frozen ROI)'
            elif rel.startswith('assets/data/x_host'):
                kind = 'host input tensor (parity reference only)'
            elif rel.startswith('assets/data/cached_desc_'):
                kind = 'cached HardNet++ descriptor'
            elif rel.startswith('assets/model/'):
                kind = 'ONNX export'
            elif rel.startswith('results/'):
                kind = 'result CSV'
            elif rel.startswith('runtime_logs/'):
                kind = 'runtime log'
            elif rel.startswith('scripts/'):
                kind = 'script'
            elif rel.endswith(('.md', '.json')):
                kind = 'document/manifest'
            else:
                kind = 'asset'
            arch.append({'relative_path': rel, 'bytes': os.path.getsize(p),
                         'sha256': sha(p), 'kind': kind})
    with open(ARCHIVE, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['relative_path', 'bytes', 'sha256', 'kind'], restval='')
        w.writeheader(); w.writerows(arch)

    print('evidence rows', len(ev), 'archive files', len(arch),
          'archive bytes', sum(a['bytes'] for a in arch))
    print('timing rows kept', len(perfmtx), 'parity rows', len(globalmtx),
          'fusion rows', len(fvmtx))


if __name__ == '__main__':
    main()