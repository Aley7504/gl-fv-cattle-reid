#!/usr/bin/env python3
"""E11-EDGE-P1-FINAL Task C — final Global-only timing on frozen-equivalent ROI path.

Single wall-clock interval: decoded ROI -> frozen-equivalent preprocessing -> CNN ->
NumPy L2 -> real Gallery cosine -> identity-max. Decode reported separately.
Board monotonic clock only. 20 images x 3 rounds, batch=1, single thread.
"""
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, '/root/e11_edge_p1/scripts')
import pillow_equiv as P  # noqa: E402

ROOT = '/root/e11_edge_p1'
MODEL = os.path.join(ROOT, 'model', 'global_seed42_opset10_raw.onnx')
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
MANIFEST = os.path.join(ROOT, 'model', 'E11_EDGE_MODEL_EXPORT_MANIFEST.json')
N, ROUNDS, WARM = 20, 3, 3


def l2(x):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def identity_max(S, gid, n):
    M = np.full((S.shape[0], n), -np.inf, np.float32)
    for j, g in enumerate(gid):
        M[:, g] = np.maximum(M[:, g], S[:, j])
    return M


def rss_peak_kb():
    for line in open('/proc/self/status'):
        if line.startswith('VmHWM:'):
            return int(line.split()[1])
    return -1


def mem_avail_kb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])
    return -1


def cpu_state():
    out = {}
    for k, p in [('cur_khz', 'cpuinfo_cur_freq'), ('min_khz', 'scaling_min_freq'),
                 ('max_khz', 'scaling_max_freq'), ('governor', 'scaling_governor')]:
        try:
            out[k] = open('/sys/devices/system/cpu/cpu0/cpufreq/' + p).read().strip()
        except Exception:
            out[k] = 'N/A'
    temps = []
    for p in sorted(glob.glob('/sys/class/thermal/thermal_zone*/temp')):
        try:
            temps.append([p, open(p).read().strip()])
        except Exception:
            pass
    out['thermal'] = temps
    return out


def main():
    man = json.load(open(MANIFEST, encoding='utf-8'))
    mean, std = man['preprocessing']['normalize']['mean'], man['preprocessing']['normalize']['std']
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    net = cv2.dnn.readNetFromONNX(MODEL)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    gallery = np.load(os.path.join(DATA, 'gallery_embeddings_f32.npy')).astype(np.float64)
    ggid = np.load(os.path.join(DATA, 'gallery_identity_indices.npy')).astype(int)
    n_ids = int(ggid.max()) + 1
    qman = list(csv.DictReader(open(os.path.join(DATA, 'query_manifest.csv'),
                                    encoding='utf-8-sig')))

    def run(path):
        t0 = time.monotonic()
        img = cv2.imread(path)
        decode_ms = (time.monotonic() - t0) * 1000
        if img is None:
            raise RuntimeError('decode failed ' + path)
        t0 = time.monotonic()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r = P.resize_bilinear_pillow(rgb, 112, 112)
        x = P.to_input_tensor(r, mean, std)
        pre_ms = (time.monotonic() - t0) * 1000
        t0 = time.monotonic()
        net.setInput(x)
        raw = net.forward().astype(np.float64)
        fwd_ms = (time.monotonic() - t0) * 1000
        t0 = time.monotonic()
        e = l2(raw)
        l2_ms = (time.monotonic() - t0) * 1000
        t0 = time.monotonic()
        sim = e @ gallery.T
        cos_ms = (time.monotonic() - t0) * 1000
        t0 = time.monotonic()
        M = identity_max(sim.astype(np.float32), ggid, n_ids)
        idm_ms = (time.monotonic() - t0) * 1000
        return {'decode_ms': decode_ms, 'preprocess_ms': pre_ms, 'forward_ms': fwd_ms,
                'l2_ms': l2_ms, 'cosine_ms': cos_ms, 'identity_max_ms': idm_ms,
                'retrieval_ms': l2_ms + cos_ms + idm_ms,
                'end_to_end_ms': pre_ms + fwd_ms + l2_ms + cos_ms + idm_ms,
                'top1': int(np.argmax(M[0]))}

    for _ in range(WARM):
        for i in range(WARM):
            run(os.path.join(DATA, 'q%02d.jpg' % i))

    rows = []
    mem0 = mem_avail_kb()
    for rnd in range(ROUNDS):
        for i in range(N):
            m = run(os.path.join(DATA, 'q%02d.jpg' % i))
            m.update({'round': rnd, 'idx': i, 'identity': qman[i]['identity'],
                      'mem_available_kb': mem_avail_kb()})
            rows.append(m)
    mem1 = mem_avail_kb()

    with open(os.path.join(RES, 'E11_EDGE_FINAL_GLOBAL_PER_QUERY.csv'), 'w',
              encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), restval='')
        w.writeheader(); w.writerows(rows)

    def s(key):
        v = np.array([r[key] for r in rows], float)
        return {'mean_ms': round(float(v.mean()), 4), 'median_ms': round(float(np.median(v)), 4),
                'p95_ms': round(float(np.percentile(v, 95)), 4), 'min_ms': round(float(v.min()), 4),
                'max_ms': round(float(v.max()), 4)}

    summ = [('device', '100ASK_IMX6ULL_PRO'),
            ('task', 'Global-only final timing on frozen-equivalent ROI path'),
            ('model', 'global_seed42_opset10_raw.onnx + NumPy L2'),
            ('preprocess', 'Pillow-equivalent BILINEAR prec=22 + ImageNet mean/std, on board'),
            ('n_images', N), ('rounds', ROUNDS), ('warmup_passes', WARM), ('batch', 1),
            ('threads', 'cv2.setNumThreads(1); OpenCL off; OMP/OPENBLAS/MKL=1'),
            ('timing_clock', 'board time.monotonic()'),
            ('interval', 'preprocess+forward+L2+cosine+identity-max; decode separate'),
            ('cpu', json.dumps(cpu_state())), ('rss_peak_kb', rss_peak_kb()),
            ('mem_available_kb_start', mem0), ('mem_available_kb_end', mem1)]
    for k in ['decode_ms', 'preprocess_ms', 'forward_ms', 'l2_ms', 'cosine_ms',
              'identity_max_ms', 'retrieval_ms', 'end_to_end_ms']:
        summ.append((k, json.dumps(s(k))))
        if k != 'decode_ms':
            summ.append((k + '_images_per_s', round(1000.0 / s(k)['mean_ms'], 4)))
    with open(os.path.join(RES, 'E11_EDGE_FINAL_GLOBAL_SUMMARY.csv'), 'w',
              encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh); w.writerow(['key', 'value']); w.writerows(summ)
    print('E2E_MEAN_MS', s('end_to_end_ms')['mean_ms'], 'MEDIAN', s('end_to_end_ms')['median_ms'],
          'P95', s('end_to_end_ms')['p95_ms'])
    print('QPS', round(1000.0 / s('end_to_end_ms')['mean_ms'], 4))
    print('RSS_KB', rss_peak_kb(), 'FWD_MEAN', s('forward_ms')['mean_ms'],
          'PRE_MEAN', s('preprocess_ms')['mean_ms'], 'DEC_MEAN', s('decode_ms')['mean_ms'])


if __name__ == '__main__':
    main()