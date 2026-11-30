#!/usr/bin/env python3
"""E11-EDGE-P1 Task F — Global-only real-device timing with per-image/per-round raw data."""
import csv
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = "/root/e11_edge_p1"
MODEL = os.path.join(ROOT, "model", "global_seed42_opset10_raw.onnx")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
MANIFEST = os.path.join(ROOT, "model", "E11_EDGE_MODEL_EXPORT_MANIFEST.json")
N = 20
ROUNDS = 3
WARM = 3


def l2(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), np.float32(1e-12))


def identity_max(S, gid, n):
    M = np.full((S.shape[0], n), -np.inf, np.float32)
    for j, g in enumerate(gid):
        M[:, g] = np.maximum(M[:, g], S[:, j])
    return M


def rss_kb():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return -1


def mem_available_kb():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return -1


def cpu_info():
    out = {}
    for name, path in [("cur_khz", "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_cur_freq"),
                       ("min_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
                       ("max_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
                       ("governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")]:
        try:
            out[name] = open(path).read().strip()
        except Exception:
            out[name] = "N/A"
    temps = []
    try:
        import glob
        for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            temps.append((p, open(p).read().strip()))
    except Exception:
        pass
    out["thermal"] = temps or "N/A"
    return out


def main():
    man = json.load(open(MANIFEST, encoding="utf-8"))
    pre = man["preprocessing"]
    mean = np.asarray(pre["normalize"]["mean"], np.float32).reshape(3, 1, 1)
    std = np.asarray(pre["normalize"]["std"], np.float32).reshape(3, 1, 1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    net = cv2.dnn.readNetFromONNX(MODEL)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    gallery = np.load(os.path.join(DATA, "gallery_embeddings_f32.npy")).astype(np.float32)
    ggid = np.load(os.path.join(DATA, "gallery_identity_indices.npy")).astype(int)
    n_ids = int(ggid.max()) + 1
    qman = list(csv.DictReader(open(os.path.join(DATA, "query_manifest.csv"),
                                    encoding="utf-8-sig")))

    def infer(path):
        t0 = time.monotonic()
        img = cv2.imread(path)
        t_decode = time.monotonic() - t0
        if img is None:
            raise RuntimeError("decode failed " + path)
        t0 = time.monotonic()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rs = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_LINEAR)
        x = rs.transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - mean) / std
        blob = np.ascontiguousarray(x.reshape(1, 3, 112, 112))
        t_pre = time.monotonic() - t0
        t0 = time.monotonic()
        net.setInput(blob)
        raw = net.forward().astype(np.float32)
        t_fwd = time.monotonic() - t0
        t0 = time.monotonic()
        e = l2(raw)
        t_l2 = time.monotonic() - t0
        t0 = time.monotonic()
        sim = e @ gallery.T
        t_cos = time.monotonic() - t0
        t0 = time.monotonic()
        M = identity_max(sim, ggid, n_ids)
        t_idmax = time.monotonic() - t0
        total = t_pre + t_fwd + t_l2 + t_cos + t_idmax
        return {"decode_ms": t_decode * 1000, "preprocess_ms": t_pre * 1000,
                "forward_ms": t_fwd * 1000, "l2_ms": t_l2 * 1000,
                "cosine_ms": t_cos * 1000, "identity_max_ms": t_idmax * 1000,
                "end_to_end_ms": total * 1000,
                "top1": int(np.argmax(M[0]))}, e

    # warmup on first 3 images, 3 passes
    for _ in range(WARM):
        for i in range(min(WARM, N)):
            infer(os.path.join(DATA, "q%02d.jpg" % i))

    rows = []
    mem_start = mem_available_kb()
    for rnd in range(ROUNDS):
        for i in range(N):
            q = os.path.join(DATA, "q%02d.jpg" % i)
            m, e = infer(q)
            m.update({"round": rnd, "idx": i, "identity": qman[i]["identity"],
                      "mem_available_kb": mem_available_kb()})
            rows.append(m)

    fields = list(rows[0].keys())
    with open(os.path.join(RES, "E11_EDGE_GLOBAL_PER_QUERY.csv"), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)

    def summarise(key):
        v = np.array([r[key] for r in rows], float)
        return {"mean_ms": round(float(v.mean()), 4),
                "median_ms": round(float(np.median(v)), 4),
                "p95_ms": round(float(np.percentile(v, 95)), 4)}

    summary = {"device": "100ASK_IMX6ULL_PRO", "task": "Global-only edge timing",
               "model": "global_seed42_opset10_raw.onnx + NumPy L2",
               "n_images": N, "rounds": ROUNDS, "warmup_passes": WARM,
               "batch": 1, "threads": "cv2.setNumThreads(1); ocl off; env set before launch",
               "cv2_num_threads": getattr(cv2, "getNumThreads", lambda: "N/A")(),
               "backend": "DNN_BACKEND_DEFAULT / DNN_TARGET_CPU",
               "timing_clock": "time.monotonic() on board",
               "cpu": cpu_info(), "rss_peak_kb": rss_kb(),
               "mem_available_kb_start": mem_start, "mem_available_kb_end": mem_available_kb(),
               "note": "Timing uses board OpenCV INTER_LINEAR preprocessing, which failed "
                       "numerical parity vs frozen PIL BILINEAR; see parity CSV."}
    for key in ["decode_ms", "preprocess_ms", "forward_ms", "l2_ms", "cosine_ms",
                "identity_max_ms", "end_to_end_ms"]:
        summary[key] = summarise(key)
        if key != "decode_ms":
            summary[key + "_images_per_s"] = round(1000.0 / summary[key]["mean_ms"], 4)
    with open(os.path.join(RES, "E11_EDGE_GLOBAL_SUMMARY.csv"), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "value"], restval=""); w.writeheader()
        for k, v in summary.items():
            w.writerow({"key": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v})
    print("TIMING_ROWS", len(rows))
    print("E2E_MEAN_MS", summary["end_to_end_ms"]["mean_ms"],
          "MEDIAN", summary["end_to_end_ms"]["median_ms"],
          "P95", summary["end_to_end_ms"]["p95_ms"])
    print("QPS", summary["end_to_end_ms_images_per_s"], "RSS_KB", summary["rss_peak_kb"])


if __name__ == "__main__":
    main()
