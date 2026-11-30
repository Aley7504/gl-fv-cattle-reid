#!/usr/bin/env python3
"""E11-EDGE-P1 Task D — one-image OpenCV DNN load/forward probe on the board."""
import os
import sys

import cv2
import numpy as np


def main():
    model, tensor = sys.argv[1], sys.argv[2]
    print("CV2_VERSION", cv2.__version__)
    print("HAS_DNN", hasattr(cv2, "dnn"))
    print("HAS_READNET", hasattr(cv2.dnn, "readNetFromONNX"))
    print("DNN_BACKEND_DEFAULT", cv2.dnn.DNN_BACKEND_DEFAULT,
          "DNN_TARGET_CPU", cv2.dnn.DNN_TARGET_CPU)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    x = np.load(tensor).astype(np.float32)
    print("INPUT", x.shape, x.dtype, float(x.min()), float(x.max()))
    net = cv2.dnn.readNetFromONNX(model)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    blob = np.ascontiguousarray(x.reshape(1, 3, 112, 112), dtype=np.float32)
    net.setInput(blob)
    y = net.forward()
    print("OUTPUT_SHAPE", y.shape, y.dtype)
    print("OUTPUT_FINITE", bool(np.isfinite(y).all()))
    print("OUTPUT_NORM", float(np.linalg.norm(y)))
    print("OUTPUT_MINMAX", float(y.min()), float(y.max()))
    print("PROBE_OK", os.path.basename(model))


if __name__ == "__main__":
    main()
