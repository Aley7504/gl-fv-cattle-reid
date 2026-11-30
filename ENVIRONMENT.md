# Environment

Every number in this repository was produced in one of the three environments below. The fields are copied
from the run records that are archived with the results (`results/stage_c_efficiency/timing_main.json`,
`evidence/edge/E11_EDGE_ASSET_MANIFEST.json`, `models/*/…_config.json`), not reconstructed from memory.

## 1. GPU workstation — training, evaluation, timing

| Item | Value |
|---|---|
| Operating system | Windows 10 (10.0.19043) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB |
| Driver | 581.57 |
| CUDA runtime | 11.8 |
| PyTorch | 2.7.1+cu118 |
| Python | 3.9.25 (MSC v.1929, 64-bit) |
| Threads | `torch.set_num_threads(6)`, `set_num_interop_threads(6)` |
| Numerics | TF32 disabled for matmul and cuDNN, `cudnn.benchmark=False`, `float32_matmul_precision="highest"` |
| Thread control | `threadpoolctl` 3.6.0 |

The 4 GB card is why the batch size is 64 at 112×112 and why the EfficientNetV2-S arm was trained with a
16×4 gradient-accumulation split (`…_mb16x4` in the checkpoint names).

## 2. Server — same-hardware comparison

The same-hardware comparison reported in Section 4.7 was run on the four-GPU server described in the paper
(4 × RTX 3080 10 GB, 2 × Xeon Gold 5218R, 192 GB RAM, Windows Server). Only the deployed pipeline was timed
there; nothing was retrained for that comparison.

## 3. ARM board — deployment and numerical parity

| Item | Value |
|---|---|
| Architecture | ARMv7 (32-bit), no on-board compiler and no pip wheel source |
| Numerical gate | per-query output compared against the frozen host tensors: `max_abs_diff` ≤ 2.35e-06, cosine 1.0 |
| Preprocessing | per-column fixed-point accumulation, 429 ms measured (an integer-matrix variant was 894.92 ms and was not used) |
| Scope | the **global path** runs end to end on the board; the local Fisher-Vector path is not deployed there |

Parity tables: `evidence/edge/E11_EDGE_FINAL_NUMERICAL_PARITY.csv`; scripts: `code/edge/`.

## Recreating the software environment

```bash
conda create -n glfv python=3.10
conda activate glfv
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.7.1`, `torchvision==0.22.1`, `ultralytics==8.4.157` and `timm==1.0.30`; the
remaining entries are lower bounds. The archived runs used Python 3.9.25; 3.9–3.11 are the tested range.

## Seeds and determinism

| Branch | Seeds |
|---|---|
| Global MobileNetV2 (H2025) | 42, 43, 44 |
| EfficientNetV2-S arm | 42, 43, 44 |
| Identity-cluster bootstrap | 20260917 |
| Gallery realizations | ten frozen realizations in `splits/h2025_gallery_realizations.json` |

The split file carries its own SHA-256 in `splits/h2025_clean_splits.json` and is checked by
`code/h2025_common.py` at load time, so a silent change to the partition aborts the run instead of
producing a slightly different number.

## Tooling used only for the manuscript files

Producing the Word/PDF files of the submission (tracked changes, line-numbered PDFs) used python-docx 1.2.0
and PyMuPDF 1.28.2 on Windows. None of that tooling is required to reproduce a scientific number; it is
listed only so the provenance of the document build is complete.
