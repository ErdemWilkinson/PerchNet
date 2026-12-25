---
license: apache-2.0
tags:
  - tinyml
  - esp32
  - esp32-p4
  - esp32-s3
  - tflite-micro
  - int8
  - drone
  - landing-zone
  - image-segmentation
  - film
  - search-and-rescue
library_name: tflite
---

# PerchNet

Compact full-int8 landing-zone segmentation models (`33.5–85.6 KB`) for ESP32-P4 and ESP32-S3 drones on final approach (`<= 10–15 m` AGL).

[Live Demo (HF Space)](https://huggingface.co/spaces/inviolus/perchnet-demo) · GitHub: [ErdemWilkinson/PerchNet](https://github.com/ErdemWilkinson/PerchNet) · Hugging Face: [inviolus/PerchNet](https://huggingface.co/inviolus/PerchNet)

## Overview

PerchNet takes a nadir `160x160x3` RGB frame and an optional 5-D sun/altitude vector `[sin(az), cos(az), sin(el), cos(el), clip(alt_m/15, 0, 1)]` and predicts a `40x40x3` per-cell safety map (`0=safe_ground`, `1=obstacle_rock_bush`, `2=steep_or_shadow_hazard`). All exported `.tflite` files use static `batch=1` and `esp-tflite-micro` native INT8 ops only.

- **v0.3-BlindSafe (2026-12-24):** Adds a latent self-sun estimation head, 60% `sun_meta=0` modality dropout, `RGB565` camera quantization noise, and QAT. Eliminates the v0.2 sensor-loss failure mode where corrupted or missing sun metadata caused `5.9x` higher critical false-safe error (`12.59%`).
- **v0.2 (2026-12-16):** Smaller footprints (`33.5–47.3 KB`) verified on physical `ESP32-S3 N16R8 + OV5640` hardware (`18.5 FPS` Nano, `5.66 FPS` FiLM).

> **Honest status:** Trained on real Mediterranean/karst aerial imagery (HERIDAL, SARD, Serbia; 5,542 photos, leak-free 70/15/15 image split) with physically ray-cast 3D obstacles and shadows. Metrics are measured on the 300-scene held-out synthetic-shadow test set. **Not flight-certified** until validated on real labeled nadir landing footage with downward ToF/LiDAR verification.

## Model Zoo (Full-INT8, Static `batch=1`)

| Model | Size | TRUE mIoU | TRUE Hazard Rec | TRUE False-Safe | TRUE 4x4 Pad | BLIND (`meta=0`) mIoU | BLIND False-Safe | BLIND 4x4 Pad | File |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **PerchNet-FiLM v0.3 (`s101`)** | 85.6 KB | **83.35%** | 93.95% | 6.05% | **100.0%** | **81.56%** | 6.84% | **100.0%** | `models/perchnet_v03_film_s101_int8.tflite` |
| **PerchNet-FiLM v0.3 (`s42`)** | 85.6 KB | 82.08% | 95.17% | **4.83%** | 99.67% | 80.40% | 5.69% | 99.67% | `models/perchnet_v03_film_s42_int8.tflite` |
| **PerchNet-Nano v0.3 (`s101`)** | 64.6 KB | **81.08%** | **95.31%** | **4.69%** | **100.0%** | **79.53%** | **5.35%** | 99.67% | `models/perchnet_v03_nano_s101_int8.tflite` |
| PerchNet-FiLM v0.2 | 47.3 KB | 79.5% | 96.1% | 3.88% | 100.0% | — *(wrong meta: 12.59% FS)* | — | — | `models/perchnet_film_int8.tflite` |
| PerchNet-Nano v0.2 | 33.5 KB | 71.8% | 95.3% | 4.72% | 99.7% | — *(wrong meta: 10.47% FS)* | — | — | `models/perchnet_nano_int8.tflite` |
| PerchNet-Baseline v0.1 (no FiLM) | 39.3 KB | 78.9% | 91.5% | 8.46% | 100.0% | 78.9% | 8.46% | 100.0% | `models/perchnet_baseline_int8.tflite` |

## Real Silicon Benchmarks

### `ESP32-P4` (`rev v1.3`, `360 MHz`, `ESP-IDF v5.3.5`, `-O3`, 2026-12-25)

Measured on physical `ESP32-P4` silicon (`esp-tflite-micro`, `0` runtime errors; `v0.3-BlindSafe` requires `AddTanh()` in `MicroMutableOpResolver` for the latent self-sun head):

| Model | Flash Size | Arena (PSRAM) | Mean Latency | FPS |
| :--- | ---: | ---: | ---: | ---: |
| `PerchNet-Nano v0.3` (`s101`) | 64.6 KB | 215.8 KB | **383.68 ms** | **2.61 FPS** |
| `PerchNet-FiLM v0.3` (`s101` / `s42`) | 85.6 KB | 268.0 KB | **504.68 ms** | **1.98 FPS** |
| **Combined Drone SAR + Landing (`VoxHOD FN_HSD` → `PerchNet-Nano v0.3`)** | 74.7 + 64.6 KB | **256.0 KB shared** | **557.97 ms** (`158.0 + 383.9 + 16.1 ms` switch) | **1.79 Hz** |

### `ESP32-S3 N16R8 + OV5640` (`240 MHz`, `ESP-IDF v5.3.5`, `esp-nn 1.6.0`, 2026-12-21)

Measured with live `OV5640` `320x240 RGB565` center-cropped to `160x160x3`:

| Model | Flash Size | Arena (PSRAM) | Mean Latency | FPS |
| :--- | ---: | ---: | ---: | ---: |
| `PerchNet-Nano v0.2` | 33.5 KB | 170.2 KB | **54.04 ms** | **18.5 FPS** |
| `PerchNet-FiLM v0.2` | 47.3 KB | 373.6 KB | **176.67 ms** | **5.66 FPS** |

*(ESP32-S3 measurements for v0.3-BlindSafe are pending.)*

## Training & Quick Inference

```bash
# Train PerchNet v0.3-BlindSafe (FiLM or Nano) with QAT + TRUE/BLIND eval
python train_perchnet_v03.py --cache tiles_cache.npz --out out_v03 --mode film --seed 101 --epochs 140 --qat-epochs 18
```

```python
import math, numpy as np, tensorflow as tf
from huggingface_hub import hf_hub_download

model_path = hf_hub_download("inviolus/PerchNet", "models/perchnet_v03_nano_s101_int8.tflite")
interp = tf.lite.Interpreter(model_path=model_path)
interp.allocate_tensors()
in_dets = interp.get_input_details()
out_det = interp.get_output_details()[0]
img_det = next(d for d in in_dets if len(d["shape"]) == 4)
meta_det = next(d for d in in_dets if len(d["shape"]) == 2)

img_f32 = np.zeros((1, 160, 160, 3), dtype=np.float32)  # [-1, 1]
meta_f32 = np.zeros((1, 5), dtype=np.float32)           # zeros = blind mode (no compass/GPS)

for det, arr in ((img_det, img_f32), (meta_det, meta_f32)):
    s, z = det["quantization"]
    interp.set_tensor(det["index"], np.clip(np.round(arr / s + z), -128, 127).astype(np.int8))
interp.invoke()
os, oz = out_det["quantization"]
seg_map = np.argmax((interp.get_tensor(out_det["index"])[0].astype(np.float32) - oz) * os, axis=-1)
```

## License

[Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)) — Erdem Aslan ([ErdemWilkinson](https://github.com/ErdemWilkinson) / [inviolus](https://huggingface.co/inviolus)).
