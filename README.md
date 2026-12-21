---
license: mit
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

# PerchNet v0.2 (`PerchNet-FiLM` & `PerchNet-Nano`)

**33.5–47.3 KB full-int8, shadow-aware micro landing-zone segmentation models for ESP32-P4 & ESP32-S3 drones (`<= 10–15 m` AGL final approach).**

PerchNet is a standalone TinyML vision sibling built for the **Mother V5-lite / Scout v2 / Nano v2** autonomous search-and-rescue fleet. Given a nadir (downward-facing) `160x160x3` RGB frame and a 5-D sun/altitude vector `[sin(az), cos(az), sin(el), cos(el), clip(alt_m/15, 0, 1)]`, it outputs a `40x40x3` per-cell safety map (`safe_ground`, `obstacle_rock_bush`, `steep_or_shadow_hazard`) using **100% `esp-tflite-micro` native INT8 ops** (`CONV_2D`, `DEPTHWISE_CONV_2D`, `RESIZE_NEAREST_NEIGHBOR`, `CONCATENATION`, `FULLY_CONNECTED`, `LOGISTIC`, `MUL`, `ADD`).

> **Honest Status (`v0.2-synth-pretrain`):**
> All v0.2 models were trained on real Mediterranean/karst aerial terrain textures (**HERIDAL + SARD + Serbia**, 5,542 photos, strict image-level leak-free 70/15/15 split) with **physically ray-cast 3D obstacles & directional shadows** (`L = H / tan(el)`) plus hard negatives (flat dark soil/cloud patches labeled safe; overcast shadowless rocks labeled obstacle).
> Metrics below are evaluated on the **300-scene held-out synthetic-shadow test set**. Qualitative overlays on untouched real aerial photos are included in `overlays/`. **Not flight-certified** until validated on real labeled nadir landing-zone footage.

---

## What Changed in `v0.2`
- **All safety gates PASS (`P/P/P`) with raw `argmax` (`safe_logit_offset = 0.0`):**
  - `PerchNet-FiLM` (`47.3 KB`): `mIoU` **`67.4% -> 79.5%`** (`+12.1 pts`), `Critical False-Safe` **`14.49% -> 3.88%`** (`3.7×` safer), `4×4 Pad Precision` **`100.0%`** (`300/300`).
  - `PerchNet-Nano` (`33.5 KB`): `mIoU` **`58.4% -> 71.8%`** (`+13.4 pts`), `Critical False-Safe` **`11.04% -> 4.72%`** (`2.3×` safer), `4×4 Pad Precision` **`99.7%`** (`299/300`).
- **Trained with `6.5×–7.5×` asymmetric false-safe loss + G2-first safety checkpointing** across 2 independent seeds (`seed=42` and `seed=101`, all 4 runs passed `G1/G2/G3` independently!).

---

## Model Zoo (Full-INT8, Static `batch=1`, TFLite Micro Ready)

| Model | Target MCU | Size (INT8) | Params | Epochs | INT8 mIoU (3-cls) | Hazard Recall | Critical False-Safe (`<=5%`) | 4×4 Landing Pad Precision | Gates (G1/G2/G3) | File |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **PerchNet-FiLM v0.2** | **ESP32-P4** (Mother V5 / Scout v2) | **47.3 KB** | 18,395 | 242 | **79.5%** | **96.1%** | **3.88%** | **100.0%** (300/300) | **P/P/P** | [`models/perchnet_film_int8.tflite`](models/perchnet_film_int8.tflite) |
| **PerchNet-Nano v0.2** | **ESP32-S3** (Nano v2 / 360° nodes) | **33.5 KB** | 9,995 | 238 | **71.8%** | **95.3%** | **4.72%** | **99.7%** (299/300) | **P/P/P** | [`models/perchnet_nano_int8.tflite`](models/perchnet_nano_int8.tflite) |
| **PerchNet-Baseline v0.1** | Ablation (no `sun_meta` FiLM) | **39.3 KB** | 14,251 | 154 | 78.9% | 91.5% | 8.46% | 100.0% (300/300) | P/F/P | [`models/perchnet_baseline_int8.tflite`](models/perchnet_baseline_int8.tflite) |

---

## Sun-Angle Physics Proof (FiLM `el=15°` vs `el=60°` Ablation)

Evaluating identical low-sun (`el=15°`, long shadows) scenes with the **true** `el=15°` vector vs a **corrupted** `el=60°` vector:

| Model | `el=15°` + True Meta (Hazard Recall / False-Safe) | `el=15°` + Wrong `el=60°` Meta (Hazard Recall / False-Safe) | FiLM Sensitivity |
| :--- | :---: | :---: | :--- |
| **PerchNet-Baseline** (no FiLM) | 94.2% / 5.76% | 94.2% / 5.76% | `0.0 pts` (blind to sun angle) |
| **PerchNet-FiLM v0.2** (`47.3 KB`) | **97.9% / 2.15%** | 87.4% / 12.59% | **-10.4 pts recall / 5.9× more false-safe** |
| **PerchNet-Nano v0.2** (`33.5 KB`) | **97.6% / 2.40%** | 89.5% / 10.47% | **-8.1 pts recall / 4.4× more false-safe** |

Both `PerchNet-FiLM v0.2` and `PerchNet-Nano v0.2` strongly modulate their obstacle/shadow hazard maps using sun elevation and altitude.

---

## Qualitative Overlays on Untouched Real Aerial Photos

Side-by-side INT8 TFLite inference on real held-out HERIDAL / SARD / Serbia crops (left: untouched photo, right: INT8 segmentation blend + cyan box = recommended `4x4` safe landing pad):

| PerchNet-FiLM v0.2 (`47.3 KB` INT8) | PerchNet-Nano v0.2 (`33.5 KB` INT8) |
| :---: | :---: |
| ![FiLM real overlay 00](overlays/film/real_overlay_film_00.png) | ![Nano real overlay 00](overlays/nano/real_overlay_nano_00.png) |
| ![FiLM real overlay 01](overlays/film/real_overlay_film_01.png) | ![Nano real overlay 01](overlays/nano/real_overlay_nano_01.png) |

---

## Quick Inference (Python + `config.json`)

```python
import json, math
import numpy as np
import tensorflow as tf
from huggingface_hub import hf_hub_download

cfg_path = hf_hub_download("inviolus/PerchNet", "config.json")
model_path = hf_hub_download("inviolus/PerchNet", "models/perchnet_film_int8.tflite")
cfg = json.loads(open(cfg_path).read())

interp = tf.lite.Interpreter(model_path=model_path)
interp.allocate_tensors()
in_dets = interp.get_input_details()
out_det = interp.get_output_details()[0]

img_det = next(d for d in in_dets if len(d["shape"]) == 4)
meta_det = next(d for d in in_dets if len(d["shape"]) == 2)

img_f32 = np.zeros((1, 160, 160, 3), dtype=np.float32)
az, el, alt_m = math.radians(180.0), math.radians(35.0), 10.0
meta_f32 = np.array([[math.sin(az), math.cos(az), math.sin(el), math.cos(el), min(alt_m / 15.0, 1.0)]], dtype=np.float32)

i_s, i_z = img_det["quantization"]
m_s, m_z = meta_det["quantization"]
o_s, o_z = out_det["quantization"]

interp.set_tensor(img_det["index"], np.clip(np.round(img_f32 / i_s + i_z), -128, 127).astype(np.int8))
interp.set_tensor(meta_det["index"], np.clip(np.round(meta_f32 / m_s + m_z), -128, 127).astype(np.int8))
interp.invoke()

logits = (interp.get_tensor(out_det["index"])[0].astype(np.float32) - o_z) * o_s  # (40, 40, 3)
seg_map = np.argmax(logits, axis=-1)  # 0=safe, 1=obstacle, 2=hazard
```

## Real Silicon Benchmarks (`ESP32-S3 N16R8 + OV5640`, 2026-12-21)

Measured on physical hardware (`ESP32-S3 rev v0.2`, `240 MHz`, `16 MB` Flash QIO, `8 MB` Octal PSRAM, `ESP-IDF v5.3.5`, `esp-tflite-micro 1.4.4`, `esp-nn 1.6.0`, live `OV5640` `320×240 RGB565` camera input center-cropped to `160×160×3` int8, arena in Octal PSRAM):

| Model (Full-INT8 Static `batch=1`) | Flash Size | Arena (PSRAM) | **Mean Latency** | **FPS** | Live `OV5640` Output (`safe / obst / haz`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`PerchNet-Nano v0.2`** | **33.5 KB** | **170.2 KB** | **54.04 ms** | **18.5 FPS** | `545 / 532 / 522` *(5 iters)* |
| **`PerchNet-FiLM v0.2`** | **47.3 KB** | **373.6 KB** | **176.67 ms** | **5.66 FPS** | `93 / 1164 / 343` *(5 iters)* |

*Note:* Camera capture (`OV5640` `RGB565` `320×240`, `210.9 ms/frame`) and TFLM ran cleanly on the same `ESP32-S3 N16R8` board (`MAC 98:c3:77:a0:1a:3c`).

## Roadmap (`v0.3`)
- Fine-tuning & validation on real labeled nadir landing-zone datasets (e.g., AeroScapes / DroneDeploy) + downward LiDAR (`TFmini-S` / `VL53L5CX`) height & flatness fusion.

## License
MIT License — [ErdemWilkinson](https://github.com/ErdemWilkinson) / [inviolus](https://huggingface.co/inviolus)
