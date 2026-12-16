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

# PerchNet v0.1 (`PerchNet-FiLM` & `PerchNet-Nano`)

**33.5–47.3 KB full-int8, shadow-aware micro landing-zone segmentation models for ESP32-P4 & ESP32-S3 drones (`<= 10–15 m` AGL final approach).**

PerchNet is a standalone TinyML vision sibling built for the **Mother V5** autonomous search-and-rescue relay platform. Given a nadir (downward-facing) `160x160x3` RGB frame and a 5-D sun/altitude vector `[sin(az), cos(az), sin(el), cos(el), clip(alt_m/15, 0, 1)]`, it outputs a `40x40x3` per-cell safety map (`safe_ground`, `obstacle_rock_bush`, `steep_or_shadow_hazard`) using **100% `esp-tflite-micro` native INT8 ops** (`CONV_2D`, `DEPTHWISE_CONV_2D`, `RESIZE_NEAREST_NEIGHBOR`, `CONCATENATION`, `FULLY_CONNECTED`, `LOGISTIC`, `MUL`, `ADD`).

> **Honest Status (`v0.1-synth-pretrain`):**
> All v0.1 models were trained on real Mediterranean/karst aerial terrain textures (**HERIDAL + SARD + Serbia**, 5,542 photos, strict image-level leak-free 70/15/15 split) with **physically ray-cast 3D obstacles & directional shadows** (`L = H / tan(el)`) plus hard negatives (flat dark soil/cloud patches labeled safe; overcast shadowless rocks labeled obstacle).
> Metrics below are evaluated on the **300-scene held-out synthetic-shadow test set**. Qualitative overlays on untouched real aerial photos are included in `overlays/`. **Not flight-certified** until validated on real labeled nadir landing-zone footage.

---

## Model Zoo (Full-INT8, Static `batch=1`, TFLite Micro Ready)

| Model | Target MCU | Size (INT8) | Params | Epochs | INT8 mIoU (3-cls) | Hazard Recall | Critical False-Safe | 4x4 Landing Pad Precision | File |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **PerchNet-FiLM** | **ESP32-P4** (Mother V5 nadir) | **47.3 KB** | 18,395 | 35 | 67.4% | 85.5% | 14.49% | **99.3%** (298/300) | [`models/perchnet_film_int8.tflite`](models/perchnet_film_int8.tflite) |
| **PerchNet-Nano** | **ESP32-S3** (360° camera nodes) | **33.5 KB** | 9,995 | 33 | 58.4% | 89.0% | 11.04% | **99.0%** (297/300) | [`models/perchnet_nano_int8.tflite`](models/perchnet_nano_int8.tflite) |
| **PerchNet-Baseline** | Ablation (no `sun_meta` FiLM) | **39.3 KB** | 14,251 | 154 | 78.9% | 91.5% | 8.46% | **100.0%** (300/300) | [`models/perchnet_baseline_int8.tflite`](models/perchnet_baseline_int8.tflite) |

*Note: `PerchNet-Baseline` trained for 154 epochs (45 min) while `PerchNet-FiLM` (35 epochs, 6 min) and `PerchNet-Nano` (33 epochs, 5 min) are v0.1 quick-convergence checkpoints. All three show near-zero float32 → INT8 quantization drop (`< 0.6 pts`).*

---

## Sun-Angle Physics Proof (FiLM `el=15°` vs `el=60°` Ablation)

To verify that FiLM actually uses the sun-elevation vector rather than ignoring it, we evaluated identical low-sun (`el=15°`, long shadows) scenes with the **true** `el=15°` vector vs a **corrupted** `el=60°` vector:

| Model | `el=15°` + True Meta (Hazard Recall / False-Safe) | `el=15°` + Wrong `el=60°` Meta (Hazard Recall / False-Safe) | FiLM Sensitivity |
| :--- | :---: | :---: | :--- |
| **PerchNet-Baseline** (no FiLM) | 94.2% / 5.76% | 94.2% / 5.76% | `0.0 pts` (blind to sun angle) |
| **PerchNet-FiLM** (`47.3 KB`) | **91.6% / 8.39%** | 78.5% / 21.53% | **-13.1 pts recall / 2.6× more false-safe** |
| **PerchNet-Nano** (`33.5 KB`) | **95.3% / 4.75%** | 86.3% / 13.69% | **-9.0 pts recall / 2.9× more false-safe** |

Both `PerchNet-FiLM` and `PerchNet-Nano` actively modulate their obstacle/shadow hazard estimates based on sun elevation and altitude.

---

## Qualitative Overlays on Untouched Real Aerial Photos

Side-by-side INT8 TFLite inference on real held-out HERIDAL / SARD / Serbia crops (left: untouched photo, right: INT8 segmentation blend + cyan box = recommended `4x4` safe landing pad):

| PerchNet-FiLM (`47.3 KB` INT8) | PerchNet-Nano (`33.5 KB` INT8) |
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

# Example: 160x160 RGB in [0, 1] + sun_meta [sin(az), cos(az), sin(el), cos(el), clip(alt/15, 0, 1)]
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

## Roadmap (`v0.2`)
- Extended training (`150+` epochs) for `PerchNet-FiLM` & `PerchNet-Nano` to push Critical False-Safe below `5%`.
- Fine-tuning & validation on real labeled nadir landing-zone datasets (e.g., AeroScapes / DroneDeploy) + downward LiDAR height fusion.

## License
MIT License — [ErdemWilkinson](https://github.com/ErdemWilkinson) / [inviolus](https://huggingface.co/inviolus)
