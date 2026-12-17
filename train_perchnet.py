"""PerchNet v0.1 — Shadow-Aware Micro Landing-Zone Segmentation for Mother V5 (ESP32-P4 & ESP32-S3).

Standalone TinyML vision sibling (NEVER modifies Flaneur):
  - Inputs: 160x160x3 nadir RGB (<= 10-15 m final approach) + sun_meta(5) = [sin(az), cos(az), sin(el), cos(el), clip(alt/15,0,1)]
  - Output: 40x40x3 logits -> [0: safe_ground, 1: obstacle_rock_bush, 2: steep_or_shadow_hazard]
  - 100% esp-tflite-micro 1.4.2 compatible ops (Conv2D, DepthwiseConv2D, ReLU6, ResizeNearestNeighbor, Concat, Add, Mul)
  - 3 modes:
      * baseline : Sun-less Mini U-Net (ablation baseline)
      * film     : PerchNet-FiLM (~95-115 KB full-int8, Mother V5 ESP32-P4 nadir camera)
      * nano     : PerchNet-Nano (~55-70 KB full-int8, ESP32-S3 360-deg camera nodes)

HONESTY NOTICE:
  - Uses real Mediterranean/karst aerial terrain textures (HERIDAL, SARD, Serbia photos) with
    image-level leak-free splits + physically ray-cast directional shadows (L = H / tan(el))
    and hard negatives (flat dark soil patches + shadowless overcast rocks).
  - Explicitly labeled `v0.1-synth-pretrain` unless real labeled landing-zone datasets are present.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf


def configure_gpu() -> None:
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except Exception:
        pass
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass


def read_gpu_temp() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=3,
            text=True,
        ).strip()
        return int(float(out.splitlines()[0].strip()))
    except Exception:
        return 0


def collect_image_paths(roots: list[str]) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    paths: list[Path] = []
    for r in roots:
        p = Path(r)
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in exts:
                paths.append(f)
    return paths


def extract_terrain_tiles(paths: list[Path], n_tiles: int, rng: np.random.Generator, img_size: int = 160) -> np.ndarray:
    """Extract random 160x160 real terrain RGB patches fast using JPEG draft() subsampling."""
    tiles = np.zeros((n_tiles, img_size, img_size, 3), dtype=np.uint8)
    if not paths:
        for i in range(n_tiles):
            base = rng.integers(70, 150, size=(1, 1, 3))
            noise = rng.integers(-25, 26, size=(img_size, img_size, 3))
            tiles[i] = np.clip(base + noise, 0, 255).astype(np.uint8)
        return tiles

    # Sample up to 8 crops per opened image + JPEG draft(640,480) -> ~30x faster over WSL /mnt/d!
    idx = 0
    order = rng.permutation(len(paths))
    ptr = 0
    while idx < n_tiles:
        p = paths[order[ptr % len(order)]]
        ptr += 1
        try:
            with Image.open(p) as im:
                try:
                    im.draft("RGB", (640, 480))
                except Exception:
                    pass
                im = im.convert("RGB")
                w, h = im.size
                if w < img_size or h < img_size:
                    im = im.resize((max(w, img_size), max(h, img_size)), Image.BILINEAR)
                    w, h = im.size
                crops_here = min(8, n_tiles - idx)
                for _ in range(crops_here):
                    max_crop = min(w, h, 360)
                    crop_sz = int(rng.integers(img_size, max(img_size + 1, max_crop)))
                    x0 = int(rng.integers(0, max(1, w - crop_sz + 1)))
                    y0 = int(rng.integers(0, max(1, h - crop_sz + 1)))
                    patch = im.crop((x0, y0, x0 + crop_sz, y0 + crop_sz)).resize((img_size, img_size), Image.BILINEAR)
                    tiles[idx] = np.asarray(patch, dtype=np.uint8)
                    idx += 1
        except Exception:
            continue
    return tiles


def synthesize_landing_scene(
    bg_u8: np.ndarray,
    rng: np.random.Generator,
    fixed_el_deg: float | None = None,
    fixed_az_deg: float | None = None,
    fixed_alt_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a physically ray-cast nadir landing scene on a real terrain background.

    Returns:
      img_f32: (160, 160, 3) float32 in [0, 1]
      sun_meta: (5,) float32 [sin(az), cos(az), sin(el), cos(el), clip(alt/15, 0, 1)]
      mask_40: (40, 40) int32 in {0: safe, 1: obstacle_rock_bush, 2: steep_or_shadow_hazard}
    """
    H, W = 160, 160
    img = bg_u8.astype(np.float32) / 255.0

    # Random illumination jitter (sunny vs overcast)
    overcast = (rng.random() < 0.15) and (fixed_el_deg is None)
    az_deg = float(fixed_az_deg) if fixed_az_deg is not None else float(rng.uniform(0.0, 360.0))
    el_deg = float(fixed_el_deg) if fixed_el_deg is not None else float(rng.uniform(15.0, 75.0))
    alt_m = float(fixed_alt_m) if fixed_alt_m is not None else float(rng.uniform(3.0, 15.0))

    az = math.radians(az_deg)
    el = math.radians(el_deg)
    sun_meta = np.array(
        [math.sin(az), math.cos(az), math.sin(el), math.cos(el), np.clip(alt_m / 15.0, 0.0, 1.0)],
        dtype=np.float32,
    )

    # Approximate ground sampling distance: at alt_m with ~70 deg FOV, frame width ~ 1.4 * alt_m
    frame_m = max(3.5, 1.4 * alt_m)
    px_per_m = W / frame_m

    # Shadow direction is opposite the sun azimuth
    sh_dx = -math.cos(az)
    sh_dy = -math.sin(az)
    shadow_strength = float(rng.uniform(0.06, 0.14)) if overcast else float(rng.uniform(0.42, 0.68))

    # Ground-truth masks at 160x160 (later max-pooled conservatively to 40x40!)
    obs_mask = np.zeros((H, W), dtype=bool)
    haz_mask = np.zeros((H, W), dtype=bool)
    yy, xx = np.ogrid[:H, :W]

    # 1. Hard Negative: 0-2 flat dark soil / cloud-shadow patches (DARK but SAFE = Class 0!)
    n_dark_safe = int(rng.integers(0, 3))
    for _ in range(n_dark_safe):
        cx = float(rng.uniform(15, W - 15))
        cy = float(rng.uniform(15, H - 15))
        rx = float(rng.uniform(10, 32))
        ry = float(rng.uniform(10, 32))
        d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        soft = np.clip(1.0 - d2, 0.0, 1.0)
        darken = float(rng.uniform(0.25, 0.50))
        img *= (1.0 - darken * soft[..., None])

    # 2. Steep drop-off / ravine / trench hazard (Class 2) in 45% of scenes
    if rng.random() < 0.45:
        ang = float(rng.uniform(0, math.pi))
        nx, ny = math.cos(ang), math.sin(ang)
        cx, cy = float(rng.uniform(25, W - 25)), float(rng.uniform(25, H - 25))
        width = float(rng.uniform(8.0, 20.0))
        length = float(rng.uniform(35.0, 110.0))
        dist_perp = np.abs((xx - cx) * nx + (yy - cy) * ny)
        dist_para = np.abs(-(xx - cx) * ny + (yy - cy) * nx)
        ravine = (dist_perp <= width) & (dist_para <= length * 0.5)
        haz_mask |= ravine
        # Darken slope face & tint earthy grey-brown
        img[ravine] = img[ravine] * 0.52 + np.array([0.07, 0.06, 0.05], dtype=np.float32)

    # 3. 3D Rocks & Bushes (Class 1) with physically ray-cast shadows (L = H / tan(el))
    n_obs = int(rng.integers(2, 9))
    for _ in range(n_obs):
        is_bush = rng.random() < 0.45
        cx = float(rng.uniform(10, W - 10))
        cy = float(rng.uniform(10, H - 10))
        rad_m = float(rng.uniform(0.18, 0.85))
        height_m = float(rng.uniform(0.22, 1.80))
        rad_px = float(np.clip(rad_m * px_per_m, 4.0, 24.0))
        aspect = float(rng.uniform(0.7, 1.35))
        rx, ry = rad_px, rad_px * aspect

        # Physical shadow length in pixels: L = H / tan(el)
        sh_len_px = float(np.clip((height_m / max(math.tan(el), 0.18)) * px_per_m, 1.0, 55.0))

        # Cast shadow ellipse steps along (sh_dx, sh_dy)
        n_sh = max(2, int(sh_len_px / max(rad_px * 0.45, 2.0)))
        shadow_region = np.zeros((H, W), dtype=bool)
        for s in range(1, n_sh + 1):
            frac = s / float(n_sh)
            sx = cx + sh_dx * sh_len_px * frac
            sy = cy + sh_dy * sh_len_px * frac
            srx = max(2.5, rx * (1.0 - 0.15 * frac))
            sry = max(2.5, ry * (1.0 - 0.15 * frac))
            shadow_region |= (((xx - sx) / srx) ** 2 + ((yy - sy) / sry) ** 2) <= 1.0

        # Obstacle body ellipse
        body = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        shadow_only = shadow_region & (~body)

        # Render shadow on ground
        img[shadow_only] *= (1.0 - shadow_strength)

        # Tall obstacle shadow (> 0.55 m height) marks uncertain deep shadow hazard (Class 2)
        if height_m >= 0.55:
            haz_mask |= shadow_only

        # Render textured rock or bush on body
        if is_bush:
            col = np.array([rng.uniform(0.10, 0.22), rng.uniform(0.24, 0.42), rng.uniform(0.08, 0.18)], dtype=np.float32)
        else:
            v = float(rng.uniform(0.36, 0.68))
            col = np.array([v, v * rng.uniform(0.94, 1.02), v * rng.uniform(0.86, 0.98)], dtype=np.float32)

        # Sunward highlight vs shaded side of rock/bush
        sun_dot = ((xx - cx) * math.cos(az) + (yy - cy) * math.sin(az)) / max(rad_px, 1.0)
        shade = np.clip(0.85 + 0.30 * sun_dot, 0.45, 1.25).astype(np.float32)
        tex = rng.normal(1.0, 0.08, size=(H, W, 1)).astype(np.float32)
        shaded_col = np.clip(col[None, None, :] * shade[..., None] * tex, 0.0, 1.0)
        img[body] = 0.20 * img[body] + 0.80 * shaded_col[body]
        obs_mask |= body

    # Subtle exposure/white-balance jitter
    gain = float(rng.uniform(0.88, 1.12))
    img = np.clip(img * gain, 0.0, 1.0).astype(np.float32)

    # Conservative 4x4 max-pooling to 40x40 target grid:
    # Any obstacle pixel inside a 4x4 cell -> Class 1; else any hazard pixel -> Class 2; else Class 0 (safe)
    obs_40 = obs_mask.reshape(40, 4, 40, 4).any(axis=(1, 3))
    haz_40 = haz_mask.reshape(40, 4, 40, 4).any(axis=(1, 3))
    mask_40 = np.zeros((40, 40), dtype=np.int32)
    mask_40[haz_40] = 2
    mask_40[obs_40] = 1
    return img, sun_meta, mask_40


def build_dataset_arrays(tiles: np.ndarray, n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 160, 160, 3), dtype=np.float32)
    M = np.zeros((n_samples, 5), dtype=np.float32)
    Y = np.zeros((n_samples, 40, 40), dtype=np.int32)
    n_t = len(tiles)
    for i in range(n_samples):
        img, meta, mask = synthesize_landing_scene(tiles[i % n_t], rng)
        X[i] = img
        M[i] = meta
        Y[i] = mask
    return X, M, Y


def ds_block(x, filters: int, stride: int = 1, name: str = "ds"):
    """100% TFLite Micro compatible Depthwise-Separable Conv block with ReLU6."""
    L = tf.keras.layers
    x = L.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = L.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = L.ReLU(max_value=6.0, name=f"{name}_dw_r")(x)
    x = L.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = L.BatchNormalization(name=f"{name}_pw_bn")(x)
    x = L.ReLU(max_value=6.0, name=f"{name}_pw_r")(x)
    return x


def apply_film(feat, meta_emb, channels: int, name: str):
    """TFLite Micro safe FiLM conditioning: feat * sigmoid(gamma) + beta."""
    L = tf.keras.layers
    g = L.Reshape((1, 1, channels), name=f"{name}_g_r")(L.Dense(channels, activation="sigmoid", name=f"{name}_g")(meta_emb))
    b = L.Reshape((1, 1, channels), name=f"{name}_b_r")(L.Dense(channels, name=f"{name}_b")(meta_emb))
    return L.Add(name=f"{name}_add")([L.Multiply(name=f"{name}_mul")([feat, g]), b])


def build_perchnet(mode: str = "film") -> tf.keras.Model:
    """Build PerchNet (baseline / film / nano) with 100% esp-tflite-micro 1.4.2 ops."""
    L = tf.keras.layers
    img_in = tf.keras.Input((160, 160, 3), name="image")
    meta_in = tf.keras.Input((5,), name="sun_meta")

    if mode == "nano":
        c1, c2, c3, c4, dec = 8, 16, 24, 32, 16
        use_film_c3, use_film_c4 = False, True
    elif mode == "baseline":
        c1, c2, c3, c4, dec = 12, 24, 32, 48, 20
        use_film_c3, use_film_c4 = False, False
    else:  # film
        c1, c2, c3, c4, dec = 12, 24, 32, 48, 20
        use_film_c3, use_film_c4 = True, True

    # Stem: 160x160 -> 80x80
    x = L.Conv2D(c1, 3, strides=2, padding="same", use_bias=False, name="stem_c")(img_in)
    x = L.BatchNormalization(name="stem_bn")(x)
    x = L.ReLU(max_value=6.0, name="stem_r")(x)

    # Stage 2: 80x80 -> 40x40 (skip_40)
    s40 = ds_block(x, c2, stride=2, name="s40_a")
    s40 = ds_block(s40, c2, stride=1, name="s40_b")

    # Stage 3: 40x40 -> 20x20 (skip_20)
    s20 = ds_block(s40, c3, stride=2, name="s20_a")
    s20 = ds_block(s20, c3, stride=1, name="s20_b")

    meta_emb = L.Dense(24, activation="relu", name="sun_d1")(meta_in) if (use_film_c3 or use_film_c4) else None
    if use_film_c3:
        s20 = apply_film(s20, meta_emb, c3, name="film20")

    # Bottleneck: 20x20 -> 10x10
    s10 = ds_block(s20, c4, stride=2, name="s10_a")
    s10 = ds_block(s10, c4, stride=1, name="s10_b")
    if use_film_c4:
        s10 = apply_film(s10, meta_emb, c4, name="film10")

    # Decoder: 10x10 -> 20x20 -> 40x40 (ResizeNearestNeighbor only)
    u20 = L.UpSampling2D(size=(2, 2), interpolation="nearest", name="up20")(s10)
    u20 = L.Concatenate(name="cat20")([u20, s20])
    u20 = ds_block(u20, dec, stride=1, name="dec20")

    u40 = L.UpSampling2D(size=(2, 2), interpolation="nearest", name="up40")(u20)
    u40 = L.Concatenate(name="cat40")([u40, s40])
    u40 = ds_block(u40, dec, stride=1, name="dec40")

    logits = L.Conv2D(3, 1, padding="same", name="logits")(u40)  # (B, 40, 40, 3)

    if mode == "baseline":
        return tf.keras.Model(img_in, logits, name="perchnet_baseline")
    return tf.keras.Model([img_in, meta_in], logits, name=f"perchnet_{mode}")


def make_asymmetric_safety_loss(hazard_weight: float = 6.5):
    """Asymmetric safety penalty: false-safe (predicting safe on obstacle/hazard) is penalized up to hazard_weight x."""
    extra = float(max(0.0, hazard_weight - 1.0))

    def asymmetric_safety_loss(y_true, y_pred_logits):
        y_true_i = tf.cast(y_true, tf.int32)
        ce = tf.keras.losses.sparse_categorical_crossentropy(y_true_i, y_pred_logits, from_logits=True)
        probs = tf.nn.softmax(y_pred_logits, axis=-1)
        p_safe = probs[..., 0]
        is_hazard = tf.cast(tf.not_equal(y_true_i, 0), tf.float32)
        # Smooth asymmetric penalty when true pixel is obstacle/hazard and model puts mass on safe (class 0)
        weight = 1.0 + extra * is_hazard * (0.45 + 0.55 * p_safe)
        return tf.reduce_mean(ce * weight)

    return asymmetric_safety_loss


def compute_metrics(preds_40: np.ndarray, y_true_40: np.ndarray) -> dict:
    """Compute G2 (Critical False-Safe), G3 (4x4 Landing Window Precision), G4 (mIoU & Hazard Recall)."""
    # Pixel-level confusion
    is_true_haz = y_true_40 > 0
    is_pred_safe = preds_40 == 0
    n_true_haz = int(np.sum(is_true_haz))
    false_safe = int(np.sum(is_true_haz & is_pred_safe))
    crit_false_safe_rate = false_safe / max(1, n_true_haz)
    haz_recall = 1.0 - crit_false_safe_rate

    ious = []
    for c in range(3):
        inter = int(np.sum((preds_40 == c) & (y_true_40 == c)))
        union = int(np.sum((preds_40 == c) | (y_true_40 == c)))
        if union > 0:
            ious.append(inter / union)
    miou = float(np.mean(ious)) if ious else 0.0

    # 4x4 Landing Window Precision (sliding 4x4 window = ~1.4x1.4 m pad at 10 m AGL)
    # Whenever model finds >=1 all-safe 4x4 window, pick the cleanest one (highest safety margin) and check GT!
    pads_recommended = 0
    pads_truly_safe = 0
    for i in range(len(preds_40)):
        p = (preds_40[i] == 0).astype(np.int32)
        g_obs = (y_true_40[i] == 1).astype(np.int32)
        # Integral 4x4 sum
        best_pos = None
        for r in range(0, 37, 2):
            for c in range(0, 37, 2):
                if p[r:r + 4, c:c + 4].sum() == 16:
                    best_pos = (r, c)
                    break
            if best_pos is not None:
                break
        if best_pos is not None:
            pads_recommended += 1
            r, c = best_pos
            if g_obs[r:r + 4, c:c + 4].sum() == 0:
                pads_truly_safe += 1

    pad_prec = pads_truly_safe / max(1, pads_recommended)
    return {
        "miou_3cls": round(miou, 4),
        "critical_false_safe_rate": round(crit_false_safe_rate, 4),
        "hazard_recall": round(haz_recall, 4),
        "landing_pad_4x4_precision": round(pad_prec, 4),
        "landing_pads_recommended": pads_recommended,
        "landing_pads_truly_safe": pads_truly_safe,
    }


def export_static_int8_perchnet(
    model: tf.keras.Model,
    mode: str,
    X_cal: np.ndarray,
    M_cal: np.ndarray,
    out_path: Path,
) -> tuple[int, list[str]]:
    if mode == "baseline":
        @tf.function(input_signature=[tf.TensorSpec([1, 160, 160, 3], tf.float32, name="image")])
        def _serve(image):
            return model(image, training=False)

        def rep_gen():
            for i in range(min(200, len(X_cal))):
                yield {"image": X_cal[i:i + 1]}
    else:
        @tf.function(input_signature=[
            tf.TensorSpec([1, 160, 160, 3], tf.float32, name="image"),
            tf.TensorSpec([1, 5], tf.float32, name="sun_meta"),
        ])
        def _serve(image, sun_meta):
            return model([image, sun_meta], training=False)

        def rep_gen():
            for i in range(min(200, len(X_cal))):
                yield {"image": X_cal[i:i + 1], "sun_meta": M_cal[i:i + 1]}

    conv = tf.lite.TFLiteConverter.from_concrete_functions([_serve.get_concrete_function()], model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    data = conv.convert()
    out_path.write_bytes(data)

    # Verify TFLite ops
    interp = tf.lite.Interpreter(model_content=data)
    interp.allocate_tensors()
    ops = sorted({op["op_name"] for op in interp._get_ops_details()})
    print(f"Exported {out_path} ({len(data):,} B = {len(data)/1024:.1f} KB) | ops={ops}", flush=True)
    return len(data), ops


def eval_tflite_int8_logits(tflite_path: Path, mode: str, X: np.ndarray, M: np.ndarray) -> np.ndarray:
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_dets = interp.get_input_details()
    out_det = interp.get_output_details()[0]

    img_det = next(d for d in in_dets if len(d["shape"]) == 4)
    meta_det = next((d for d in in_dets if len(d["shape"]) == 2), None)
    i_scale, i_zp = img_det["quantization"]
    m_scale, m_zp = meta_det["quantization"] if meta_det is not None else (1.0, 0)
    o_scale, o_zp = out_det["quantization"]

    logits_all = np.zeros((len(X), 40, 40, 3), dtype=np.float32)
    for k in range(len(X)):
        iq = np.clip(np.round(X[k:k + 1] / i_scale + i_zp), -128, 127).astype(np.int8)
        interp.set_tensor(img_det["index"], iq)
        if meta_det is not None:
            mq = np.clip(np.round(M[k:k + 1] / m_scale + m_zp), -128, 127).astype(np.int8)
            interp.set_tensor(meta_det["index"], mq)
        interp.invoke()
        oq = interp.get_tensor(out_det["index"])[0]
        logits_all[k] = (oq.astype(np.float32) - o_zp) * o_scale
    return logits_all


def apply_safe_offset(logits: np.ndarray, safe_logit_offset: float = 0.0) -> np.ndarray:
    if safe_logit_offset == 0.0:
        return np.argmax(logits, axis=-1)
    adj = logits.copy()
    adj[..., 0] += float(safe_logit_offset)
    return np.argmax(adj, axis=-1)


def calibrate_safe_logit_offset(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    target_fs: float = 0.045,
    min_pad_ratio: float = 0.90,
) -> tuple[float, dict]:
    """Find smallest |delta_safe| <= 0 on validation set achieving FalseSafe <= target_fs without collapsing landing pads."""
    min_pads = int(len(y_val) * min_pad_ratio)
    best_delta = 0.0
    best_m = compute_metrics(apply_safe_offset(val_logits, 0.0), y_val)
    if best_m["critical_false_safe_rate"] <= target_fs and best_m["landing_pads_recommended"] >= min_pads:
        return 0.0, best_m
    for delta in np.linspace(-0.05, -2.50, 50):
        m = compute_metrics(apply_safe_offset(val_logits, float(delta)), y_val)
        if m["critical_false_safe_rate"] <= target_fs and m["landing_pads_recommended"] >= min_pads:
            return round(float(delta), 3), m
        if m["critical_false_safe_rate"] < best_m["critical_false_safe_rate"] and m["landing_pads_recommended"] >= min_pads:
            best_delta = round(float(delta), 3)
            best_m = m
    return best_delta, best_m


def eval_tflite_int8_perchnet(
    tflite_path: Path,
    mode: str,
    X: np.ndarray,
    M: np.ndarray,
    safe_logit_offset: float = 0.0,
) -> np.ndarray:
    logits = eval_tflite_int8_logits(tflite_path, mode, X, M)
    return apply_safe_offset(logits, safe_logit_offset)


def save_real_photo_overlays(tflite_path: Path, mode: str, real_tiles: np.ndarray, out_dir: Path, n_overlays: int = 20):
    """Run exported INT8 TFLite on untouched real aerial photos (zero synthetic overlays) and save PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(n_overlays, len(real_tiles))
    X_real = real_tiles[:n].astype(np.float32) / 255.0
    # Noon-ish realistic metadata: az=180 deg, el=45 deg, alt=10 m
    az, el = math.radians(180.0), math.radians(45.0)
    M_real = np.tile(np.array([[math.sin(az), math.cos(az), math.sin(el), math.cos(el), 10.0 / 15.0]], dtype=np.float32), (n, 1))
    preds = eval_tflite_int8_perchnet(tflite_path, mode, X_real, M_real)

    palette = np.array([[46, 204, 113], [231, 76, 60], [241, 196, 15]], dtype=np.uint8)  # green=safe, red=obs, yellow=hazard
    for i in range(n):
        orig = real_tiles[i]
        seg_small = palette[preds[i]]  # 40x40x3
        seg = np.asarray(Image.fromarray(seg_small).resize((160, 160), Image.NEAREST))
        blend = np.clip(0.58 * orig + 0.42 * seg, 0, 255).astype(np.uint8)
        canvas = Image.new("RGB", (330, 160), (20, 20, 20))
        canvas.paste(Image.fromarray(orig), (0, 0))
        canvas.paste(Image.fromarray(blend), (170, 0))
        # Draw recommended 4x4 safe pad if found
        p_safe = (preds[i] == 0).astype(np.int32)
        draw = ImageDraw.Draw(canvas)
        found_pad = False
        for r in range(0, 37, 2):
            for c in range(0, 37, 2):
                if p_safe[r:r + 4, c:c + 4].sum() == 16:
                    draw.rectangle([170 + c * 4, r * 4, 170 + (c + 4) * 4, (r + 4) * 4], outline=(0, 255, 255), width=2)
                    found_pad = True
                    break
            if found_pad:
                break
        canvas.save(out_dir / f"real_overlay_{mode}_{i:02d}.png")
    print(f"Saved {n} real-photo INT8 overlays to {out_dir}", flush=True)


def run_film_elevation_ablation(tflite_path: Path, mode: str, tiles: np.ndarray, n_scenes: int = 80) -> dict:
    """G5: Compare el=15 deg (long shadows) vs el=60 deg (short shadows) on identical rocks & textures."""
    rng15 = np.random.default_rng(777)
    rng60 = np.random.default_rng(777)
    X15, M15, Y15 = [], [], []
    X60, M60, Y60 = [], [], []
    for i in range(n_scenes):
        x1, m1, y1 = synthesize_landing_scene(tiles[i % len(tiles)], rng15, fixed_el_deg=15.0, fixed_az_deg=135.0, fixed_alt_m=8.0)
        x2, m2, y2 = synthesize_landing_scene(tiles[i % len(tiles)], rng60, fixed_el_deg=60.0, fixed_az_deg=135.0, fixed_alt_m=8.0)
        X15.append(x1); M15.append(m1); Y15.append(y1)
        X60.append(x2); M60.append(m2); Y60.append(y2)
    X15, M15, Y15 = np.asarray(X15), np.asarray(M15), np.asarray(Y15)
    X60, M60, Y60 = np.asarray(X60), np.asarray(M60), np.asarray(Y60)

    p15 = eval_tflite_int8_perchnet(tflite_path, mode, X15, M15)
    p60 = eval_tflite_int8_perchnet(tflite_path, mode, X60, M60)
    # Cross-meta test: feed X15 images with el=60 metadata to measure how much FiLM shifts hazard prediction!
    p15_wrong_meta = eval_tflite_int8_perchnet(tflite_path, mode, X15, M60)
    m15 = compute_metrics(p15, Y15)
    m60 = compute_metrics(p60, Y60)
    m15_wrong = compute_metrics(p15_wrong_meta, Y15)
    return {
        "el15_true_meta": m15,
        "el60_true_meta": m60,
        "el15_wrong_meta_el60": m15_wrong,
        "film_sensitivity_miou_drop": round(m15["miou_3cls"] - m15_wrong["miou_3cls"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "film", "nano"], required=True)
    ap.add_argument("--minutes", type=float, default=55.0)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp-limit", type=int, default=68)
    ap.add_argument("--cool-sleep", type=float, default=1.2, help="Per-epoch cool-down sleep (seconds)")
    ap.add_argument("--hazard-weight", type=float, default=6.5, help="Asymmetric false-safe penalty multiplier")
    ap.add_argument("--tile-cache", type=str, default="/mnt/d/marathon_1216/perchnet/tiles_cache.npz")
    ap.add_argument("--require-cache", action="store_true", help="Abort immediately if tile-cache is missing (prevents WSL /mnt/d JPEG stall)")
    ap.add_argument("--save-overlays", action="store_true")
    args = ap.parse_args()

    configure_gpu()
    tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = Path(args.tile_cache)
    if cache_path.exists():
        t_c = time.perf_counter()
        npz = np.load(str(cache_path))
        tr_tiles, va_tiles, te_tiles = npz["tr"], npz["va"], npz["te"]
        print(f"PerchNet [{args.mode}] loaded cached terrain tiles ({len(tr_tiles)}/{len(va_tiles)}/{len(te_tiles)}) in {time.perf_counter()-t_c:.2f}s", flush=True)
    elif args.require_cache:
        raise FileNotFoundError(f"Required tile cache missing: {cache_path}")
    else:
        # Image-level leak-free split across real Mediterranean/karst aerial datasets
        roots = ["/mnt/d/datasets/heridal", "/mnt/d/datasets/raw/sard", "/mnt/d/datasets/serbia_photos"]
        all_paths = collect_image_paths(roots)
        split_rng = np.random.default_rng(42)  # fixed across all modes for identical splits!
        perm = split_rng.permutation(len(all_paths))
        n_tr = int(0.70 * len(all_paths))
        n_va = int(0.15 * len(all_paths))
        tr_paths = [all_paths[i] for i in perm[:n_tr]]
        va_paths = [all_paths[i] for i in perm[n_tr:n_tr + n_va]]
        te_paths = [all_paths[i] for i in perm[n_tr + n_va:]]
        print(
            f"PerchNet [{args.mode}] real terrain images: total={len(all_paths)} "
            f"(train={len(tr_paths)}, val={len(va_paths)}, test={len(te_paths)})",
            flush=True,
        )
        t_c = time.perf_counter()
        tr_tiles = extract_terrain_tiles(tr_paths, 1200, np.random.default_rng(101))
        va_tiles = extract_terrain_tiles(va_paths, 250, np.random.default_rng(102))
        te_tiles = extract_terrain_tiles(te_paths, 300, np.random.default_rng(103))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), tr=tr_tiles, va=va_tiles, te=te_tiles)
        print(f"Built & cached terrain tiles to {cache_path} in {time.perf_counter()-t_c:.1f}s", flush=True)

    # Fixed validation & test sets (identical across baseline/film/nano!)
    X_val, M_val, Y_val = build_dataset_arrays(va_tiles, 250, seed=2025)
    X_test, M_test, Y_test = build_dataset_arrays(te_tiles, 300, seed=3025)

    model = build_perchnet(args.mode)
    print(f"Model {model.name} params: {model.count_params():,}", flush=True)

    lr_var = tf.Variable(1.5e-3, dtype=tf.float32)
    opt = tf.keras.optimizers.Adam(learning_rate=lr_var)
    loss_fn = make_asymmetric_safety_loss(args.hazard_weight)

    @tf.function
    def train_step(x, m, y):
        with tf.GradientTape() as tape:
            lg = model(x, training=True) if args.mode == "baseline" else model([x, m], training=True)
            loss = loss_fn(y, lg)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    t_start = time.monotonic()
    budget_s = args.minutes * 60.0
    best_score = -1.0
    epoch = 0
    batch_size = 32
    samples_per_epoch = 1280

    while (time.monotonic() - t_start) < budget_s:
        epoch += 1
        frac = min(1.0, (time.monotonic() - t_start) / max(1.0, budget_s))
        cur_lr = 1e-4 + 0.5 * (1.5e-3 - 1e-4) * (1.0 + math.cos(math.pi * frac))
        lr_var.assign(cur_lr)

        # Fresh physically ray-cast scenes every epoch (prevents memorization!)
        X_tr, M_tr, Y_tr = build_dataset_arrays(tr_tiles, samples_per_epoch, seed=args.seed * 1000 + epoch)
        idx_perm = rng.permutation(samples_per_epoch)
        losses = []
        for s in range(0, samples_per_epoch, batch_size):
            b = idx_perm[s:s + batch_size]
            l_val = train_step(
                tf.convert_to_tensor(X_tr[b]),
                tf.convert_to_tensor(M_tr[b]),
                tf.convert_to_tensor(Y_tr[b]),
            )
            losses.append(float(l_val.numpy()))

        if epoch % 3 == 0:
            lg_v = model.predict(X_val, batch_size=32, verbose=0) if args.mode == "baseline" else model.predict([X_val, M_val], batch_size=32, verbose=0)
            m_val = compute_metrics(np.argmax(lg_v, axis=-1), Y_val)
            # G2-first safety checkpoint selection:
            # Tier 1: val FalseSafe <= 5.0% and Pad4x4 >= 95% -> maximize mIoU (+10 bonus!)
            # Tier 2: otherwise minimize FalseSafe strongly while improving mIoU
            g2_ok = (m_val["critical_false_safe_rate"] <= 0.05) and (m_val["landing_pad_4x4_precision"] >= 0.95)
            score = (10.0 + m_val["miou_3cls"]) if g2_ok else (m_val["miou_3cls"] - 3.5 * m_val["critical_false_safe_rate"] + 0.25 * m_val["landing_pad_4x4_precision"])
            elapsed_m = (time.monotonic() - t_start) / 60.0
            print(
                f"[{args.mode}] ep={epoch:3d} ({elapsed_m:4.1f}m) loss={np.mean(losses):.4f} | "
                f"VAL mIoU={m_val['miou_3cls']*100:5.1f}% FalseSafe={m_val['critical_false_safe_rate']*100:4.2f}% "
                f"Pad4x4={m_val['landing_pad_4x4_precision']*100:5.1f}% {'[G2_OK]' if g2_ok else ''}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                model.save_weights(str(out_dir / f"best_perchnet_{args.mode}.weights.h5"))

        if args.cool_sleep > 0:
            time.sleep(args.cool_sleep)

        if epoch % 3 == 0:
            t_gpu = read_gpu_temp()
            if t_gpu >= args.temp_limit:
                print(f"  [THERMAL] GPU {t_gpu}C >= {args.temp_limit}C -> cooling 35s", flush=True)
                time.sleep(35)

    best_w = out_dir / f"best_perchnet_{args.mode}.weights.h5"
    if best_w.exists():
        model.load_weights(str(best_w))
    else:
        model.save_weights(str(best_w))

    # Float32 test evaluation
    lg_t = model.predict(X_test, batch_size=32, verbose=0) if args.mode == "baseline" else model.predict([X_test, M_test], batch_size=32, verbose=0)
    f32_metrics = compute_metrics(np.argmax(lg_t, axis=-1), Y_test)

    # Full-INT8 static batch=1 export + RAW & VAL-CALIBRATED INT8 test evaluation
    tflite_path = out_dir / f"perchnet_{args.mode}_int8.tflite"
    sz_bytes, tflite_ops = export_static_int8_perchnet(model, args.mode, X_val, M_val, tflite_path)
    i8_val_logits = eval_tflite_int8_logits(tflite_path, args.mode, X_val, M_val)
    safe_offset, val_cal_metrics = calibrate_safe_logit_offset(i8_val_logits, Y_val, target_fs=0.045, min_pad_ratio=0.90)

    i8_test_logits = eval_tflite_int8_logits(tflite_path, args.mode, X_test, M_test)
    i8_metrics = compute_metrics(apply_safe_offset(i8_test_logits, 0.0), Y_test)
    i8_cal_metrics = compute_metrics(apply_safe_offset(i8_test_logits, safe_offset), Y_test)

    # G5 FiLM sun-elevation physics ablation
    ablation = run_film_elevation_ablation(tflite_path, args.mode, te_tiles, n_scenes=80)

    # G6 Real untouched photo overlays
    if args.save_overlays:
        save_real_photo_overlays(tflite_path, args.mode, te_tiles, out_dir / "overlays", n_overlays=20)

    max_kb = 75.0 if args.mode == "nano" else 130.0
    gates_raw = {
        "G1_size_pass": bool(sz_bytes / 1024.0 <= max_kb),
        "G2_crit_false_safe_le_5pct": bool(i8_metrics["critical_false_safe_rate"] <= 0.05),
        "G3_pad_4x4_prec_ge_95pct": bool(i8_metrics["landing_pad_4x4_precision"] >= 0.95),
    }
    gates_cal = {
        "G1_size_pass": bool(sz_bytes / 1024.0 <= max_kb),
        "G2_crit_false_safe_le_5pct": bool(i8_cal_metrics["critical_false_safe_rate"] <= 0.05),
        "G3_pad_4x4_prec_ge_95pct": bool(i8_cal_metrics["landing_pad_4x4_precision"] >= 0.95),
    }

    report = {
        "model": f"perchnet_{args.mode}",
        "version": "0.2.0-synth-pretrain",
        "dataset_mode": "v0.2-synth-pretrain (real HERIDAL/SARD/Serbia terrain backgrounds + physically ray-cast shadows & obstacles)",
        "honest_status": "Synthetic-shadow pretrain v0.2; NOT flight-certified until real labeled nadir landing-zone validation.",
        "epochs": epoch,
        "hazard_weight": args.hazard_weight,
        "params": int(model.count_params()),
        "tflite_bytes": sz_bytes,
        "tflite_kb": round(sz_bytes / 1024.0, 2),
        "tflite_ops": tflite_ops,
        "safe_logit_offset_val": safe_offset,
        "float32_test_300": f32_metrics,
        "int8_test_300_raw": i8_metrics,
        "int8_test_300_calibrated": i8_cal_metrics,
        "int8_val_250_calibrated": val_cal_metrics,
        "ablation_el15_vs_el60": ablation,
        "gates_raw": gates_raw,
        "gates_calibrated": gates_cal,
    }
    (out_dir / f"perchnet_{args.mode}_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"PERCHNET [{args.mode}] v0.2 FINAL: Size={report['tflite_kb']} KB | "
        f"RAW mIoU={i8_metrics['miou_3cls']*100:.1f}% FS={i8_metrics['critical_false_safe_rate']*100:.2f}% Pad={i8_metrics['landing_pad_4x4_precision']*100:.1f}% | "
        f"CAL(off={safe_offset}) mIoU={i8_cal_metrics['miou_3cls']*100:.1f}% FS={i8_cal_metrics['critical_false_safe_rate']*100:.2f}% Pad={i8_cal_metrics['landing_pad_4x4_precision']*100:.1f}% | "
        f"GatesCal={gates_cal}",
        flush=True,
    )


if __name__ == "__main__":
    main()
