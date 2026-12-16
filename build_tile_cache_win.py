"""Fast native-Windows NTFS terrain tile cache builder (~10-15s total)."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
from PIL import Image


def collect_paths(roots: list[str]) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    out: list[Path] = []
    for r in roots:
        p = Path(r)
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in exts:
                out.append(f)
    return out


def sample_tiles(paths: list[Path], n_tiles: int, seed: int, img_size: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tiles = np.zeros((n_tiles, img_size, img_size, 3), dtype=np.uint8)
    order = rng.permutation(len(paths))
    idx = 0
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
                crops = min(10, n_tiles - idx)
                for _ in range(crops):
                    crop_sz = int(rng.integers(img_size, max(img_size + 1, min(w, h, 360))))
                    x0 = int(rng.integers(0, max(1, w - crop_sz + 1)))
                    y0 = int(rng.integers(0, max(1, h - crop_sz + 1)))
                    patch = im.crop((x0, y0, x0 + crop_sz, y0 + crop_sz)).resize((img_size, img_size), Image.BILINEAR)
                    tiles[idx] = np.asarray(patch, dtype=np.uint8)
                    idx += 1
        except Exception:
            continue
    return tiles


def main():
    t0 = time.perf_counter()
    roots = [r"D:\datasets\heridal", r"D:\datasets\raw\sard", r"D:\datasets\serbia_photos"]
    all_paths = collect_paths(roots)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(all_paths))
    n_tr = int(0.70 * len(all_paths))
    n_va = int(0.15 * len(all_paths))
    tr_p = [all_paths[i] for i in perm[:n_tr]]
    va_p = [all_paths[i] for i in perm[n_tr:n_tr + n_va]]
    te_p = [all_paths[i] for i in perm[n_tr + n_va:]]
    print(f"Found {len(all_paths)} real images ({len(tr_p)}/{len(va_p)}/{len(te_p)}) in {time.perf_counter()-t0:.2f}s", flush=True)

    tr = sample_tiles(tr_p, 1200, 101)
    va = sample_tiles(va_p, 250, 102)
    te = sample_tiles(te_p, 300, 103)

    out = Path(r"D:\marathon_1216\perchnet\tiles_cache.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out), tr=tr, va=va, te=te)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
